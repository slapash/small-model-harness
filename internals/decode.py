"""Cached decoding and passive prefix snapshots using a caller-supplied model."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from .taps import DEFAULT_LAYER_INDICES, PassiveTapBank

SYSTEM_INSTRUCTION = (
    "Solve the record-based decision task carefully. "
    "Use only the stated rules and latest valid records. "
    "End your final response with a single line: ANSWER: <CODE>"
)


DEFAULT_TAP_TIMES = (0, 1, 4, 8, 16, 32)


@dataclass
class StepSnapshot:
    t: int
    prefix_token_ids: tuple[int, ...]
    prefix_digest: str
    top1_id: int
    top1_logit: float
    top2_logit: float
    margin: float
    entropy: float
    hidden_by_site: dict[str, np.ndarray] = field(default_factory=dict)
    span_by_site: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class GenerationTrace:
    prompt_token_ids: tuple[int, ...]
    gen_token_ids: tuple[int, ...]
    gen_token_texts: tuple[str, ...]
    raw_text: str
    finish_reason: str  # "stop" | "length"
    snapshots: dict[int, StepSnapshot]
    prefill_ms: float
    decode_ms: float
    peak_vram_mb: float


def render_thinking_prompt(
    chat_tok, user_text: str, system_text: str = SYSTEM_INSTRUCTION
) -> tuple[str, list[int]]:
    """Render prompt with enable_thinking=True and return (rendered_text, token_ids)."""
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    rendered = chat_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    ids = chat_tok.encode(rendered, add_special_tokens=False)
    return rendered, list(ids)


def _logit_stats(logits_1d: torch.Tensor) -> tuple[int, float, float, float, float]:
    z = logits_1d.float()
    top2 = torch.topk(z, k=2)
    top1_id = int(top2.indices[0].item())
    top1_v = float(top2.values[0].item())
    top2_v = float(top2.values[1].item())
    margin = top1_v - top2_v
    probs = F.softmax(z, dim=-1)
    log_probs = F.log_softmax(z, dim=-1)
    ent = float(-(probs * log_probs).sum().item())
    return top1_id, top1_v, top2_v, margin, ent


def _sample_next_token(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None,
) -> int:
    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    z = logits_1d.float() / temperature
    probs = F.softmax(z, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        mask = cumsum - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        sampled_pos = torch.multinomial(
            sorted_probs, num_samples=1, generator=generator
        )
        return int(sorted_idx[sampled_pos].item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _token_digest(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(x) for x in ids).encode("utf-8")).hexdigest()


@torch.no_grad()
def generate_with_taps(
    model: torch.nn.Module,
    prompt_ids: Sequence[int],
    eos_token_ids: Sequence[int],
    decode_token_fn,
    max_new_tokens: int = 2048,
    tap_times: Sequence[int] = DEFAULT_TAP_TIMES,
    layer_indices: Sequence[int] = DEFAULT_LAYER_INDICES,
    span_token_indices: Sequence[int] | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng_seed: int | None = None,
    attach_taps: bool = True,
) -> GenerationTrace:
    """Cached token-by-token generation with passive hooks and zero-mutation guarantee."""
    device = next(model.parameters()).device
    eos_set = set(int(x) for x in eos_token_ids)
    tap_set = set(int(t) for t in tap_times)
    gen = None
    if temperature > 0.0 and rng_seed is not None:
        gen = torch.Generator(device=device).manual_seed(int(rng_seed))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    snapshots: dict[int, StepSnapshot] = {}
    gen_ids: list[int] = []
    gen_texts: list[str] = []
    finish_reason = "length"

    bank = PassiveTapBank(
        model, layer_indices=layer_indices, capture_enabled=attach_taps
    )
    if attach_taps:
        bank.attach()

    try:
        # Step t=0: Prefill
        x = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)
        t0 = time.perf_counter()
        if attach_taps:
            bank.begin_step(active=(0 in tap_set), span_indices=span_token_indices)
        out = model(input_ids=x, use_cache=True)
        past = out.cache
        logits = out.logits[0, -1]
        h_map, s_map = bank.end_step() if attach_taps else ({}, {})
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        if 0 in tap_set:
            t1_id, t1_v, t2_v, marg, ent = _logit_stats(logits)
            snapshots[0] = StepSnapshot(
                t=0,
                prefix_token_ids=tuple(prompt_ids),
                prefix_digest=_token_digest(prompt_ids),
                top1_id=t1_id,
                top1_logit=t1_v,
                top2_logit=t2_v,
                margin=marg,
                entropy=ent,
                hidden_by_site=h_map,
                span_by_site=s_map,
            )

        # Token-by-token cached decode
        t_dec0 = time.perf_counter()
        for step in range(1, max_new_tokens + 1):
            next_id = _sample_next_token(logits, temperature, top_p, gen)
            gen_ids.append(next_id)
            gen_texts.append(decode_token_fn(next_id))
            if next_id in eos_set:
                finish_reason = "stop"
                break

            nxt = torch.tensor([[next_id]], device=device, dtype=torch.long)
            want_tap = step in tap_set
            if attach_taps:
                bank.begin_step(active=want_tap)
            out = model(input_ids=nxt, cache=past, use_cache=True)
            past = out.cache
            logits = out.logits[0, -1]
            h_map, _ = bank.end_step() if attach_taps else ({}, {})

            if want_tap:
                t1_id, t1_v, t2_v, marg, ent = _logit_stats(logits)
                cur_prefix = tuple(prompt_ids) + tuple(gen_ids)
                snapshots[step] = StepSnapshot(
                    t=step,
                    prefix_token_ids=cur_prefix,
                    prefix_digest=_token_digest(cur_prefix),
                    top1_id=t1_id,
                    top1_logit=t1_v,
                    top2_logit=t2_v,
                    margin=marg,
                    entropy=ent,
                    hidden_by_site=h_map,
                )
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    finally:
        bank.remove()

    peak_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    # Strip trailing EOS token text from raw_text for scoring
    clean_texts = (
        gen_texts[:-1] if (finish_reason == "stop" and gen_texts) else gen_texts
    )
    return GenerationTrace(
        prompt_token_ids=tuple(prompt_ids),
        gen_token_ids=tuple(gen_ids),
        gen_token_texts=tuple(clean_texts),
        raw_text="".join(clean_texts),
        finish_reason=finish_reason,
        snapshots=snapshots,
        prefill_ms=round(prefill_ms, 2),
        decode_ms=round(decode_ms, 2),
        peak_vram_mb=round(peak_mb, 2),
    )


@torch.no_grad()
def verify_observation_parity(
    model: torch.nn.Module,
    prompt_ids: Sequence[int],
    eos_token_ids: Sequence[int],
    decode_token_fn,
    steps: int = 12,
    layer_indices: Sequence[int] = DEFAULT_LAYER_INDICES,
) -> dict[str, object]:
    """0B parity suite:
    1. Untouched vs passive hooks -> identical token IDs & max_abs_logit_diff == 0.0
    2. Untouched vs zero residual edit -> max_abs_logit_diff == 0.0
    3. Cached decode vs full-prefix recomputation -> log exact max_abs_logit_diff & top1 agreement
    """
    if steps < 1 or not len(prompt_ids) or not len(layer_indices):
        raise ValueError(
            "parity requires a nonempty prompt, tap layers and at least one step"
        )
    device = next(model.parameters()).device
    x = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)

    # 1. Untouched forward logits
    out_raw = model(input_ids=x, use_cache=False).logits[0, -1].float().clone()

    # 2. Passive hooks forward logits
    with PassiveTapBank(
        model, layer_indices=layer_indices, capture_enabled=True
    ) as bank:
        bank.begin_step(active=True)
        out_hook = model(input_ids=x, use_cache=False).logits[0, -1].float().clone()
        h_map, _ = bank.end_step()

    max_diff_passive = float((out_raw - out_hook).abs().max().item())

    # 3. Zero-edit hook on layer 10 (or first available layer_idx)
    edit_layer = layer_indices[min(2, len(layer_indices) - 1)]
    bb = model.model if hasattr(model, "model") else model

    def zero_edit_hook(module, args, out):
        if isinstance(out, tuple):
            z = torch.zeros_like(out[0])
            return (out[0] + z,) + out[1:]
        return out + torch.zeros_like(out)

    h_zero = bb.layers[edit_layer].register_forward_hook(zero_edit_hook)
    try:
        out_zero = model(input_ids=x, use_cache=False).logits[0, -1].float().clone()
    finally:
        h_zero.remove()
    max_diff_zero_edit = float((out_raw - out_zero).abs().max().item())

    # 4. Greedy token parity: untouched vs passive hooks
    tr_raw = generate_with_taps(
        model,
        prompt_ids,
        eos_token_ids,
        decode_token_fn,
        max_new_tokens=steps,
        tap_times=(0, 1, 4, 8),
        layer_indices=layer_indices,
        attach_taps=False,
    )
    tr_hook = generate_with_taps(
        model,
        prompt_ids,
        eos_token_ids,
        decode_token_fn,
        max_new_tokens=steps,
        tap_times=(0, 1, 4, 8),
        layer_indices=layer_indices,
        attach_taps=True,
    )
    tokens_identical = tr_raw.gen_token_ids == tr_hook.gen_token_ids

    # 5. Cache vs full-prefix recomputation at final generated prefix
    full_ids = list(prompt_ids) + list(tr_hook.gen_token_ids[:-1])
    out_full = (
        model(
            input_ids=torch.tensor([full_ids], device=device, dtype=torch.long),
            use_cache=False,
        )
        .logits[0, -1]
        .float()
    )
    # Compare with cached last step
    # Re-run cached up to len(full_ids)
    out_p = model(input_ids=x, use_cache=True)
    past = out_p.cache
    logits_c = out_p.logits[0, -1].float()
    for tid in tr_hook.gen_token_ids[:-1]:
        out_p = model(
            input_ids=torch.tensor([[tid]], device=device, dtype=torch.long),
            cache=past,
            use_cache=True,
        )
        past = out_p.cache
        logits_c = out_p.logits[0, -1].float()
    cache_vs_full_diff = float((logits_c - out_full).abs().max().item())
    cache_vs_full_top1_agree = int(logits_c.argmax().item()) == int(
        out_full.argmax().item()
    )

    return {
        "max_diff_passive": max_diff_passive,
        "max_diff_zero_edit": max_diff_zero_edit,
        "tokens_identical": tokens_identical,
        "tapped_sites": sorted(h_map.keys()),
        "cache_vs_full_diff": cache_vs_full_diff,
        "cache_vs_full_top1_agree": cache_vs_full_top1_agree,
    }
