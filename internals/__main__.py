"""Exercise the released checkpoints on random LFM3 layers, offline on CPU."""

import json
import math

import torch
from transformers import Lfm3Config, Lfm3ForCausalLM

from .checkpoints import load_encoder, load_reader, load_writer
from .gated_kv import memory_bank
from .residual import residual_at
from .taps import PassiveTapBank


@torch.no_grad()
def main():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    # Preserve the checkpoint interfaces but shrink vocabulary, depth and MLPs.
    cfg = Lfm3Config(
        vocab_size=48,
        hidden_size=2048,
        intermediate_size=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        num_hidden_layers=6,
        layer_types=["full_attention"] * 6,
        attn_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Lfm3ForCausalLM(cfg).eval().requires_grad_(False)
    ids = torch.tensor([[1, 3, 4, 5, 6, 7]])
    with PassiveTapBank(model, [3]) as taps:
        taps.begin_step(active=True, span_indices=[1, 2, 3, 4])
        baseline = model(ids, use_cache=False).logits
        last, spans = taps.end_step()
    heads = load_reader()(
        torch.from_numpy(last["layer_3"]), torch.from_numpy(spans["layer_3"])
    )
    shapes = [list(head.shape) for head in heads]
    if shapes != [[1, 4], [1, 5], [1, 5]] or not all(
        torch.isfinite(head).all() for head in heads
    ):
        raise RuntimeError("Invalid reader logits")

    embeddings = model.get_input_embeddings().weight
    delta = load_encoder()(embeddings[[3, 4, 5]])
    with residual_at(model, delta, 5, layer=2):
        patched = model(ids, use_cache=False).logits
    torch.testing.assert_close(patched[:, :-1], baseline[:, :-1], atol=0, rtol=0)
    writer = load_writer()
    slots = writer([3, 5], embeddings)

    def fork(valid):
        cache = model(ids[:, :-1], use_cache=True).cache
        with memory_bank(
            model, slots, writer.gains(), layers=tuple(range(6)), valid=valid
        ):
            return model(ids[:, -1:], cache=cache, use_cache=True).logits

    masked = fork(torch.zeros(4, dtype=torch.bool))
    live = fork(None)
    changes = {
        "residual": (patched[:, -1] - baseline[:, -1]).abs().max().item(),
        "gated_kv": (live - masked).abs().max().item(),
    }
    if not all(math.isfinite(x) and x > 0 for x in changes.values()):
        raise RuntimeError(f"Expected finite, nonzero logit changes: {changes}")
    print(
        json.dumps(
            {
                "backbone": "random six-layer LFM3; wiring only, not accuracy",
                "reader_shapes": shapes,
                "max_abs_logit_change": changes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
