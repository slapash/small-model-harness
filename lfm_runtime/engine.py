"""One frozen CPU model. Hooked only during the receiving prefill, never decode."""

import json
import re
import time
from contextlib import nullcontext
from hashlib import file_digest, sha256
from pathlib import Path

import torch
import transformers

from internals.slot_patch import hook_block_output

from .cartridge import IntegerSum, eligible, ledger_spans
from .ledger import cap_span, measure, swap

REVISION = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
BOS, EOS, BLANK = 124894, 124900, 8187
CONTEXT = 65536
TAG = "\nVerified total bytes: "


def digest(x):
    return sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def verify_snapshot(path):
    hashes = Path(__file__).with_name("snapshot.sha256").read_text().splitlines()
    for row in hashes:
        h, name = row.split()
        with (path / name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != h:
                raise ValueError(f"bad snapshot file: {name}")
    return next(row.split()[0] for row in hashes if row.endswith(" model.safetensors"))


class DecimalPort:
    """Exact inverse over decimal embedding rows only, not a learned reader."""

    def __init__(self, tok, embedding):
        cells = [
            (s, i) for s, i in tok.get_vocab().items() if re.fullmatch("[0-9]{1,3}", s)
        ]
        self.chunks = [s for s, i in cells]
        self.book = embedding(torch.tensor([i for s, i in cells]))

    def read(self, states, offsets, spans):
        starts = {s: i for i, (s, e) in enumerate(offsets) if e > s}
        words = []
        for start, end in spans:
            row = []
            while start < end:
                i = starts[start]
                x = states[0, i]
                # Narrow candidates cheaply; verify the entire vector, with no tolerance.
                hits = (
                    (self.book[:, :12] == x[:12]).all(-1).nonzero().flatten().tolist()
                )
                matches = [self.chunks[j] for j in hits if torch.equal(x, self.book[j])]
                if len(matches) != 1 or offsets[i][1] != start + len(matches[0]):
                    raise ValueError("unknown or ambiguous decimal activation")
                row.append(matches[0])
                start = offsets[i][1]
            if start != end:
                raise ValueError("unaligned decimal field")
            words.append(row)
        return words


class Engine:
    @torch.inference_mode()
    def __init__(self, path, cartridge=None):
        path = Path(path).resolve()
        checksum = verify_snapshot(path)
        kwargs = {"local_files_only": True, "trust_remote_code": True}
        self.tok = transformers.AutoTokenizer.from_pretrained(path, **kwargs)
        self.model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation="sdpa", **kwargs
            )
            .eval()
            .requires_grad_(False)
        )
        self.b0 = self.model.model.layers[0]
        self.embed = self.model.get_input_embeddings()
        self.reader = DecimalPort(self.tok, self.embed)
        self.compute = cartridge if cartridge is not None else IntegerSum()
        self.identity = {
            "revision": REVISION,
            "sha256": checksum,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "greedy": True,
            "thinking": False,
            "threads": torch.get_num_threads(),
            "device": str(self.model.device),
            "attention": self.model.config._attn_implementation,
            "dtype": str(self.model.dtype),
            "params": sum(p.numel() for p in self.model.parameters()),
            "trainable": sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            ),
        }
        self.identity["preflight"] = self.preflight()

    def template(self, messages, tools):
        s = self.tok.apply_chat_template(
            messages,
            tools=tools or None,
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        enc = self.tok(s, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        if ids[0] != BOS or ids.count(BOS) != 1:
            raise ValueError("BOS misalignment")
        return s, ids, enc["offset_mapping"]

    def preflight(self):
        cfg = self.model.config
        if (
            self.identity["params"] != 1728801536
            or self.identity["trainable"] != 0
            or cfg.layer_types[0] != "conv"
            or cfg.conv_L_cache != 7
            or cfg.eos_token_id != EOS
            or self.identity["attention"] != "sdpa"
            or self.model.dtype != torch.bfloat16
            or self.tok.encode(" item", add_special_tokens=False) != [BLANK]
        ):
            raise ValueError("unexpected backbone")
        s, ids, offsets = self.template(
            [{"role": "user", "content": "Add 109008 and 918293."}], []
        )
        x = torch.tensor([ids])
        embeds = self.embed(x)
        spans = [m.span() for m in re.finditer("[0-9]+", s)]
        operands = self.reader.read(embeds, offsets, spans)
        if self.compute(operands) != 1027301:
            raise ValueError("reader failed")
        changed = embeds.clone()
        changed[
            :, next(i for i, pair in enumerate(offsets) if pair[0] == spans[0][0])
        ] = 0
        try:
            self.reader.read(changed, offsets, spans)
        except ValueError:
            pass
        else:
            raise ValueError("reader ignored corrupted activation")

        def logits(**kw):
            return self.model(**kw, use_cache=True, logits_to_keep=1).logits.float()

        ref = logits(input_ids=x)
        result = {}
        for key, fn in [
            ("tap", lambda x: None),
            ("zero", lambda x: x + 0),
            ("identity", lambda x: x.clone()),
            ("active", lambda x: torch.zeros_like(x)),
        ]:
            with hook_block_output(self.b0, fn):
                result[key] = (ref - logits(inputs_embeds=embeds)).abs().max().item()
        result["removed"] = (ref - logits(input_ids=x)).abs().max().item()
        if not (
            result["active"] > 0
            and all(v == 0 for k, v in result.items() if k != "active")
        ):
            raise ValueError(f"hook parity failed {result}")
        return result

    def donor(self, ids, span):
        # Exit before block 1; no shared cache and no continuation from this branch.
        class Complete(Exception):
            pass

        bank = []

        def take(x):
            bank.append(x[:, span].clone())
            raise Complete

        try:
            with hook_block_output(self.b0, take):
                self.model(torch.tensor([ids]), use_cache=False, logits_to_keep=1)
        except Complete:
            return bank[0]
        raise RuntimeError("donor not captured")

    def prepare(self, messages, tools, arm, alt, trace):
        s, ids, offsets = self.template(messages, tools)
        trace["raw_ids"] = digest(ids)
        if len(ids) > CONTEXT - 64:
            raise ValueError("context overflow")
        if arm.startswith("decision-"):
            if tools or len(messages) != 1 or messages[0]["role"] != "user":
                raise ValueError("one typed request required")
            return self.decision_input(messages[0]["content"], ids, arm, trace)
        if arm == "stock" or not eligible(messages):
            return ids, {"input_ids": torch.tensor([ids])}, nullcontext()
        body = messages[-1]["content"]
        shift = s.rindex(body)
        spans = [(shift + a, shift + b) for a, b in ledger_spans(body)]
        # Use the actual prefix states for both the read port and receiving model.
        cut = shift + len(body)
        begin = next(i for i, (_, e) in enumerate(offsets) if e == cut) + 1
        prefix = self.embed(torch.tensor([ids[:begin]]))
        rows = self.reader.read(prefix, offsets[:begin], spans)
        if arm.startswith("ledger"):
            if len(messages) < 3 or messages[-3]["role"] != "user":
                raise ValueError("expected one user request before the tool call")
            user = messages[-3]["content"]
            cap = None
            bounds = cap_span(user)
            if bounds is not None:
                if s[:shift].count(user) != 1:
                    raise ValueError("cannot align user header")
                start = s.index(user)
                cap = self.reader.read(
                    prefix, offsets[:begin], [tuple(start + i for i in bounds)]
                )[0]
            return self.ledger_input(
                arm, measure(rows, cap), prefix, ids, begin, s, cut, trace
            )
        total = self.compute(rows)
        if arm == "wrong":
            if not alt:
                raise ValueError("paired ledger required")
            e = self.tok(alt, add_special_tokens=False, return_offsets_mapping=True)
            other = self.compute(
                self.reader.read(
                    self.embed(torch.tensor([e.input_ids])),
                    e.offset_mapping,
                    ledger_spans(alt),
                )
            )
            if other == total or len(str(other)) != len(str(total)):
                raise ValueError("not a matched counterfactual")
            total = other
        # No literal result in the receiver except in the visible control.
        label = self.tok.encode(TAG, add_special_tokens=False)
        fact = self.tok.encode(str(total), add_special_tokens=False)
        start = begin + len(label)
        stop = start + len(fact)
        slots = slice(start, stop)
        hidden = ids[:begin] + label + [BLANK] * len(fact) + ids[begin:]
        trace.update(operands=len(spans), slots=len(fact), site=0, write=False)
        if arm == "visible":
            hidden[slots] = fact
            if hidden != self.tok.encode(
                s[:cut] + TAG + str(total) + s[cut:], add_special_tokens=False
            ):
                raise ValueError("literal baseline misaligned")
            return hidden, {"input_ids": torch.tensor([hidden])}, nullcontext()
        states = torch.cat([prefix, self.embed(torch.tensor([hidden[begin:]]))], dim=1)
        if arm == "blank":
            return (
                hidden,
                {"inputs_embeds": states},
                hook_block_output(self.b0, lambda x: x.clone()),
            )
        if arm == "native":
            full = hidden.copy()
            full[slots] = fact
            value = self.donor(full, slots)
        elif arm in ("sum", "wrong"):
            # Local convolution context, not a second full prompt or a text response.
            seq = [BOS] + hidden[start - 7 : start] + fact
            value = self.donor(seq, slice(-len(fact), None))
        else:
            raise ValueError("unsupported intervention")

        return hidden, {"inputs_embeds": states}, self.write_hook(slots, value, trace)

    def ledger_input(self, arm, facts, prefix, ids, begin, s, cut, trace):
        # Use a common recipient and a separate donor. The numeric and relation
        # labels remain visible; only the values occupy intervention slots.
        def encode(t):
            return self.tok.encode(t, add_special_tokens=False)

        frame, pos = [], []
        for label, text in facts.fields():
            frame.extend(encode(label))
            chunk = encode(text)
            pos.extend(range(len(frame), len(frame) + len(chunk)))
            frame.extend(chunk)
        slots = [begin + i for i in pos]
        full = ids[:begin] + frame + ids[begin:]
        literal = "".join(k + v for k, v in facts.fields())
        if full != encode(s[:cut] + literal + s[cut:]):
            raise ValueError("misaligned literal measurements")
        trace.update(
            operands=facts.count,
            slots=len(pos),
            site=0,
            positions=slots,
            fact_ids=digest([frame[i] for i in pos]),
        )
        if arm == "ledger-visible":
            return full, {"input_ids": torch.tensor([full])}, nullcontext()
        hidden = full.copy()
        for i in slots:
            hidden[i] = BLANK
        states = torch.cat([prefix, self.embed(torch.tensor([hidden[begin:]]))], dim=1)
        inputs = {"inputs_embeds": states}
        if arm == "ledger-blank":
            return hidden, inputs, hook_block_output(self.b0, lambda x: x.clone())
        if arm == "ledger-native":
            value = self.donor(full, slots)
        elif arm in ("ledger", "ledger-wrong"):
            context = [BOS] + ids[begin - 7 : begin]
            donor_slots = [len(context) + i for i in pos]
            value = self.donor(context + frame, donor_slots)
            if arm == "ledger-wrong":
                other = encode("".join(k + v for k, v in swap(facts).fields()))
                j = -1 if facts.relation is not None else 0
                if len(frame) != len(other) or [
                    i for i in range(len(frame)) if frame[i] != other[i]
                ] != [pos[j]]:
                    raise ValueError("counterfactual must change exactly one slot")
                # Patch a single vector, not the context-dependent states after it.
                different = self.donor(context + other, donor_slots)
                if torch.equal(value[:, j], different[:, j]):
                    raise ValueError("counterfactual activation did not change")
                value[:, j] = different[:, j]
                trace.update(
                    swapped=slots[j], alternate_ids=digest([other[i] for i in pos])
                )
        else:
            raise ValueError("unknown ledger intervention")
        return hidden, inputs, self.write_hook(slots, value, trace)

    def decision_input(self, text, ids, arm, trace):
        from .decision import corrupt, evidence, frame, operators

        def encode(t):
            return self.tok.encode(t, add_special_tokens=False)

        x = evidence(text)
        trace["initials"] = sorted({encode(op)[0] for op in operators(text)})
        if len(trace["initials"]) != 5:
            raise ValueError("ambiguous initial tokens")
        hook = nullcontext()
        if arm in ("decision-base", "decision-guarded"):
            return ids, {"input_ids": torch.tensor([ids])}, hook
        label, n = frame(x)
        suffix = "\n" + label + str(n)
        s, full, offsets = self.template(
            [{"role": "user", "content": text + suffix}], []
        )
        stop_char = s.rindex(suffix) + len(suffix)
        start_char = stop_char - len(str(n))
        slots = [
            i for i, (a, b) in enumerate(offsets) if start_char <= a < b <= stop_char
        ]
        fact = encode(str(n))
        if not slots or [full[i] for i in slots] != fact or slots[0] < 8:
            raise ValueError("unaligned count")
        trace.update(positions=slots, site=0, slots=len(slots), fact_ids=digest(fact))
        ids = full.copy()
        if arm != "decision-visible":
            for i in slots:
                ids[i] = BLANK
        if arm == "decision-native":
            hook = self.write_hook(slots, self.donor(full, slots), trace)
        elif arm in ("decision-wrong", "decision-internal"):
            context = [BOS] + full[slots[0] - 7 : slots[0]]
            value = self.donor(context + fact, slice(8, None))
            if arm == "decision-wrong":
                other = encode(str(corrupt(n)))
                if fact[:-1] != other[:-1] or other[-1] == fact[-1]:
                    raise ValueError("misaligned swap")
                value[:, -1] = self.donor(context + other, slice(-1, None))[:, 0]
            hook = self.write_hook(slots, value, trace)
        elif arm not in ("decision-blank", "decision-visible"):
            raise ValueError("unknown mode")
        return ids, {"input_ids": torch.tensor([ids])}, hook

    def write_hook(self, slots, value, trace):
        def write(x):
            y = x.clone()
            y[:, slots] = value
            trace["delta_max"] = (x[:, slots] - value).abs().max().item()
            trace["write"] = True
            return y

        return hook_block_output(self.b0, write)

    @torch.inference_mode()
    def generate(self, messages, tools, arm, limit, alt=None, *, guard=None):
        start = time.monotonic()
        trace = {
            "arm": arm,
            "request": digest([messages, tools]),
            "write": False,
            "limit": limit,
        }
        ids, inputs, hook = self.prepare(messages, tools, arm, alt, trace)
        if len(ids) + limit > CONTEXT:
            raise ValueError("context overflow")
        trace.update(recipient=digest(ids), prompt=len(ids))
        with hook:
            out = self.model(**inputs, use_cache=True, logits_to_keep=1)
        first = time.monotonic()
        if arm == "decision-guarded":
            from .decision import bind, choices, contract

            text = messages[0]["content"]
            ops, x = contract(text)
            indices = [self.tok.encode(op, add_special_tokens=False)[0] for op in ops]
            logits = out.logits[0, -1, indices].float()
            allowed = choices(x)
            pick = allowed[logits[list(allowed)].argmax().item()]
            raw = bind(text, pick)
            tokens = self.tok.encode(raw, add_special_tokens=False)
            if len(tokens) > limit:
                raise ValueError("compiled call exceeds budget")
            trace.update(
                compiled=True,
                proposal=pick,
                completion=len(tokens),
                eos=True,
                prefill_s=round(first - start, 4),
                decode_s=round(time.monotonic() - first, 4),
                generated=digest(tokens),
            )
            return raw, trace
        tokens = []
        for i in range(limit):
            if i:
                out = self.model(
                    torch.tensor([[tokens[-1]]]),
                    past_key_values=out.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
            logits = out.logits[0, -1]
            if not i and arm.startswith("decision-"):
                allowed = trace["initials"]
                tokens.append(allowed[logits[allowed].argmax().item()])
            else:
                tokens.append(logits.argmax().item())
            if tokens[-1] == EOS:
                break
            if guard is not None and guard(self.tok.decode(tokens, skip_special_tokens=False)):
                trace["interrupted"] = True
                break
        stopped = tokens[-1] == EOS
        raw = self.tok.decode(
            tokens[:-1] if stopped else tokens, skip_special_tokens=False
        )
        trace.update(
            completion=len(tokens),
            eos=stopped,
            prefill_s=round(first - start, 4),
            decode_s=round(time.monotonic() - first, 4),
            generated=digest(tokens),
        )
        return raw, trace
