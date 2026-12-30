"""Offline contracts, not a reproduction of the accuracy studies."""

import unittest

import numpy as np
import torch
from transformers import Lfm3Config, Lfm3ForCausalLM

from . import kv_native as native
from .checkpoints import (
    load_encoder,
    load_reader,
    load_receiver_lora,
    load_slot_writer,
    load_universal_slot_writer,
    load_writer,
)
from .slot_patch import capture_slot, nearest_signature, swap_slot, write_slot
from .slot_writer import NativeSlotWriter, expand_slot, fit_slot_writer, insert_span, nearest_l2, vocab_cosine
from .decode import generate_with_taps
from .gated_kv import Writer, memory_bank
from .probe import LinearMulticlassProbe, SharedCandidateScorer
from .residual import (
    Rank16FactEncoder,
    distillation_step,
    generate_e3_forked,
    residual_at,
)
from .taps import PassiveTapBank


def tiny_model():
    cfg = Lfm3Config(
        vocab_size=48,
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation="eager",
    )
    return Lfm3ForCausalLM(cfg).eval().requires_grad_(False)


class InternalsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = tiny_model()
        self.ids = torch.tensor([[1, 3, 4, 5, 6, 7]])

    def test_digest_includes_hidden_features(self):
        from .probe import make_feature_record

        def digest(h):
            return make_feature_record(
                "r", "f", "p", "layer_14", 8, [1], [2], [3], [4], [h], [[1], [2]]
            ).record_digest

        self.assertNotEqual(digest(0), digest(1))

    def test_observation_parity(self):
        from .decode import verify_observation_parity

        for steps in (1, 3):
            report = verify_observation_parity(
                self.model, self.ids[0].tolist(), [], str, steps=steps
            )
            self.assertTrue(report["tokens_identical"])
            self.assertEqual(report["max_diff_passive"], 0)
            self.assertEqual(report["max_diff_zero_edit"], 0)
            self.assertTrue(report["cache_vs_full_top1_agree"])

    def test_cache_respects_configured_window(self):
        ids = torch.ones(1, 253, dtype=torch.long)
        small = self.model(ids, use_cache=True).cache
        with self.assertRaises(ValueError):
            native.extend(small, native.slots(small))
        cfg = self.model.config
        cfg.sliding_window = 512
        model = Lfm3ForCausalLM(cfg).eval().requires_grad_(False)
        cache = model(ids, use_cache=True).cache
        branch = native.extend(cache, native.slots(cache))
        self.assertEqual(int(branch.get_seq_length()), 257)
        self.assertEqual(int(cache.get_seq_length()), 253)

    def test_bank_mask_boundary(self):
        model = self.model
        writer = Writer(64, 128, 6, 2, 4, 16)
        bank = writer([3, 4], model.get_input_embeddings().weight)
        with memory_bank(model, bank, writer.gains()):
            # Padding masks are expanded by the model, not the low-level hook.
            mask = torch.ones_like(self.ids)
            self.assertTrue(
                model(self.ids, attention_mask=mask).logits.isfinite().all()
            )
            attn = model.model.layers[2].self_attn
            hidden = model.get_input_embeddings()(self.ids)
            additive = torch.zeros_like(self.ids, dtype=torch.float32)
            additive[0, -1] = float("-inf")
            with self.assertRaisesRegex(ValueError, "4D"):
                attn(hidden, None, additive)

    def test_probe_surface_and_split_integrity(self):
        from .probe import evaluate_e1_surface, make_feature_record

        records = [
            make_feature_record(
                str(i),
                "sample",
                str(i),
                "layer_14",
                8,
                [i],
                [i],
                [i],
                [i],
                [i],
                [[1.0], [2.0]],
            )
            for i in range(9)
        ]
        labels = [
            {
                "row_id": str(i),
                "target_entity_idx": i % 2,
                "derived_relation": ("eligible", "ineligible", "unresolved")[i % 3],
            }
            for i in range(9)
        ]

        def evaluate(dev, targets):
            return evaluate_e1_surface(
                records[:6], labels[:6], dev, targets, ["layer_14"], [8]
            )

        result = evaluate(records[6:], labels[6:])
        self.assertEqual(len(result["surface"]["layer_14"]["8"]), 9)
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate(records[5:], labels[5:])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate(records[6:] * 2, labels[6:] * 2)
        with self.assertRaisesRegex(ValueError, "alignment"):
            evaluate(records[6:], labels[6:][::-1])

    def test_reject_batch_and_short_cache(self):
        with PassiveTapBank(self.model, [2]) as taps:
            taps.begin_step(active=True)
            with self.assertRaisesRegex(ValueError, "batch"):
                self.model(self.ids.repeat(2, 1), use_cache=False)
        with torch.no_grad():
            short = self.model(self.ids[:, :2], use_cache=True).cache
            with self.assertRaisesRegex(ValueError, "four"):
                native.slots(short)

    def test_saved_heads(self):
        emb = torch.randn(10, 2048)
        delta = load_encoder()(emb[:4])
        self.assertEqual(delta.shape, (2048,))
        self.assertTrue(0 < delta.norm() <= 12.0001)
        self.assertTrue(torch.equal(delta, load_encoder()(emb[:4])))
        writer = load_writer()
        slots = writer([1, 3, 4], emb)
        self.assertEqual(len(slots), 6)
        self.assertTrue(((writer.gains() > 0) & (writer.gains() < 1)).all())
        for pair in slots:
            for v in pair.values():
                self.assertEqual(v.shape, (1, 4, 4, 128))
                self.assertTrue(v.isfinite().all() and v.abs().sum() > 0)
        reader = load_reader()
        scores = reader(emb[0], emb[1:5])
        self.assertEqual([tuple(t.shape) for t in scores], [(1, 4), (1, 5), (1, 5)])
        self.assertTrue(all(t.isfinite().all() for t in scores))
        with self.assertRaises(ValueError):
            reader(emb[0], emb[1:4])

    def test_taps_cache_and_cleanup(self):
        args = (self.model, self.ids[0].tolist(), [], str)
        plain = generate_with_taps(*args, max_new_tokens=8, attach_taps=False)
        observed = generate_with_taps(
            *args, max_new_tokens=8, span_token_indices=[1, 2, 3, 4]
        )
        self.assertEqual(plain.gen_token_ids, observed.gen_token_ids)
        self.assertEqual(set(observed.snapshots), {0, 1, 4, 8})
        self.assertEqual(observed.snapshots[0].span_by_site["layer_14"].shape, (4, 64))
        self.assertEqual(len(observed.snapshots[8].hidden_by_site), 8)
        with self.assertRaises(ValueError):
            PassiveTapBank(self.model, [2, 99]).attach()
        with self.assertRaises(ValueError):
            generate_with_taps(*args, max_new_tokens=1, span_token_indices=[6])
        self.assertFalse(any(m._forward_hooks for m in self.model.modules()))

    def test_probes(self):
        x = np.array([[-2], [-1], [1], [2]])
        y = np.array([0, 0, 1, 1])
        linear = LinearMulticlassProbe(2).fit(x, y)
        np.testing.assert_array_equal(linear.predict(np.array([[-3], [3]])), [0, 1])
        spans = np.tile([[[-1], [1]]], (4, 1, 1))
        shared = SharedCandidateScorer().fit(x, spans, y)
        np.testing.assert_array_equal(
            shared.predict_proba(x, spans[:, ::-1]).argmax(1), 1 - y
        )

    def test_cache_fork(self):
        cache = self.model(self.ids, use_cache=True).cache
        snap = native.snapshot(cache)
        emb = self.model.get_input_embeddings()(self.ids[:, :4])
        suffix = self.ids[:, 4:]
        report = native.replay(self.model, cache, emb, suffix)
        self.assertTrue(report["exact"])
        self.assertGreater(report["n_conv"], 0)
        self.assertGreater(report["kv_only_max_change"], 0)
        block = torch.randn_like(native.slots(cache))
        out = native.inject(self.model, cache, block, suffix, snap)
        zero = native.inject(self.model, cache, torch.zeros_like(block), suffix, snap)
        self.assertFalse(torch.equal(out, zero))
        with self.assertRaises(ValueError):
            native.extend(cache, block[:, :-1])
        native.check_original(snap, cache)

    def test_gates_and_causality(self):
        model = self.model
        writer = Writer(64, 128, 6, 2, 4, 16)
        bank = writer([3, 4], model.get_input_embeddings().weight)
        attn = model.model.layers[2].self_attn

        def run(gains=None, valid=None, last=7):
            cache = model(self.ids[:, :3], use_cache=True).cache
            ids = torch.tensor([[5, 6, last]])
            if gains is None:
                return model(ids, cache=cache, use_cache=True).logits
            with memory_bank(model, bank, gains, valid=valid):
                logits = model(ids, cache=cache, use_cache=True).logits
            self.assertTrue(
                all(l.keys.shape[-2] == 6 for _, l in native.attention(cache))
            )
            return logits

        base = run()
        self.assertTrue(torch.equal(base, run(torch.zeros(6))))
        self.assertTrue(
            torch.equal(base, run(writer.gains(), torch.zeros(4, dtype=torch.bool)))
        )
        active = run(writer.gains())
        self.assertFalse(torch.equal(base, active))
        self.assertTrue(torch.equal(active[:, :2], run(writer.gains(), last=8)[:, :2]))
        active.sum().backward()
        self.assertGreater(writer.raw_gain.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with memory_bank(model, bank, writer.gains()):
                raise RuntimeError("abort")
        self.assertNotIn("forward", vars(attn))
        self.assertTrue(torch.equal(base, run()))

    def test_encoder_and_one_position(self):
        model = self.model
        enc = Rank16FactEncoder(hidden_size=64)
        opt = torch.optim.AdamW(enc.parameters(), lr=3e-3)
        before = enc.up.weight.detach().clone()
        loss = distillation_step(model, enc, opt, [1, 3], [4, 5], 6, [7, 8, 9])
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(before, enc.up.weight))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        base = model(self.ids, use_cache=False).logits
        with residual_at(model, torch.ones(64), 3):
            out = model(self.ids, use_cache=False).logits
        self.assertTrue(torch.equal(base[:, :3], out[:, :3]))
        self.assertFalse(torch.equal(base[:, 3], out[:, 3]))
        args = (model, [1, 3, 4], 5, [], str)
        plain = generate_e3_forked(*args, max_new_tokens=3)
        self.assertEqual(
            plain,
            generate_e3_forked(
                *args,
                mode="internal_delta",
                delta_vec=torch.zeros(64),
                max_new_tokens=3,
            ),
        )
        with self.assertRaises(ValueError):
            generate_e3_forked(*args, mode="typo")
        self.assertFalse(any(m._forward_hooks for m in model.modules()))

    def test_slot_patch_and_receiver_loras(self):
        batch = torch.cat([self.ids, self.ids], dim=0)
        pos = torch.tensor([2, 2])
        with capture_slot(self.model.model.layers[2], pos) as cap:
            base = self.model(batch, use_cache=False).logits
        self.assertEqual(cap[0].shape, (2, 64))
        with write_slot(self.model.model.layers[2], pos, cap[0]):
            same = self.model(batch, use_cache=False).logits
        self.assertTrue(torch.equal(base, same))
        donor = torch.stack([cap[0][0] + 1.0, cap[0][1] - 1.0])
        with write_slot(self.model.model.layers[2], pos, donor):
            patched = self.model(batch, use_cache=False).logits
        self.assertFalse(torch.equal(base, patched))
        with write_slot(self.model.model.layers[2], pos, donor), swap_slot(
            self.model.model.layers[3], pos, 1
        ):
            swapped = self.model(batch, use_cache=False).logits
        self.assertFalse(torch.equal(patched, swapped))
        ref = torch.tensor([[0.0, 0.0], [3.0, 0.0]])
        idx, gap = nearest_signature(torch.tensor([[0.1, 0.0], [2.8, 0.0]]), ref)
        self.assertEqual(idx.tolist(), [0, 1])
        self.assertTrue((gap > 0).all())
        self.assertFalse(any(m._forward_hooks for m in self.model.modules()))
        for name in ("receiver_text17", "receiver_mixed17", "receiver_mixed41"):
            sd = load_receiver_lora(name)
            self.assertEqual(len(sd), 144)

    def test_native_slot_writer_fit_and_span(self):
        torch.manual_seed(7)
        w = NativeSlotWriter(hidden_size=16, width=8)
        x = torch.randn(32, 2, 16)
        x[:16, 1] = 0.0
        y = x * 0.5 + 0.1
        y[:16, 1] = 0.0
        trace = fit_slot_writer(w, x[:24], y[:24], x[24:], y[24:], epochs=3, batch_size=8)
        self.assertEqual(len(trace), 4)
        self.assertLessEqual(trace[-1]["val"], trace[0]["val"] + 1e-4)
        self.assertEqual(expand_slot([1, 2, 3], 1, [9, 10]), [1, 9, 10, 3])
        h = torch.zeros(2, 5, 16)
        out = insert_span(h, torch.tensor([1, 2]), torch.ones(2, 2, 16))
        self.assertTrue(torch.equal(out[0, 1:3], torch.ones(2, 16)))
        self.assertTrue(torch.equal(out[1, 2:4], torch.ones(2, 16)))
        idx, gap = nearest_l2(torch.tensor([[0.1, 0.0]]), torch.tensor([[0.0, 0.0], [2.0, 0.0]]))
        self.assertEqual(idx.tolist(), [0])
        self.assertGreater(gap.item(), 0.0)
        vid, vgap = vocab_cosine(torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        self.assertEqual(vid.tolist(), [0])
        self.assertGreater(vgap.item(), 0.0)
        loaded = load_slot_writer()
        y_loaded = loaded(torch.randn(2, 2, 2048))
        self.assertEqual(tuple(y_loaded.shape), (2, 2, 2048))
        self.assertTrue(torch.isfinite(y_loaded).all())
        loaded_univ = load_universal_slot_writer()
        y_univ = loaded_univ(torch.randn(2, 2, 2048))
        self.assertEqual(tuple(y_univ.shape), (2, 2, 2048))
        self.assertTrue(torch.isfinite(y_univ).all())
