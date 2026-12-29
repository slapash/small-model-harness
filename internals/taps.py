"""B4 0B: Passive observation hooks for frozen LFM3-1.7B.

Hooks:
- model.model.embed_tokens
- model.model.layers[i] for i in [2, 6, 10, 14, 18, 22]
- model.model.embedding_norm (falls back to model.model.norm if named norm)

Guarantees:
- Strictly read-only: captures detached last-position vectors (and optional prompt span vectors at t=0).
- Explicit handling of Tensor and tuple outputs.
- Zero mutation of activations or cache state.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

DEFAULT_LAYER_INDICES = (2, 6, 10, 14, 18, 22)


def _extract_tensor(out) -> torch.Tensor:
    if isinstance(out, tuple):
        if len(out) == 0 or not isinstance(out[0], torch.Tensor):
            raise TypeError(f"Expected tuple starting with Tensor, got {type(out)}")
        return out[0]
    if isinstance(out, torch.Tensor):
        return out
    raise TypeError(f"Unsupported hook output type: {type(out)}")


class PassiveTapBank:
    """Attach passive read-only forward hooks and capture detached vectors at requested steps."""

    def __init__(
        self,
        model: torch.nn.Module,
        layer_indices: Sequence[int] = DEFAULT_LAYER_INDICES,
        capture_enabled: bool = True,
    ):
        self.model = model
        self.layer_indices = tuple(layer_indices)
        self.capture_enabled = capture_enabled
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._latest: dict[str, np.ndarray] = {}
        self._span_capture_indices: Sequence[int] | None = None
        self._latest_spans: dict[str, np.ndarray] = {}
        self._active = False

    def _get_backbone(self):
        return self.model.model if hasattr(self.model, "model") else self.model

    def attach(self) -> PassiveTapBank:
        if self._handles:
            return self
        bb = self._get_backbone()
        embed_mod = bb.embed_tokens
        layers = bb.layers
        if any(i < 0 or i >= len(layers) for i in self.layer_indices):
            raise ValueError("bad layer")
        norm_mod = bb.embedding_norm if hasattr(bb, "embedding_norm") else bb.norm

        def make_hook(site_name: str):
            def _hook(module, args, out):
                if not self.capture_enabled or not self._active:
                    return
                t = _extract_tensor(out)
                # Expect (B, T, D) with B == 1 in serial generation
                if t.ndim != 3 or t.shape[0] != 1 or not t.shape[1]:
                    raise ValueError(
                        "Taps expect a nonempty sequence with batch size one"
                    )
                vec = t[0, -1].detach().float().cpu().numpy().copy()
                self._latest[site_name] = vec
                if self._span_capture_indices is not None:
                    idxs = list(self._span_capture_indices)
                    if any(i < 0 or i >= t.size(1) for i in idxs):
                        raise ValueError("invalid span index")
                    span_mat = t[0, idxs].detach().float().cpu().numpy().copy()
                    self._latest_spans[site_name] = span_mat

            return _hook

        self._handles.append(embed_mod.register_forward_hook(make_hook("embed")))
        for li in self.layer_indices:
            self._handles.append(
                layers[li].register_forward_hook(make_hook(f"layer_{li}"))
            )
        self._handles.append(norm_mod.register_forward_hook(make_hook("final_norm")))
        return self

    def begin_step(self, active: bool, span_indices: Sequence[int] | None = None):
        self._active = active
        self._span_capture_indices = span_indices if active else None
        self._latest = {}
        self._latest_spans = {}

    def end_step(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        self._active = False
        self._span_capture_indices = None
        return dict(self._latest), dict(self._latest_spans)

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._active = False

    def __enter__(self) -> PassiveTapBank:
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove()
