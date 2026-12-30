"""Strict tensor-only loaders. No network access or pickle deserialization."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load

from .gated_kv import Writer
from .reader import Reader
from .residual import Rank16FactEncoder
from .slot_writer import NativeSlotWriter

WEIGHTS = Path(__file__).parent / "weights"


def _restore(name, module, device):
    entry = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8"))[name]
    data = (WEIGHTS / f"{name}.safetensors").read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"checksum mismatch: {name}")
    tensors = load(data)
    if {k: list(t.shape) for k, t in tensors.items()} != entry["tensors"]:
        raise ValueError(f"invalid tensor inventory: {name}")
    if not all(
        t.dtype == torch.float32 and torch.isfinite(t).all() for t in tensors.values()
    ):
        raise ValueError(f"expected finite float32 tensors: {name}")
    module.float().load_state_dict(tensors, strict=True)
    return module.eval().to(device)


def load_reader(device="cpu"):
    return _restore("r1_reader", Reader(), device)


def load_encoder(device="cpu"):
    return _restore(
        "rank16_fact_encoder",
        Rank16FactEncoder(hidden_size=2048, rank=16, max_norm=12.0),
        device,
    )


def load_writer(device="cpu"):
    return _restore("e3r_writer", Writer(2048, 128, 6, 4, 4, 128), device)


def load_slot_writer(device="cpu"):
    """Load the 590K open-vocab native-slot writer (calibrated for LFM3-1.7B rev f72dfe95; needs refit for other backbones/layers)."""
    return _restore("native_slot_writer", NativeSlotWriter(hidden_size=2048, width=96), device)


def load_universal_slot_writer(device="cpu"):
    """Load the 590K mixed-symbol universal block-2 slot writer (needs refit for other backbones/layers)."""
    return _restore("universal_slot_writer_b2", NativeSlotWriter(hidden_size=2048, width=96), device)


def load_receiver_lora(name, device="cpu"):
    """Load one of the rank-8 FFN receiver LoRA state dicts (BF16 tensors)."""
    if name not in {"receiver_text17", "receiver_mixed17", "receiver_mixed41"}:
        raise ValueError(f"unknown receiver LoRA: {name}")
    entry = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8"))[name]
    data = (WEIGHTS / f"{name}.safetensors").read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"checksum mismatch: {name}")
    tensors = load(data)
    if {k: list(t.shape) for k, t in tensors.items()} != entry["tensors"]:
        raise ValueError(f"invalid tensor inventory: {name}")
    if not all(
        t.dtype == torch.bfloat16 and torch.isfinite(t.float()).all()
        for t in tensors.values()
    ):
        raise ValueError(f"expected finite bfloat16 tensors: {name}")
    return {k: t.to(device) for k, t in tensors.items()}
