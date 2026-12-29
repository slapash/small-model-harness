"""Direct four-position messages. No token or convolution update at injection."""

from copy import deepcopy

import torch
from torch import nn


def _state(layer):
    if isinstance(getattr(layer, "keys", None), torch.Tensor):
        return "attention", (layer.keys, layer.values)
    state = layer.conv_states
    if isinstance(state, dict):  # transformers 5.24 uses indexed slots
        if not (set(state) == {0}):
            raise AssertionError("unexpected convolution state layout")
        state = (state[0],)
    if isinstance(state, torch.Tensor):
        state = (state,)
    if not (len(state) > 0 and all(isinstance(x, torch.Tensor) for x in state)):
        raise AssertionError(
            "Cache invariant failed: len(state) > 0 and all((isinstance(x, torch.Tensor) for x in state))"
        )
    return "conv", tuple(state)


def snapshot(base):
    return [
        (k, tuple(t.detach().clone() for t in tensors))
        for k, tensors in map(_state, base.layers)
    ]


def _equal(x, y):
    if not (x.shape == y.shape and x.dtype == y.dtype):
        raise AssertionError(
            "Cache invariant failed: x.shape == y.shape and x.dtype == y.dtype"
        )
    # Check bits (including the sign bit of zero) rather than a tolerance.
    return (x.contiguous().view(torch.uint8) == y.contiguous().view(torch.uint8)).all()


def check_original(snap, base):
    checks = []
    for (k, a), (k2, b) in zip(snap, map(_state, base.layers), strict=True):
        if not (k == k2):
            raise AssertionError("Cache invariant failed: k == k2")
        checks.extend(_equal(x, y) for x, y in zip(a, b, strict=True))
    if not (torch.stack(checks).all().item()):
        raise AssertionError("original prefill changed")


def check_branch(snap, branch, added):
    checks = []
    for (k, a), (k2, b) in zip(snap, map(_state, branch.layers), strict=True):
        if not (k == k2):
            raise AssertionError("Cache invariant failed: k == k2")
        for x, y in zip(a, b, strict=True):
            if k == "conv":
                # The *copy* must be allowed to advance its own rolling history.
                if not (x.size() == y.size() and x.dtype == y.dtype):
                    raise AssertionError(
                        "Cache invariant failed: x.size() == y.size() and x.dtype == y.dtype"
                    )
            else:
                if not (y.size(-2) == x.size(-2) + added):
                    raise AssertionError(
                        "Cache invariant failed: y.size(-2) == x.size(-2) + added"
                    )
                checks.append(_equal(x, y[..., : x.size(-2), :]))
    if not (torch.stack(checks).all().item()):
        raise AssertionError("branch overwrote attention prefix")


SLOTS = 4


class KVBank(nn.Module):
    def __init__(self, initial):
        super().__init__()
        if (
            initial.ndim != 6
            or initial.size(0) != 4
            or initial.size(2) != 2
            or initial.size(-2) != SLOTS
        ):
            raise ValueError("expected [4,layers,2,heads,4,dim]")
        self.blocks = nn.Parameter(initial.detach().float().clone())

    def forward(self, probabilities):
        return (probabilities.float() @ self.blocks.flatten(1)).reshape(
            -1, *self.blocks.shape[1:]
        )


def attention(cache):
    return [
        (i, layer)
        for i, layer in enumerate(cache.layers)
        if isinstance(getattr(layer, "keys", None), torch.Tensor)
    ]


def slots(cache):
    layers = attention(cache)
    if not layers or any(
        x.keys.size(-2) < SLOTS or x.values.size(-2) < SLOTS for _, x in layers
    ):
        raise ValueError("Need four cached positions in each attention layer")
    return torch.stack(
        [
            torch.stack([x.keys[:, :, -SLOTS:, :], x.values[:, :, -SLOTS:, :]], 1)
            for _, x in layers
        ],
        1,
    )


def validate_copy(snap, branch, block):
    check_branch(snap, branch, SLOTS)
    checks = [
        _equal(x, y)
        for (kind, tensors), layer in zip(snap, branch.layers, strict=True)
        if kind == "conv"
        for x, y in zip(tensors, _state(layer)[1], strict=True)
    ]
    copied = slots(branch)
    checks.append(_equal(copied, block.to(copied.dtype)))
    if not (torch.stack(checks).all().item()):
        raise AssertionError(
            "new KV mismatch or convolution history advanced by injector"
        )


def extend(cache, block, snap=None):
    branch = deepcopy(cache)
    layers = attention(branch)
    if not layers:
        raise ValueError("cache has no attention layers")
    b, h, t, d = layers[0][1].keys.shape
    if tuple(block.shape) != (b, len(layers), 2, h, SLOTS, d) or any(
        lay.keys.shape != (b, h, t, d)
        or (
            getattr(lay, "sliding_window", None) is not None
            and t + SLOTS >= lay.sliding_window
        )
        for _, lay in layers
    ):
        raise ValueError("unexpected cache dimensions or risk of sliding eviction")
    for j, (i, layer) in enumerate(layers):
        k, v = block[:, j].to(layer.keys.dtype).unbind(1)
        branch.update(k.contiguous(), v.contiguous(), i)
    if snap is not None:
        if not (int(branch.get_seq_length()) == t + SLOTS):
            raise AssertionError(
                "Cache invariant failed: int(branch.get_seq_length()) == t + SLOTS"
            )
        validate_copy(snap, branch, block)
        check_original(snap, cache)
    return branch


def continue_suffix(model, branch, suffix):
    return (
        model(input_ids=suffix, cache=branch, use_cache=True, logits_to_keep=1)
        .logits[:, -1]
        .float()
    )


def inject(model, cache, block, suffix, snap=None):
    out = extend(cache, block, snap)
    result = continue_suffix(model, out, suffix)
    if snap is not None:
        check_branch(snap, out, SLOTS + suffix.size(1))
        check_original(snap, cache)
    return result


@torch.no_grad()
def realize(model, cache, embeddings, snap=None):
    if not (embeddings.size(1) == SLOTS):
        raise AssertionError("Cache invariant failed: embeddings.size(1) == SLOTS")
    branch = deepcopy(cache)
    model(
        inputs_embeds=embeddings.to(model.get_input_embeddings().weight.dtype),
        cache=branch,
        use_cache=True,
        logits_to_keep=1,
    )
    if snap is not None:
        check_branch(snap, branch, SLOTS)
        check_original(snap, cache)
    return branch


@torch.no_grad()
def replay(model, cache, embeddings, suffix):
    """Dev instrument check only. Reconstruct a normal two-step continuation."""
    snap = snapshot(cache)
    native = realize(model, cache, embeddings, snap)
    captured = slots(native)
    direct = extend(cache, captured, snap)
    kv_only = continue_suffix(model, deepcopy(direct), suffix)
    count = 0
    for j, (kind, _) in enumerate(snap):
        if kind == "conv":
            direct.layers[j] = deepcopy(native.layers[j])
            count += 1
    check_original(snapshot(native), direct)
    expected = continue_suffix(model, native, suffix)
    reconstructed = continue_suffix(model, direct, suffix)
    if not (_equal(reconstructed, expected).item()):
        raise AssertionError("reconstructed continuation not bitwise identical")
    check_original(snap, cache)
    return {
        "exact": True,
        "n_conv": count,
        "rows": len(suffix),
        "kv_only_max_change": (kv_only - expected).abs().max().item(),
        "kv_only_flips": (kv_only.argmax(1) != expected.argmax(1)).sum().item(),
    }
