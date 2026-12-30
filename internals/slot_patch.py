"""Single-site residual interventions for uncached forward passes.

Used by the native-slot lookup circuit study (working/slot_circuit/).
Hooks never mutate hidden states in place and assert single invocation per call.
"""

from contextlib import contextmanager
import torch


@contextmanager
def hook_block_output(module, fn):
    """Apply ``fn(hidden_states)`` to a 3D ``[batch, seq, hidden]`` module output."""
    calls = []

    def apply(_module, _args, out):
        x = out[0] if isinstance(out, tuple) else out
        if x.ndim != 3:
            raise ValueError("expected 3D tensor [batch, seq, channels]")
        y = fn(x)
        calls.append(1)
        if y is not None:
            return (y,) + out[1:] if isinstance(out, tuple) else y
        return None

    handle = module.register_forward_hook(apply)
    try:
        yield
        if len(calls) != 1:
            raise RuntimeError(f"expected 1 hook call, got {len(calls)}")
    finally:
        handle.remove()


def write_slot(module, pos, value):
    """Replace hidden states at token indices ``pos`` with ``value`` (shape ``[B, D]``)."""
    def fn(x):
        if value.shape != (len(x), x.shape[-1]) or len(pos) != len(x) or value.dtype != x.dtype:
            raise ValueError("slot write shape or dtype mismatch")
        y = x.clone()
        y[torch.arange(len(x), device=x.device), pos] = value
        return y

    return hook_block_output(module, fn)


def swap_slot(module, pos, xor_mask):
    """Swap hidden states at ``pos`` with twin ``idx ^ xor_mask`` inside a batch."""
    def fn(x):
        ix = torch.arange(len(x), device=x.device)
        donor = ix ^ xor_mask
        if len(pos) != len(x) or not torch.equal(pos, pos[donor]):
            raise ValueError("swap position mismatch between twins")
        y = x.clone()
        y[ix, pos] = x[donor, pos]
        return y

    return hook_block_output(module, fn)


@contextmanager
def capture_slot(module, pos=None):
    """Capture a cloned residual tensor (full sequence if ``pos is None``, else ``[B, D]``)."""
    captured = []

    def grab(x):
        if pos is None:
            captured.append(x.clone())
        else:
            captured.append(x[torch.arange(len(x), device=x.device), pos].clone())

    with hook_block_output(module, grab):
        yield captured


def nearest_signature(x, ref):
    """Return nearest reference index and L2^2 gap to runner-up for each row of ``x``."""
    dist = (x.float()[:, None] - ref.float()[None]).square().sum(-1)
    vals, idx = dist.topk(2, dim=1, largest=False)
    gap = vals[:, 1] - vals[:, 0]
    if not torch.isfinite(dist).all() or not (gap > 0).all():
        raise ValueError("ambiguous or nonfinite nearest-signature match")
    return idx[:, 0], gap
