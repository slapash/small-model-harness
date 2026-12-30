"""Immutable inputs, architecture and intervention checks shared by the table studies."""
import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from internals.slot_writer import NativeSlotWriter

REPO = "LiquidAI/LFM3-1.7B"
REV = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
DIGESTS = {
    "configuration_lfm3.py": "176cced35657aedfea7d7002221360582d1c05fcaca882c21508bc3a73b282e5",
    "lfm3_conv.py": "80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4",
    "modeling_lfm3.py": "e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab",
    "config.json": "8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d",
    "tokenizer.json": "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701",
    "model.safetensors": "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330",
}
WRITER = 'internals/weights/universal_slot_writer_b2.safetensors'
W_HASH = '10c77d23929e9763f606eb404113842f00ff6c195a02034087c8f610ea005f66'
N = 1728801536
NW = 589920


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs(local):
    paths = {}
    for name, expected in DIGESTS.items():
        if local:
            if name == 'model.safetensors':
                continue
            path = Path(local)/name
        else:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(REPO, filename=name, revision=REV))
        assert sha(path) == expected, name
        paths[name] = path
    return paths['tokenizer.json']


def parameters(m):
    return sum(p.numel() for p in m.parameters())


def writer(device):
    assert sha(ROOT/WRITER) == W_HASH
    net = NativeSlotWriter()
    net.load_state_dict(load_file(str(ROOT/WRITER)), strict=True)
    assert parameters(net) == NW
    return net.eval().requires_grad_(False).to(device)


def model(local):
    kw = dict(trust_remote_code=True)
    if not local:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        kw.update(revision=REV, code_revision=REV, local_files_only=True)
    cfg = AutoConfig.from_pretrained(local or REPO, **kw)
    assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.bos_token_id) == (2048, 24, 124894)
    assert cfg.layer_types[:5] == ['conv', 'conv', 'full_attention', 'conv', 'sliding_attention']
    kw['attn_implementation'] = 'sdpa'
    if local:
        with torch.device('meta'):
            full = AutoModelForCausalLM.from_config(cfg, **kw)
            assert parameters(full) == N
        cfg.hidden_size, cfg.head_dim, cfg.intermediate_size = 64, 16, 128
        cfg.num_attention_heads, cfg.num_key_value_heads = 4, 2
        cfg.num_hidden_layers, cfg.layer_types = 5, cfg.layer_types[:5]
        m = AutoModelForCausalLM.from_config(cfg, **kw).float()
    else:
        m = AutoModelForCausalLM.from_pretrained(
            REPO, config=cfg, dtype=torch.bfloat16, use_safetensors=True, **kw).to('cuda')
        assert parameters(m) == N and all(p.dtype == torch.bfloat16 for p in m.parameters())
    m.eval().requires_grad_(False)
    assert m.config._attn_implementation == 'sdpa' and not hasattr(m, 'peft_config')
    assert m.get_input_embeddings().weight.data_ptr() == m.lm_head.weight.data_ptr()
    assert not any(p.requires_grad for p in m.parameters())
    return m


def forward(m, ids, cols=None, write=None, capture=None, site=2):
    """No cache; identical program for identity check, active write and oracle read."""
    def hook(module, args, h):
        z = h[:, cols]
        if capture is not None:
            capture.append(z.clone())
        if write is not None:
            assert write.shape == z.shape and write.dtype == z.dtype
            out = h.clone()
            out[:, cols] = write
            return out
    handle = None
    if cols is not None:
        assert len(set(cols)) == len(cols) and min(cols) >= 0 and max(cols) < ids.shape[1]
        handle = m.model.layers[site].register_forward_hook(hook)
    try:
        return m(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    finally:
        if handle is not None:
            handle.remove()


def read(m, x, cols, site=2):
    saved = []
    forward(m, x, cols, capture=saved, site=site)
    z, = saved
    return z


def parity(m, x, cols, site=2):
    saved = []
    off = forward(m, x)
    tap = forward(m, x, cols, capture=saved, site=site)
    z, = saved
    identity = forward(m, x, cols, z + torch.zeros_like(z), site=site)
    active = forward(m, x, cols, -z, site=site)
    try:
        forward(m, x, cols, z[:, :0], site=site)
    except AssertionError:
        pass
    else:
        raise RuntimeError('malformed intervention accepted')
    assert not m.model.layers[site]._forward_hooks
    after = forward(m, x)
    diff = {name: float((v-off).abs().max()) for name, v in
            [('tap', tap), ('identity', identity), ('active', active), ('after', after)]}
    assert all(torch.equal(off, t) for t in (tap, identity, after))
    assert diff['active'] > 0 and torch.isfinite(active).all()
    return diff
