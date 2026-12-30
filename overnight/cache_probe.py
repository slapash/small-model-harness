"""Write once and fork the hybrid cache; use full uncached execution as reference."""
import copy
import argparse
import datetime
import json
import time
from pathlib import Path

import torch
import tokenizers
import transformers
from frozen import (N, NW, REV, DIGESTS, W_HASH, ROOT, inputs, sha, writer, model,
                    forward, read, parity, parameters)
from grade import choose, digest, score
from probe import preflight, record, versions, bank, top, now, save
from panels import render, wordbank, panel_map, Tokenizer
from tables import BOS, PRE, CODES, FORMS, LABELS, BLANK, worlds, validate, eligible
from fork_grade import ARMS, EXPS, ranges, compare, decision


def cache_panels(words):
    panels = panel_map(words)
    for i, (kind, task) in enumerate(EXPS.items()):
        start = 800+i*320
        for split, n in [('dev',16),('test',64)]:
            panel = worlds(task, words[start:start+4*n])
            validate(task, panel)
            assert len(panel) == n
            panels[kind+'_'+split] = panel
            start += 4*n
    assert len(set(words[:1760])) == 1760
    return panels


def build(path, exp):
    tok = Tokenizer.from_file(str(path))
    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids
    assert enc(' item') == [BLANK] and enc(PRE)[0] == BOS
    assert [enc('The object is '+v) for v in LABELS] == [[597, 2431, 355, c] for c in CODES]
    words = wordbank(tok)
    panels = cache_panels(words)
    ids = [enc(' '+s)[0] for s in words[:1760]]
    assert len(set(ids)) == 1760
    panels_here = {split: panels[exp+'_'+split] for split in ('dev', 'test')}
    batches = {split: [render(enc, p, f) for f in range(len(FORMS))] for split, p in panels_here.items()}
    checks = dict(panels={k: digest(v) for k, v in panels.items()}, distinct_key_ids=len(set(ids)),
                  rendered=digest(batches), bos=BOS, slots=batches['dev'][0]['cols'],
                  lengths=[len(b['neutral'][0]) for b in batches['dev']])
    return panels_here, batches, checks


def step(m, ids, past=None, cols=None, write=None, capture=None, site=2):
    """Cache; identical program for identity check, active write and oracle read."""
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
        out = m(input_ids=ids, past_key_values=past, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float(), out.past_key_values
    finally:
        if handle is not None:
            handle.remove()


def storages(cache):
    ptrs, kinds = set(), set()
    for layer in cache.layers:
        for name in ('keys', 'values', 'conv_states'):
            obj = getattr(layer, name, None)
            tensors = obj.values() if isinstance(obj, dict) else (obj if isinstance(obj, (tuple, list)) else [obj])
            for tensor in tensors:
                if torch.is_tensor(tensor) and tensor.numel():
                    kinds.add(name)
                    ptrs.add(tensor.untyped_storage().data_ptr())
    assert kinds == {'keys', 'values', 'conv_states'}, kinds
    return ptrs


def branch(cache, length):
    assert cache.get_seq_length() == length
    new = copy.deepcopy(cache)
    assert storages(new).isdisjoint(storages(cache))
    return new


def cached(m, exp, x, cols, payload=None, capture=None):
    assert len(x) % 8 == 0
    start, end = ranges(exp, cols, x.shape[1])
    u = x[::4]
    assert torch.equal(x[:, :end], u[:, :end].repeat_interleave(4, 0))
    rel = None if capture is None and payload is None else [i-start for i in cols]

    def query(shared, rows):
        answers = []
        for j in range(4):
            past = branch(shared, end)
            tail = rows[j::4, end:]
            for tokens in [tail] if exp == 'chunk' else tail.split(1, dim=1):
                out, past = step(m, tokens, past)
            assert past.get_seq_length() == x.shape[1] and shared.get_seq_length() == end
            answers.append(out)
        return torch.stack(answers, dim=1)

    if not start:
        _, shared = step(m, u[:, :end], None, rel, payload, capture)
        return query(shared, x).flatten(0, 1)
    assert torch.equal(u[::2, :start], u[1::2, :start])
    _, header = step(m, u[::2, :start])
    answers = []
    for j in range(2):
        write = None if payload is None else payload[j::2]
        _, shared = step(m, u[j::2, start:end], branch(header, start), rel, write, capture)
        rows = x.view(-1, 2, 4, x.size(1))[:, j].flatten(0, 1)
        answers.append(query(shared, rows))
    return torch.stack(answers, dim=1).flatten(0, 2)


def cache_check(m, net, data, exp):
    cols = data['cols']
    x = torch.tensor(data['neutral'][:8], device=m.device)
    off = cached(m, exp, x, cols)
    capture = []
    tap = cached(m, exp, x, cols, capture=capture)
    z = torch.stack(capture, dim=1).flatten(0, 1)
    ident = cached(m, exp, x, cols, z+torch.zeros_like(z))
    active = cached(m, exp, x, cols, z+1)
    after = cached(m, exp, x, cols)
    assert all(torch.equal(off, out) for out in (tap, ident, after))
    delta = (active-off).abs().max().item()
    assert 0 < delta < float('inf')
    if m.device.type == 'cpu':
        small = {k: v[:8] if k in ('visible','neutral') else v for k, v in data.items()}
        values = bank(m, net)
        arms = {a: evaluate(m, exp, small, a, values) for a in ARMS}
        for idx in (0, 1):
            w = arms['writer'][idx]
            assert w[4:]+w[:4] == arms['wrong'][idx]
    return dict(cache_identity=0, cache_active=delta)


def evaluate(m, exp, data, arm, values=None, limit=32):
    k = len(data['cols'])
    ids = data['visible' if arm == 'visible' else 'neutral']
    preds, branches, diffs = [], [], []
    # Never split a pair; payload is assembled once per map, before the k queries.
    assert limit % (2*k) == 0
    for i in range(0, len(ids), limit):
        x = torch.tensor(ids[i:i+limit], device=m.device)
        a, b = i//k, (i+len(x))//k
        if arm in ('visible', 'blank'):
            out = forward(m, x)
            payload = None
        else:
            cols = data['cols']
            if arm == 'native':
                prefixes = torch.tensor(data['prefixes'][a:b], device=m.device)
                payload = read(m, prefixes, cols)
            else:
                lookup = torch.tensor(data['maps'][a:b], device=m.device)
                payload = values['writer' if arm == 'wrong' else arm][lookup]
                if arm == 'wrong':
                    payload = payload.reshape(-1, 2, k, payload.size(-1)).flip(1).flatten(0, 1)
            assert payload.shape[:2] == (b-a, k)
            out = forward(m, x, cols, payload.repeat_interleave(k, dim=0))
        z = cached(m, exp, x, data['cols'], payload)
        preds.extend(top(out))
        branches.extend(top(z))
        diffs.extend((out-z).abs().amax(-1).tolist())
    return preds, branches, diffs


def complete(m, exp, panel, data, vis, values):
    arms = {}
    for arm in ARMS:
        a, b, d = evaluate(m, exp, data, arm, values)
        if arm == 'visible':
            assert a == vis['obs']
        arms[arm] = dict(fresh=dict(obs=a, stats=score(panel, a)),
                         cached=dict(obs=b, stats=score(panel, b)),
                         diffs=d, agreement=compare(a, b, d))
        print(now(), arm, len(a), arms[arm]['agreement']['same'], max(d), flush=True)
        if not eligible(vis['stats']):
            break
    return arms


def main():
    p = argparse.ArgumentParser()
    p.add_argument('experiment', choices=EXPS)
    p.add_argument('output', type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu', metavar='PINNED_CONFIG_DIR')
    mode.add_argument('--gpu', type=Path, metavar='CPU_RECEIPT')
    args = p.parse_args()
    assert __debug__ and not args.output.exists()
    assert transformers.__version__ == '5.24.1'
    t = time.monotonic()
    torch.manual_seed(991)
    exp = args.experiment
    print(now(), exp, 'checking immutable inputs', flush=True)
    paths = ['overnight/'+s+'.py' for s in ['cache_probe', 'fork_grade', 'probe', 'frozen', 'tables', 'panels', 'grade']]
    paths += ['internals/slot_writer.py', 'internals/__init__.py']
    hashes = {p: sha(ROOT/p) for p in paths}
    tokfile = inputs(args.cpu)
    panels, batches, splits = build(tokfile, exp)
    contract = dict(experiment=exp, revision=REV, sources=hashes, digests=DIGESTS,
                    model_params=N, writer_params=NW, writer_sha=W_HASH, split=splits,
                    site=2, cache=True, attention='sdpa', forms=list(FORMS))
    if args.gpu:
        cpu = json.loads(args.gpu.read_text())
        assert cpu['contract'] == contract and cpu['device'] == 'cpu'
        assert cpu['parity']['identity'] == 0 and cpu['parity']['active'] > 0
        assert cpu['parity']['cache_identity'] == 0 and cpu['parity']['cache_active'] > 0
    if args.cpu:
        # Keep swapped batches bit-exact across CPU row permutations.
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled = False
    m, net = model(args.cpu), writer('cpu' if args.cpu else 'cuda')
    baseline = versions(m, net)
    env = dict(torch=str(torch.__version__), transformers=transformers.__version__,
               tokenizers=tokenizers.__version__, dtype=str(m.dtype), context=m.config.max_position_embeddings)
    with torch.no_grad():
        diff = preflight(m, net, batches)
        diff.update(cache_check(m, net, batches['dev'][0], exp))
        print(now(), 'parity', diff, flush=True)
        if args.cpu:
            assert versions(m, net) == baseline
            save(args.output, dict(device='cpu', contract=contract, env=env, parity=diff,
                                   stub_params=parameters(m), checked_at=now()))
            return
        dev = panels['dev']
        screen = [record(m, dev, data, 'visible') for data in batches['dev']]
        choice = choose([rec['stats'] for rec in screen])
        ok = eligible(screen[choice]['stats'])
        values = bank(m, net) if ok else None
        arms = complete(m, exp, dev, batches['dev'][choice], screen[choice], values)
        lock = dict(choice=choice, dev_arms=arms, dev_screen=screen, verdict=decision(arms),
                    locked_at=now(), contract_sha=digest(contract))
        save(args.output.with_suffix('.lock.json'), lock)
        print(now(), 'dev locked', choice, lock['verdict'], digest(lock), flush=True)
        test = {}
        if ok:
            data = batches['test'][choice]
            vis = record(m, panels['test'], data, 'visible')
            test = complete(m, exp, panels['test'], data, vis, values)
        assert versions(m, net) == baseline
        final = decision(test) if test else 'dev_visible_gate'
        save(args.output, dict(cpu=cpu, device=torch.cuda.get_device_name(), env=env,
              parity=diff, panels=panels, lock=lock, lock_sha=digest(lock), test=test,
              verdict=final, immutable=True, peak_vram_bytes=torch.cuda.max_memory_allocated(),
              finished_at=now(), seconds=round(time.monotonic()-t, 3)))
        print(now(), 'FINISHED', final, sha(args.output), flush=True)


if __name__ == '__main__':
    main()
