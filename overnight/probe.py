"""One fresh, write-once dev → gate → test invocation. See README.md."""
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
from panels import build
from tables import ARMS, CODES, EXPS, FORMS, eligible, verdict


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, separators=(',', ':'))
        f.write('\n')


def top(logits):
    assert logits.shape[1] == 128000 and torch.isfinite(logits).all()
    val, idx = logits.topk(2, dim=-1)
    return [[int(i), a, b] for i, (a, b) in zip(idx[:, 0].tolist(), val.tolist())]


def bank(m, net):
    device = m.device
    codes = torch.tensor(CODES, device=device)
    raw = m.get_input_embeddings()(codes)
    sentences = torch.tensor([[597, 2431, 355, v] for v in CODES], device=device)
    independent = read(m, sentences, [3])[:, 0]
    # Full writer on CPU checks input/shape; only the small-model dry-run uses zero padding.
    padded = torch.nn.functional.pad(raw.float(), (0, net.d-raw.shape[-1]))
    y = net(torch.stack([padded, torch.zeros_like(padded)], dim=1))[:, 0]
    assert y.shape == (4, 2048) and torch.isfinite(y).all()
    if device.type == 'cuda':
        assert raw.shape == y.shape
    learned = y[:, :raw.shape[-1]].to(raw.dtype)
    assert torch.unique(learned.float(), dim=0).shape[0] == 4
    return dict(standalone=independent, raw=raw, writer=learned)


def evaluate(m, data, arm, values=None, limit=32):
    k = len(data['cols'])
    ids = data['visible' if arm == 'visible' else 'neutral']
    preds = []
    # Never split a pair; payload is assembled once per map, before the k queries.
    assert limit % (2*k) == 0
    for i in range(0, len(ids), limit):
        x = torch.tensor(ids[i:i+limit], device=m.device)
        a, b = i//k, (i+len(x))//k
        if arm in ('visible', 'blank'):
            out = forward(m, x)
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
        preds.extend(top(out))
    return preds


def record(m, panel, data, arm, values=None):
    obs = evaluate(m, data, arm, values)
    if arm == 'blank':
        k = len(panel[0]['keys'])
        assert all(obs[i:i+k] == obs[i+k:i+2*k] for i in range(0, len(obs), 2*k))
    s = score(panel, obs)
    print(now(), arm, s['full'], '/', s['sets'], 'changed', s['changed_both'],
          'reverse', s['reverse_full'], 'invalid', s['invalid'], flush=True)
    return dict(obs=obs, stats=s)


def complete(m, panel, data, visible, values):
    results = {'visible': visible}
    if eligible(visible['stats']):
        for arm in ARMS[1:]:
            results[arm] = record(m, panel, data, arm, values)
    return results


def decision(results):
    return verdict({a: rec['stats'] for a, rec in results.items()})


def preflight(m, net, batches):
    b = batches['dev'][0]
    diff = parity(m, torch.tensor(b['neutral'][:4], device=m.device), b['cols'])
    if m.device.type == 'cpu':
        vals = bank(m, net)
        sample = {k: v[:(2 if k in ('maps', 'prefixes') else 2*len(b['cols']))] for k,v in b.items()}
        sample['cols'] = b['cols']
        out = {a: evaluate(m, sample, a, vals) for a in ARMS}
        k = len(b['cols'])
        assert out['writer'] == out['wrong'][k:]+out['wrong'][:k]
        assert out['blank'][:k] == out['blank'][k:]
    return diff


def versions(m, net):
    return [p._version for mod in (m, net) for p in mod.parameters()]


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
    paths = ['overnight/'+s+'.py' for s in ['probe', 'frozen', 'tables', 'panels', 'grade']]
    paths += ['internals/slot_writer.py', 'internals/__init__.py']
    hashes = {p: sha(ROOT/p) for p in paths}
    tokfile = inputs(args.cpu)
    panels, batches, splits = build(tokfile, exp)
    contract = dict(experiment=exp, revision=REV, sources=hashes, digests=DIGESTS,
                    model_params=N, writer_params=NW, writer_sha=W_HASH, split=splits,
                    site=2, cache=False, attention='sdpa', forms=list(FORMS))
    if args.gpu:
        cpu = json.loads(args.gpu.read_text())
        assert cpu['contract'] == contract and cpu['device'] == 'cpu'
        assert cpu['parity']['identity'] == 0 and cpu['parity']['active'] > 0
    m, net = model(args.cpu), writer('cpu' if args.cpu else 'cuda')
    baseline = versions(m, net)
    env = dict(torch=str(torch.__version__), transformers=transformers.__version__,
               tokenizers=tokenizers.__version__, dtype=str(m.dtype), context=m.config.max_position_embeddings)
    with torch.no_grad():
        diff = preflight(m, net, batches)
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
        arms = complete(m, dev, batches['dev'][choice], screen[choice], values)
        lock = dict(choice=choice, dev_arms=arms, dev_screen=screen, verdict=decision(arms),
                    locked_at=now(), contract_sha=digest(contract))
        save(args.output.with_suffix('.lock.json'), lock)
        print(now(), 'dev locked', choice, lock['verdict'], digest(lock), flush=True)
        test = {}
        if ok:
            data = batches['test'][choice]
            vis = record(m, panels['test'], data, 'visible')
            test = complete(m, panels['test'], data, vis, values)
        assert versions(m, net) == baseline
        final = decision(test) if test else 'dev_visible_gate'
        save(args.output, dict(cpu=cpu, device=torch.cuda.get_device_name(), env=env,
              parity=diff, panels=panels, lock=lock, lock_sha=digest(lock), test=test,
              verdict=final, immutable=True, peak_vram_bytes=torch.cuda.max_memory_allocated(),
              finished_at=now(), seconds=round(time.monotonic()-t, 3)))
        print(now(), 'FINISHED', final, sha(args.output), flush=True)


if __name__ == '__main__':
    main()
