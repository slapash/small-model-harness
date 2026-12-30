"""Stratified lexical transport: preflight, lock, one held-out evaluation."""
import argparse
import json
import time
from pathlib import Path

import torch
import tokenizers
import transformers
from frozen import (N, NW, REV, DIGESTS, W_HASH, ROOT, inputs, sha, writer, model,
                    read, parity, parameters)
from grade import choose, digest
from panels import wordbank
from probe import now, save, evaluate, versions
from tables import ARMS, BLANK, BOS, PRE, POST, FORMS, eligible
from lex_probe import render, bank, record
from lexical import score
from strata import BANDS as EXPS, allocate, validate, grades


def build(path, exp):
    tok = tokenizers.Tokenizer.from_file(str(path))
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids
    assert enc(' item') == [BLANK] and enc(PRE)[0] == BOS
    excluded = set(enc('The object is')) | {BLANK}
    for form in FORMS:
        excluded.update(enc(PRE+form+'- item: item'+POST+'- item:'))
    words = wordbank(tok)
    old = [enc(' '+w)[0] for w in words[:1760]]
    text = {BLANK: ' item'}
    rest = []
    for word in words[1760:]:
        v, = enc(' '+word)
        if v not in excluded:
            rest.append(v)
            text[v] = ' '+word
    assert digest(old) == '1108f5c3d5434ce63c818658814d1c8eccab536796136792642bb65277f23bb3'
    assert digest(rest[:2080]) == 'd26f2736fc02586e0fe6d17c4c1e3a5f23a9e4c32dd55df98b69b5198d52df47'
    old += rest[:2080]
    panels = allocate(rest[2080:], excluded | set(old))
    ids = [v for name in EXPS for split in ('dev', 'test')
           for v in validate(name, panels[name+'_'+split])]
    assert len(set(old+ids)) == 5280
    assert all(enc('The object is'+text[v]) == [597, 2431, 355, v] for v in ids)
    selected = {sp: panels[exp+'_'+sp] for sp in ('dev', 'test')}
    batches = {sp: [render(enc, text, p, f) for f in range(len(FORMS))] for sp, p in selected.items()}
    checks = dict(panels={k: digest(v) for k, v in panels.items()}, distinct_ids=len(set(old+ids)),
                  prior_sha=digest(old), new_sha=digest(ids), rendered=digest(batches), bos=BOS,
                  slots=batches['dev'][0]['cols'], lengths=[len(b['neutral'][0]) for b in batches['dev']])
    return selected, batches, checks


def complete(m, net, panel, data, visible):
    results = {'visible': visible}
    values = bank(m, net, data['codes'])
    for arm in ARMS[1:]:
        results[arm] = record(m, panel, data, arm, values)
    k = len(data['cols'])
    z = results['writer']['obs']
    assert results['wrong']['obs'] == [z[i ^ k] for i in range(len(z))]
    # Execute a fresh swapped run, not a permutation of recorded predictions.
    swapped = evaluate(m, data, 'wrong', {'writer': values['standalone']})
    z = results['standalone']['obs']
    assert swapped == [z[i ^ k] for i in range(len(z))]
    results['standalone_wrong'] = dict(obs=swapped, stats=score(panel, swapped))
    print(now(), 'standalone_wrong reverse', results['standalone_wrong']['stats']['reverse_full'], flush=True)
    return results


def grade(arms):
    return grades({name: rec['stats'] for name, rec in arms.items()})


def preflight(m, net, batches):
    b = batches['dev'][0]
    diff = parity(m, torch.tensor(b['neutral'][:4], device=m.device), b['cols'])
    if m.device.type == 'cpu':
        vals = bank(m, net, b['codes'])
        sample = {k: v[:(2 if k in ('maps', 'prefixes') else 2*len(b['cols']))] for k,v in b.items()}
        sample['cols'] = b['cols']
        out = {a: evaluate(m, sample, a, vals) for a in ARMS}
        k = len(b['cols'])
        assert out['writer'] == out['wrong'][k:]+out['wrong'][:k]
        assert out['blank'][:k] == out['blank'][k:]
        swapped = evaluate(m, sample, 'wrong', {'writer': vals['standalone']})
        assert out['standalone'] == swapped[k:]+swapped[:k]
    return diff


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
    paths = ['overnight/'+s+'.py' for s in ['strata_probe', 'strata', 'lex_probe', 'lexical', 'probe', 'frozen', 'tables', 'panels', 'grade']]
    paths += ['internals/slot_writer.py', 'internals/__init__.py']
    hashes = {p: sha(ROOT/p) for p in paths}
    tokfile = inputs(args.cpu)
    panels, batches, splits = build(tokfile, exp)
    contract = dict(experiment=exp, revision=REV, sources=hashes, digests=DIGESTS,
                    model_params=N, writer_params=NW, writer_sha=W_HASH, split=splits,
                    site=2, cache=False, attention='sdpa', forms=list(FORMS))
    if args.cpu:
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled = False
    if args.gpu:
        assert torch.cuda.is_available()
        print(now(), torch.cuda.get_device_name(), N, NW, 'frozen', flush=True)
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
        arms = complete(m, net, dev, batches['dev'][choice], screen[choice])
        lock = dict(choice=choice, dev_arms=arms, dev_screen=screen, verdict=grade(arms)[0],
                    challenger=grade(arms)[1],
                    locked_at=now(), contract_sha=digest(contract))
        save(args.output.with_suffix('.lock.json'), lock)
        print(now(), 'dev locked', choice, lock['verdict'], digest(lock), flush=True)
        test = {}
        if ok:
            data = batches['test'][choice]
            vis = record(m, panels['test'], data, 'visible')
            test = complete(m, net, panels['test'], data, vis)
        assert versions(m, net) == baseline
        final, challenger = grade(test) if test else ('dev_visible_gate',)*2
        save(args.output, dict(cpu=cpu, device=torch.cuda.get_device_name(), env=env,
              parity=diff, panels=panels, lock=lock, lock_sha=digest(lock), test=test,
              verdict=final, challenger=challenger, immutable=True, peak_vram_bytes=torch.cuda.max_memory_allocated(),
              finished_at=now(), seconds=round(time.monotonic()-t, 3)))
        print(now(), 'FINISHED', final, sha(args.output), flush=True)


if __name__ == '__main__':
    main()
