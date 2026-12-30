"""Four independent lexical slots with early-exit encoders: preflight, lock, one held-out evaluation."""
import argparse
import json
import time
from pathlib import Path

import torch
import tokenizers
import transformers
from frozen import (N, NW, REV, DIGESTS, W_HASH, ROOT, inputs, sha, writer, model,
                    parameters)
from grade import choose, digest
from panels import wordbank
from probe import now, save, versions
from tables import ARMS, BLANK, BOS, PRE, POST, FORMS, eligible
from lex_probe import render, record
from strata import BANDS, allocate as previous, validate as within
from gain import EXPS as LAST, allocate as prior5, validate as prevcheck
from prefix import EXPS as SIX, allocate as prior6, validate as v6
from prefix_probe import complete, preflight
from quad import EXPS, allocate, validate, grades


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
    earlier = previous(rest[2080:], excluded | set(old))
    prev = [v for name in BANDS for split in ('dev', 'test') for v in within(name, earlier[name+'_'+split])]
    assert digest(prev) == '26c63fab61695e8961c233ee2487467a4c37a1e032e6216fc7b2496e98aa5e05'
    old += prev
    fifth = prior5(rest[2080:], excluded | set(old))
    prior = [v for name in LAST for split in ('dev','test') for v in prevcheck(name, fifth[name+'_'+split])]
    assert digest(prior) == 'f57e9d179868be9250896dce80997ee57b015e57b788078fded493e625278c55'
    old += prior
    sixth = prior6(rest[2080:], excluded | set(old))
    prev6 = [v for n in SIX for sp in ('dev','test') for v in v6(n, sixth[n+'_'+sp])]
    assert digest(prev6) == '0689b8d8b9b3ee3b89f917b210c9d8821745b79e3a1830962d19cda1f2ddbcc6'
    old += prev6
    panels = allocate(rest[2080:], excluded | set(old))
    ids = [v for name in EXPS for split in ('dev', 'test')
           for v in validate(name, panels[name+'_'+split])]
    assert len(set(old+ids)) == 10480
    assert all(enc('The object is'+text[v]) == [597, 2431, 355, v] for v in ids)
    assert all(enc(' item item item'+text[v]) == [BLANK]*3+[v] for v in ids)
    assert all(enc('<|startoftext|>'+text[v]) == [BOS, v] for v in ids)
    selected = {sp: panels[exp+'_'+sp] for sp in ('dev', 'test')}
    batches = {sp: [render(enc, text, p, f) for f in range(len(FORMS))] for sp, p in selected.items()}
    checks = dict(panels={k: digest(v) for k, v in panels.items()}, distinct_ids=len(set(old+ids)),
                  prior_sha=digest(old), new_sha=digest(ids), rendered=digest(batches), bos=BOS,
                  slots=batches['dev'][0]['cols'], lengths=[len(b['neutral'][0]) for b in batches['dev']])
    return selected, batches, checks


def grade(arms):
    return grades({name: rec['stats'] for name, rec in arms.items()})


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
    paths = ['overnight/'+s+'.py' for s in ['quad_probe', 'quad', 'prefix_probe', 'prefix', 'gain', 'strata', 'lex_probe', 'lexical', 'probe', 'frozen', 'tables', 'panels', 'grade']]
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
        arms, trace = complete(m, net, dev, batches['dev'][choice], screen[choice], 'bos')
        lock = dict(choice=choice, dev_arms=arms, dev_screen=screen, verdict=grade(arms)[0],
                    route=trace, base=grade(arms)[1], challenger=grade(arms)[2],
                    locked_at=now(), contract_sha=digest(contract))
        save(args.output.with_suffix('.lock.json'), lock)
        print(now(), 'dev locked', choice, lock['verdict'], digest(lock), flush=True)
        test, applied = {}, None
        if ok:
            data = batches['test'][choice]
            vis = record(m, panels['test'], data, 'visible')
            test, applied = complete(m, net, panels['test'], data, vis, 'bos')
        assert versions(m, net) == baseline
        final, original, challenger = grade(test) if test else ('dev_visible_gate',)*3
        save(args.output, dict(cpu=cpu, device=torch.cuda.get_device_name(), env=env,
              parity=diff, panels=panels, lock=lock, lock_sha=digest(lock), test=test, route=applied,
              verdict=final, base=original, challenger=challenger, immutable=True, peak_vram_bytes=torch.cuda.max_memory_allocated(),
              finished_at=now(), seconds=round(time.monotonic()-t, 3)))
        print(now(), 'FINISHED', final, sha(args.output), flush=True)


if __name__ == '__main__':
    main()