"""Open-vocabulary lexical transport: preflight, lock, one held-out evaluation."""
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
from lexical import EXPS, design, regenerate, score, decision


def render(enc, text, panel, form):
    visible, neutral, prefixes, maps = [], [], [], []
    k = len(panel[0]['keys'])
    codes = sorted({v for r in panel for m in r['values'] for v in m})
    number = {v: i for i, v in enumerate(codes)}
    for r in panel:
        def listing(vs):
            lines = ['-'+text[key]+':'+text[v] for key, v in zip(r['keys'], vs, strict=True)]
            return PRE+FORMS[form]+'\n'.join(lines)
        base = listing([BLANK]*k)
        for vs in r['values']:
            shown = listing(vs)
            prefix = enc(shown)
            prefixes.append(prefix)
            maps.append([number[v] for v in vs])
            for key, gold in zip(r['keys'], vs, strict=True):
                suffix = POST+'-'+text[key]+':'
                x, z = enc(shown+suffix), enc(base+suffix)
                assert x[:len(prefix)] == prefix and x[len(prefix):] == z[len(prefix):]
                assert z[0] == BOS and z.count(BOS) == 1 and number.keys().isdisjoint(z)
                assert len(z) == len(x) and z.count(BLANK) == k and z[-2] == key
                ix = [j for j, v in enumerate(z) if v == BLANK]
                assert [j for j in range(len(x)) if x[j] != z[j]] == ix
                assert [x[j] for j in ix] == vs and max(ix) < len(prefix)
                assert [x[j-2] for j in ix] == r['keys']
                assert {x[j-2]: x[j] for j in ix}[x[-2]] == gold
                assert enc(base+suffix+text[gold]) == z+[gold]
                assert enc(shown+suffix+text[gold]) == x+[gold]
                visible.append(x)
                neutral.append(z)
    assert all(len(x) == len(visible[0]) for x in visible)
    assert all([j for j, v in enumerate(z) if v == BLANK] == ix for z in neutral)
    assert all(neutral[i:i+k] == neutral[i+k:i+2*k] for i in range(0, len(neutral), 2*k))
    return dict(visible=visible, neutral=neutral, prefixes=prefixes, cols=ix, maps=maps, codes=codes)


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
    need = sum(EXPS.values())*80
    ids = []
    for word in words[1760:]:
        v, = enc(' '+word)
        if v not in excluded:
            text[v] = ' '+word
            assert enc('The object is '+word) == [597, 2431, 355, v]
            ids.append(v)
            if len(ids) == need:
                break
    assert len(set(old+ids)) == 1760+need
    offset, panels = 0, {}
    for name, stride in EXPS.items():
        for split, n in [('dev', 16), ('test', 64)]:
            end = offset+n*stride
            p = design(name, ids[offset:end])
            assert regenerate(name, p) == ids[offset:end] and len(p) == n
            panels[name+'_'+split] = p
            offset = end
    selected = {sp: panels[exp+'_'+sp] for sp in ('dev', 'test')}
    batches = {sp: [render(enc, text, p, f) for f in range(len(FORMS))] for sp, p in selected.items()}
    checks = dict(panels={k: digest(v) for k, v in panels.items()}, distinct_ids=len(set(old+ids)),
                  prior_sha=digest(old), new_sha=digest(ids), rendered=digest(batches), bos=BOS,
                  slots=batches['dev'][0]['cols'], lengths=[len(b['neutral'][0]) for b in batches['dev']])
    return selected, batches, checks


def bank(m, net, tokens):
    device = m.device
    codes = torch.tensor(tokens, device=device)
    raw = m.get_input_embeddings()(codes)
    sentences = torch.tensor([[597, 2431, 355, v] for v in tokens], device=device)
    independent = torch.cat([read(m, part, [3])[:, 0] for part in sentences.split(32)])
    # Full writer on CPU checks input/shape; only the small-model dry-run uses zero padding.
    padded = torch.nn.functional.pad(raw.float(), (0, net.d-raw.shape[-1]))
    y = net(torch.stack([padded, torch.zeros_like(padded)], dim=1))[:, 0]
    assert y.shape == (len(tokens), 2048) and torch.isfinite(y).all()
    if device.type == 'cuda':
        assert raw.shape == y.shape
    learned = y[:, :raw.shape[-1]].to(raw.dtype)
    assert torch.unique(learned.float(), dim=0).shape[0] == len(tokens)
    return dict(standalone=independent, raw=raw, writer=learned)


def record(m, panel, data, arm, values=None):
    obs = evaluate(m, data, arm, values)
    if arm == 'blank':
        k = len(panel[0]['keys'])
        assert all(obs[i:i+k] == obs[i+k:i+2*k] for i in range(0, len(obs), 2*k))
    s = score(panel, obs)
    print(now(), arm, s['full'], '/', s['sets'], 'changed', s['changed_both'],
          'reverse', s['reverse_full'], 'outside', s['outside'], 'ties', s['ties'], flush=True)
    return dict(obs=obs, stats=s)


def complete(m, net, panel, data, visible):
    results = {'visible': visible}
    values = bank(m, net, data['codes'])
    for arm in ARMS[1:]:
        results[arm] = record(m, panel, data, arm, values)
    k = len(data['cols'])
    z = results['writer']['obs']
    assert results['wrong']['obs'] == [z[i ^ k] for i in range(len(z))]
    return results


def grade(arms):
    return decision({name: rec['stats'] for name, rec in arms.items()})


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
    paths = ['overnight/'+s+'.py' for s in ['lex_probe', 'lexical', 'probe', 'frozen', 'tables', 'panels', 'grade']]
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
        lock = dict(choice=choice, dev_arms=arms, dev_screen=screen, verdict=grade(arms),
                    locked_at=now(), contract_sha=digest(contract))
        save(args.output.with_suffix('.lock.json'), lock)
        print(now(), 'dev locked', choice, lock['verdict'], digest(lock), flush=True)
        test = {}
        if ok:
            data = batches['test'][choice]
            vis = record(m, panels['test'], data, 'visible')
            test = complete(m, net, panels['test'], data, vis)
        assert versions(m, net) == baseline
        final = grade(test) if test else 'dev_visible_gate'
        save(args.output, dict(cpu=cpu, device=torch.cuda.get_device_name(), env=env,
              parity=diff, panels=panels, lock=lock, lock_sha=digest(lock), test=test,
              verdict=final, immutable=True, peak_vram_bytes=torch.cuda.max_memory_allocated(),
              finished_at=now(), seconds=round(time.monotonic()-t, 3)))
        print(now(), 'FINISHED', final, sha(args.output), flush=True)


if __name__ == '__main__':
    main()