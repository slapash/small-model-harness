"""Greedy multi-token spans: preflight, lock, one held-out evaluation."""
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
from frozen import parity, read, forward
from strata import BANDS, allocate as previous, validate as within
from gain import EXPS as LAST, allocate as prior5, validate as prevcheck
from prefix import EXPS as SIX, allocate as prior6, validate as v6
from prefix_probe import encode
from quad import EXPS, allocate, validate
from span import WIDTHS, allocate8, validate8, results
from depth import SITES, ARMS9, halo, grades, route9, aligned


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
    assert digest(ids) == 'ae2e52d1f9a2bdad19b7cb3cd105fd148a69315cbcda8c7d5ae7968cf257d2bd'
    old += ids
    panels = allocate8(rest[2080:], excluded | set(old))
    ids = [v for name in WIDTHS for split in ('dev', 'test')
           for v in validate8(name, panels[name+'_'+split])]
    assert len(set(old+ids)) == len(old+ids) == 12244
    assert digest(ids) == '39554946878aa1bd5b614dad08d4c12b17975eaf494652b4c4f8d1d6f94bede4'
    old += ids
    panels = allocate8(rest[2080:], excluded | set(old))
    ids = [v for name in WIDTHS for split in ('dev','test') for v in validate8(name,panels[name+'_'+split])]
    assert len(set(old+ids)) == len(old+ids) == 14008
    assert all(enc('<|startoftext|>'+text[v]) == [BOS, v] for v in ids)
    selected = {sp: panels[exp+'_'+sp] for sp in ('dev', 'test')}
    batches = {sp: [render(enc, text, p, f) for f in range(len(FORMS))] for sp, p in selected.items()}
    checks = dict(panels={k: digest(v) for k, v in panels.items()}, distinct_ids=len(set(old+ids)),
                  prior_sha=digest(old), new_sha=digest(ids), rendered=digest(batches), bos=BOS,
                  slots=batches['dev'][0]['cols'], lengths=[len(b['neutral'][0]) for b in batches['dev']])
    return selected, batches, checks


def render(enc, text, panel, form):
    width = len(panel[0]['answers'][0])
    visible, neutral, prefixes, seqs = [], [], [], []
    targets = {v for r in panel for seq in r['answers'] for v in seq}
    cols = None
    for r in panel:
        def listing(values):
            return PRE+FORMS[form]+'\n'.join('-'+text[k]+':'+''.join(text[t] for t in seq)
                                       for k,seq in zip(r['keys'], values, strict=True))
        base = listing([[BLANK]*width]*2)
        for i in (0,2):
            values = r['answers'][i:i+2]
            for seq in values:
                assert enc('<|startoftext|>'+''.join(text[t] for t in seq)) == [BOS]+seq
            seqs.extend(values)
            shown = listing(values)
            prefix = enc(shown+POST)
            prefixes.append(prefix)
            for key in r['keys']:
                suffix = POST+'-'+text[key]+':'
                x, z = enc(shown+suffix), enc(base+suffix)
                assert x[:len(prefix)] == prefix and x[len(prefix):] == z[len(prefix):]
                assert x[0] == z[0] == BOS and x.count(BOS) == z.count(BOS) == 1
                assert targets.isdisjoint(z) and len(x) == len(z)
                where = [j for j,v in enumerate(z) if v == BLANK]
                if cols is None:
                    cols = where
                assert cols == where and [j for j,(u,v) in enumerate(zip(x,z)) if u!=v] == cols
                assert [x[j] for j in cols] == sum(values,[])
                assert all(cols[j] == cols[j-1]+1 for j in range(2*width) if j%width)
                visible.append(x)
                neutral.append(z)
    assert all(z == neutral[i^2] for i,z in enumerate(neutral))
    assert len({len(z) for z in visible}) == len({len(z) for z in prefixes}) == 1
    return dict(visible=visible, neutral=neutral, prefixes=prefixes, seqs=seqs, cols=cols, width=width)


def generate(m, rows, width, cols, write=None, site=2):
    # Fixed horizon. Never feed a target; a tied argmax is recorded and fails scoring.
    observations = []
    for start in range(0, len(rows), 32):
        ids = torch.tensor(rows[start:start+32], device=m.device)
        payload = None if write is None else write[start:start+32]
        history = []
        for _ in range(width):
            logits = forward(m, ids, None if payload is None else cols, payload, site=site)
            assert torch.isfinite(logits).all()
            pick = logits.argmax(-1, keepdim=True)
            top = logits.topk(2,dim=-1).values
            assert torch.equal(top[:, :1], logits.gather(1,pick))
            history.append(torch.cat([pick.float(),top],-1))
            ids = torch.cat([ids,pick],dim=1)
        observations.extend([[[int(t),a,b] for t,a,b in row] for row in torch.stack(history,1).tolist()])
    return observations


def record(m, panel, data, arm, write=None, cols=None, site=2):
    rows = data['visible' if arm == 'visible' else 'neutral']
    obs = generate(m, rows, data['width'], cols, write, site)
    return dict(obs=obs, stats=results(panel, obs))


def trace_for(m, data, n):
    length, cols = len(data['prefixes'][0]), data['cols']
    assert m.config.conv_L_cache == 7
    trace = dict(cols=cols, expanded=halo(cols,length), length=length, kernel=7,
                 donors=2*n, flip=[i^1 for i in range(2*n)])
    route9(trace, n, data['width'])
    return trace


def complete(m, panel, data, vis):
    arms = dict(visible=vis, blank=record(m, panel, data, 'blank'))
    trace = trace_for(m, data, len(panel))
    prefixes = torch.tensor(data['prefixes'], device=m.device)
    assert len(prefixes) == trace['donors']
    for name, site in SITES.items():
        cols = trace['expanded' if name == 'halo' else 'cols']
        native = torch.cat([read(m, batch, cols, site=site) for batch in prefixes.split(32)])
        for arm, values in [(name,native), (name+'_wrong',native[trace['flip']])]:
            writes = values.repeat_interleave(2, dim=0)
            arms[arm] = record(m, panel, data, arm, writes, cols, site)
        assert arms[name+'_wrong']['obs'] == [arms[name]['obs'][i^2] for i in range(4*len(panel))]
        print(now(), name, arms[name]['stats']['prefix'], flush=True)
    assert set(arms) == set(ARMS9)
    return arms, trace


def preflight(m, batches):
    data = batches['dev'][0]
    trace = trace_for(m, data, 1)
    ids = torch.tensor(data['neutral'][:4], device=m.device)
    plain = generate(m, data['neutral'][:4], data['width'], None)
    checks = {k:[] for k in SITES}
    for j in range(data['width']):
        tail = torch.tensor([[v[0] for v in row[:j]] for row in plain], device=m.device, dtype=torch.long)
        step = torch.cat([ids,tail],1)
        for name, site in SITES.items():
            cols = trace['expanded' if name == 'halo' else 'cols']
            checks[name].append(parity(m, step, cols, site=site))
    return dict(checks['b2'][0], steps_checked=data['width'], sample=trace, checks=checks)


def grade(arms):
    return grades({name: rec['stats'] for name, rec in arms.items()}, aligned(arms))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('experiment', choices=WIDTHS)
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
    paths = ['overnight/'+s+'.py' for s in ['depth_probe', 'depth', 'span', 'quad', 'prefix_probe', 'prefix', 'gain', 'strata', 'lex_probe', 'lexical', 'probe', 'frozen', 'tables', 'panels', 'grade']]
    paths += ['internals/slot_writer.py', 'internals/__init__.py']
    hashes = {p: sha(ROOT/p) for p in paths}
    tokfile = inputs(args.cpu)
    panels, batches, splits = build(tokfile, exp)
    contract = dict(experiment=exp, revision=REV, sources=hashes, digests=DIGESTS,
                    model_params=N, writer_params=NW, writer_sha=W_HASH, split=splits,
                    site=SITES, cache=False, attention='sdpa', forms=list(FORMS))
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
        diff = preflight(m, batches)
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
        arms, trace = complete(m, dev, batches['dev'][choice], screen[choice])
        lock = dict(choice=choice, dev_arms=arms, dev_screen=screen, verdict=grade(arms)[0],
                    route=trace, base=grade(arms)[1], challenger=grade(arms)[2],
                    locked_at=now(), contract_sha=digest(contract))
        save(args.output.with_suffix('.lock.json'), lock)
        print(now(), 'dev locked', choice, lock['verdict'], digest(lock), flush=True)
        test, applied = {}, None
        if ok:
            data = batches['test'][choice]
            vis = record(m, panels['test'], data, 'visible')
            test, applied = complete(m, panels['test'], data, vis)
        assert versions(m, net) == baseline
        final, original, challenger = grade(test) if test else ('dev_visible_gate',)*3
        save(args.output, dict(cpu=cpu, device=torch.cuda.get_device_name(), env=env,
              parity=diff, panels=panels, lock=lock, lock_sha=digest(lock), test=test, route=applied,
              verdict=final, base=original, challenger=challenger, immutable=True, peak_vram_bytes=torch.cuda.max_memory_allocated(),
              finished_at=now(), seconds=round(time.monotonic()-t, 3)))
        print(now(), 'FINISHED', final, sha(args.output), flush=True)


if __name__ == '__main__':
    main()