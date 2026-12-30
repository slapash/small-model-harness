"""Write shuffled keys, values and query without exposing either in token IDs."""
import argparse
import json
import time
from pathlib import Path
import torch
import tokenizers
import transformers
from frozen import (N, NW, REV, DIGESTS, W_HASH, ROOT, inputs, sha, writer,
                    model, parameters, forward, read, parity)
from grade import digest
from probe import now, save, versions
from tables import FORMS, BLANK, BOS, PRE, POST
from cube import (EXPS, LETTERS, IDS, ARMS, design, validate, rows, TOKEN, gold, score,
                   eligible, choose, check_arms)


def build(path, exp):
    tok = tokenizers.Tokenizer.from_file(str(path))
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids
    assert enc(' item') == [BLANK]
    for xs, vs in zip(LETTERS, IDS):
        assert [enc(' '+x) for x in xs] == [[v] for v in vs]
    bank = design()
    def render(panel, form):
        masked, visible = [], []
        for entry in panel:
            for keys,vals,q in rows(entry):
                lines = ['- '+k+': '+v for k,v in zip(keys,vals)]
                text = PRE+form+'\n'.join(lines)+POST+'- '
                x = enc(PRE+form+'\n'.join('- item: item' for k in keys)+POST+'- item:')
                y = enc(text+q+':')
                assert x[0]==BOS and x.count(BOS)==1 and x[-2]==BLANK
                cols = [i for i,t in enumerate(x) if t==BLANK]
                assert len(cols)==2*len(keys)+1 and cols[-1]==len(x)-2
                z = x.copy()
                for idx,ch in zip(cols,''.join(k+v for k,v in zip(keys,vals))+q,strict=True):
                    z[idx] = TOKEN[ch]
                assert y==z and BLANK not in y
                assert enc(text+q+': '+vals[keys.index(q)]) == y+[TOKEN[vals[keys.index(q)]]]
                masked.append(x)
                visible.append(y)
        assert len({len(x) for x in masked}) == 1
        assert len(set(map(tuple,masked)))==1
        assert len(set(map(tuple,visible))) == len(visible)
        return masked, visible
    panels = bank[exp]
    batches = {k:[render(p,f) for f in FORMS] for k,p in panels.items()}
    return panels, batches, dict(validate(bank), rendered=digest(batches))


def preflight(m, batches):
    checks = []
    for masked,_ in batches['dev']:
        ids = torch.tensor(masked[:8],device=m.device)
        for site in (2,0):
            checks.append(parity(m, ids, [i for i,t in enumerate(masked[0]) if t==BLANK],site=site))
    return dict(checks[0], checks=checks)


def observe(z):
    assert torch.isfinite(z).all()
    ab = z.topk(2).values.tolist()
    return [[idx,a,b] for idx,(a,b) in zip(z.argmax(-1).tolist(),ab)]


def first_pass(m,data):
    masked, visible = data
    assert len(visible)%32==0 and len(visible)==len(masked)
    return [(torch.tensor(masked[i:i+32],device=m.device),
             torch.tensor(visible[i:i+32],device=m.device)) for i in range(0,len(visible),32)]


def answer(m,net,emb,masked,shown,arm):
    if arm=='visible':
        return forward(m,shown)
    if arm=='blank':
        return forward(m,masked)
    cols = torch.where(masked[0]==BLANK)[0].tolist()
    assert cols[-1]==masked.shape[1]-2 and torch.equal(masked,masked[:1].expand_as(masked))
    site = 0 if arm in ('native0','early','early_wrong') else 2
    if arm in ('native','native0'):
        return forward(m,masked,cols,read(m,shown,cols,site=site),site=site)
    payload = shown[:,cols].clone()
    idx = torch.arange(len(shown),device=m.device)
    keys = list(range(0,len(cols)-1,2))
    vals = list(range(1,len(cols)-1,2))
    swaps = {'qswap':(1,[-1]), 'kswap':(2,keys), 'vswap':(4,vals),
             'early_wrong':(2,keys), 'writer_wrong':(2,keys)}
    if arm in swaps:
        bit,p = swaps[arm]
        payload[:,p] = shown[idx^bit][:,[cols[j] for j in p]]
        assert torch.equal(payload,shown[idx^bit][:,cols])
    x = masked.clone()
    if arm=='exposed':
        x[:,cols[:-1:2]] = payload[:,:-1:2]
        p = vals+[len(cols)-1]
        payload,cols = payload[:,p],[cols[i] for i in p]
    flat = payload.reshape(-1)
    if arm.startswith('writer'):
        raw = emb[flat]
        padded = torch.nn.functional.pad(raw,(0,net.d-raw.shape[-1]))
        patch = net(torch.stack([padded,torch.zeros_like(padded)],dim=1))[:,0,:raw.shape[-1]]
    else:
        assert arm in ('joint','qswap','kswap','vswap','exposed','early','early_wrong')
        tokens = torch.tensor(IDS[0]+IDS[1],device=m.device)
        donor = torch.stack([torch.full_like(tokens,BOS),tokens],dim=1)
        states = read(m,donor,[1],site=site)[:,0]
        matches = (flat[:,None]==tokens[None,:])
        assert (matches.sum(1)==1).all()
        patch = states[matches.long().argmax(1)]
    return forward(m,x,cols,patch.reshape(len(x),len(cols),-1).to(m.dtype),site=site)


def record(m,net,emb,panel,data,first,arm):
    obs, candidates = [], []
    for masked,shown in first:
        logits = answer(m,net,emb,masked,shown,arm)
        obs.extend(observe(logits))
        candidates.extend(logits[:,IDS[1]].tolist())
    return dict(obs=obs,candidates=candidates,stats=score(panel,obs))


def complete(m, net, emb, panel, stages, first, vis):
    arms = {'visible':vis}
    for arm in ARMS[1:]:
        arms[arm] = record(m,net,emb,panel,stages,first,arm)
    return arms,check_arms(panel,arms)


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
    paths = ['overnight/'+s+'.py' for s in ['cube_probe', 'cube', 'probe', 'frozen', 'tables', 'panels', 'grade']]
    paths += ['internals/slot_writer.py', 'internals/__init__.py']
    hashes = {p: sha(ROOT/p) for p in paths}
    tokfile = inputs(args.cpu)
    panels, batches, splits = build(tokfile, exp)
    contract = dict(experiment=exp, revision=REV, sources=hashes, digests=DIGESTS,
                    model_params=N, writer_params=NW, writer_sha=W_HASH, split=splits,
                    site=2, diagnostic_site=0, cache=False, attention='sdpa', forms=list(FORMS))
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
            panel = panels['dev'][:4]
            data = [rows[:32] for rows in batches['dev'][0]]
            first = first_pass(m,data)
            emb = m.get_input_embeddings().weight.float()
            vis = record(m,net,emb,panel,data,first,'visible')
            complete(m,net,emb,panel,data,first,vis)
            assert versions(m,net) == baseline
            save(args.output, dict(device='cpu', contract=contract, env=env, parity=diff,
                                   stub_params=parameters(m), checked_at=now()))
            return
        emb = m.get_input_embeddings().weight.float()
        assert emb.shape == (128000,2048)
        dev = panels['dev']
        first = [first_pass(m,data) for data in batches['dev']]
        screen = [record(m,net,emb,dev,data,z,'visible') for data,z in zip(batches['dev'],first)]
        choice = choose([rec['stats'] for rec in screen])
        ok = eligible(screen[choice]['stats'])
        arms, verdict = complete(m,net,emb,dev,batches['dev'][choice],first[choice],screen[choice])
        lock = dict(choice=choice, dev_arms=arms, dev_screen=screen, verdict=verdict,
                    locked_at=now(), contract_sha=digest(contract))
        save(args.output.with_suffix('.lock.json'), lock)
        print(now(), 'dev locked', choice, verdict, digest(lock), flush=True)
        test, final = {}, 'dev_visible_gate'
        if ok:
            data = batches['test'][choice]
            first = first_pass(m,data)
            vis = record(m,net,emb,panels['test'],data,first,'visible')
            test, final = complete(m,net,emb,panels['test'],data,first,vis)
        assert versions(m,net) == baseline
        save(args.output, dict(cpu=cpu, device=torch.cuda.get_device_name(), env=env,
              parity=diff, panels=panels, lock=lock, lock_sha=digest(lock), test=test,
              verdict=final, immutable=True, peak_vram_bytes=torch.cuda.max_memory_allocated(),
              finished_at=now(), seconds=round(time.monotonic()-t, 3)))
        print(now(), 'FINISHED', final, sha(args.output), flush=True)


if __name__ == '__main__':
    main()
