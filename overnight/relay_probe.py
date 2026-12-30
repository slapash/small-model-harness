"""Frozen lookup-to-lookup relay. The model always sees the next full table."""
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
from relay import (HOPS, LETTERS, IDS, ARMS, design, validate, gold, score,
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
        stages = [[] for _ in range(HOPS[exp])]
        for entry in panel:
            a,b,*tail = entry['maps']
            for start in entry['starts']:
                for first in (a,b):
                    for j,f in enumerate([first]+tail):
                        left, right = LETTERS[j%2], LETTERS[1-j%2]
                        lines = ['- '+k+': '+right[v] for k,v in zip(left,f)]
                        text = PRE+form+'\n'.join(lines)+POST+'- '
                        query = left[start] if not j else 'item'
                        ids = enc(text+query+':')
                        assert ids.count(BOS) == 1 and ids[0] == BOS
                        assert ids[-2] == (BLANK if j else IDS[0][start])
                        if j:
                            for k,v in zip(left,IDS[j%2]):
                                assert enc(text+k+':') == ids[:-2]+[v,ids[-1]]
                        stages[j].append(ids)
        for j,rows in enumerate(stages):
            assert len({len(r) for r in rows}) == 1
            if j:
                assert all(r == rows[i-i%6] for i,r in enumerate(rows))
        return stages
    panels = bank[exp]
    batches = {k:[render(p,f) for f in FORMS] for k,p in panels.items()}
    return panels, batches, dict(validate(bank), rendered=digest(batches))


def preflight(m, batches):
    checks = []
    for stages in batches['dev']:
        for rows in stages[1:]:
            ids = torch.tensor(rows[:6], device=m.device)
            checks.append(parity(m, ids, [ids.shape[1]-2]))
    return dict(checks[0], checks=checks)


def bridge(net, logits, emb, hard):
    # No task-specific mask, alphabet shortlist, table lookup, target or gold ID.
    raw = emb[logits.argmax(-1)] if hard else logits.softmax(-1) @ emb
    padded = torch.nn.functional.pad(raw, (0,net.d-raw.shape[-1]))
    return net(torch.stack([padded,torch.zeros_like(padded)],dim=1))[:, :1, :raw.shape[-1]]


def advance(m, net, emb, z, ids, arm, j, oracle=None):
    cols = [ids.shape[1]-2]
    assert (ids[:,cols] == BLANK).all()
    if arm == 'visible':
        ids[:,cols] = z.argmax(-1,keepdim=True)
        return forward(m,ids)
    if arm == 'blank':
        return forward(m,ids)
    if arm == 'native':
        donor = ids.clone()
        donor[:,cols] = oracle
        patch = read(m,donor,cols)
    else:
        assert arm in ('soft','wrong','hard') and oracle is None
        if arm == 'wrong' and j == 1:
            z = z[torch.arange(z.shape[0],device=z.device)^1]
        patch = bridge(net,z,emb,arm == 'hard').to(m.dtype)
    return forward(m,ids,cols,patch)


def observe(z):
    assert torch.isfinite(z).all()
    ab = z.topk(2).values.tolist()
    return [[idx,a,b] for idx,(a,b) in zip(z.argmax(-1).tolist(),ab)]


def pad32(rows):
    # Avoid a partial CPU matmul tile. Keep the extra pair out of the score.
    assert len(rows) == 30
    return rows + rows[-2:]


def first_pass(m, data):
    return [forward(m,torch.tensor(pad32(data[0][i:i+30]),device=m.device))
            for i in range(0,len(data[0]),30)]


def record(m, net, emb, panel, data, first, arm):
    rows = []
    for batch,z in enumerate(first):
        i = batch*30
        steps = [observe(z)]
        for j,stage in enumerate(data[1:],1):
            ids = torch.tensor(pad32(stage[i:i+30]),device=m.device)
            oracle = None
            if arm == 'native':
                oracle = torch.tensor(pad32(gold(panel)[i:i+30]),device=m.device)[:,j-1:j]
            z = advance(m,net,emb,z,ids,arm,j,oracle)
            steps.append(observe(z))
        rows.extend(list(map(list,zip(*steps,strict=True)))[:30])
    return dict(obs=rows,stats=score(panel,rows))


def complete(m, net, emb, panel, stages, first, vis):
    arms = {'visible':vis}
    for arm in ARMS[1:]:
        arms[arm] = record(m,net,emb,panel,stages,first,arm)
    return arms,check_arms(panel,arms)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('experiment', choices=HOPS)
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
    paths = ['overnight/'+s+'.py' for s in ['relay_probe', 'relay', 'probe', 'frozen', 'tables', 'panels', 'grade']]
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
        diff = preflight(m, batches)
        print(now(), 'parity', diff, flush=True)
        if args.cpu:
            panel = panels['dev'][:5]
            data = [rows[:30] for rows in batches['dev'][0]]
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
