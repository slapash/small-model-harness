"""Four hidden lexical values, with independent, replacement and collision maps."""
from lexical import design, regenerate
from prefix import grades as original
from tables import BLANK, BOS

EXPS = {'independent': 8, 'edit': 5, 'collision': 4}


def edited(ids):
    assert len(ids) == len(set(ids)) > 0 and len(ids) % 9 == 0
    assert all(type(v) is int and 0 < v < 128000 and v not in (BLANK, BOS) for v in ids)
    out = []
    for i, start in enumerate(range(0,len(ids),9)):
        keys = ids[start:start+4]
        a = ids[start+4:start+8]
        b = a.copy()
        b[i%4] = ids[start+8]
        out.append(dict(keys=keys, values=[b,a] if (i//4)%2 else [a,b]))
    return out


def validate(name, panel):
    assert name in EXPS
    if name == 'edit':
        ids = []
        for i,row in enumerate(panel):
            a,b = row['values']
            if (i//4)%2:
                a,b = b,a
            ids.extend(row['keys']+a+[b[i%4]])
        assert edited(ids) == panel
    else:
        ids = regenerate(name, panel)
    assert all(len(r['keys']) == 4 and all(len(w) == 4 for w in r['values']) for r in panel)
    assert all(20000 <= v < 60000 for r in panel for w in r['values'] for v in w)
    return ids


def allocate(available, banned):
    assert len(set(available)) == len(available)
    clean = [v for v in available if v not in banned]
    size = 80*sum(EXPS.values())
    payload = [v for v in clean if 20000 <= v < 60000][:size]
    used = set(payload)
    keys = [v for v in clean if v not in used][:960]
    assert len(used) == 1360 and len(keys) == 960, (len(used),len(keys))
    out = {}
    k = v = 0
    for name,m in EXPS.items():
        for split,n in [('dev',16),('test',64)]:
            ids = []
            for _ in range(n):
                ids.extend(keys[k:k+4]+payload[v:v+m])
                k += 4
                v += m
            panel = edited(ids) if name == 'edit' else design(name, ids)
            assert validate(name, panel) == ids
            out[name+'_'+split] = panel
    assert k == len(keys) and v == len(payload)
    return out


def grades(scores):
    verdict,base,donor = original(scores)
    s = scores['short']
    if verdict == 'pass' and 10*s['changed_both'] < 9*s['changed']:
        verdict = 'change_gate'
    return verdict,base,donor
