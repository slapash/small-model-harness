"""Audit without calling the experimental scorer or using the model."""
from pathlib import Path
import hashlib
import json
import math
import sys

HERE = Path(__file__).resolve().parent


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inventory(panel, collision=False):
    ids, edits, copied = [], [], []
    for row in panel:
        keys = row['keys']
        a, b = row['values']
        assert len(keys) == len(a) == len(b)
        ids.extend(keys)
        if collision:
            assert len(keys) == 4
            if len(set(b)) == 4:
                a, b = b, a
            assert len(set(a)) == 4 and len(set(b)) == 3 and set(b) < set(a)
            diff = [j for j in range(4) if a[j] != b[j]]
            assert len(diff) == 1
            edits.append(diff[0])
            copied.append(a.index(b[diff[0]]))
            ids.extend(a)
        else:
            ids.extend(a + b)
    for positions in (edits, copied):
        if collision:
            assert all(positions.count(i)*4 == len(panel) for i in range(4))
    assert len(ids) == len(set(ids))
    return ids


def twins(x, y, k):
    assert len(x) == len(y) and len(x) % (2*k) == 0
    for j in range(0, len(x), 2*k):
        assert x[j:j+2*k] == y[j+k:j+2*k] + y[j:j+k]


def recount(panel, obs):
    k = len(panel[0]['keys'])
    assert len(obs) == len(panel)*k*2
    gold = [t for r in panel for m in r['values'] for t in m]
    pred = []
    for t, hi, lo in obs:
        assert 0 <= t < 128000 and math.isfinite(hi) and math.isfinite(lo) and hi >= lo
        pred.append(t if hi > lo else None)
    hit = [t == u for t, u in zip(pred, gold, strict=True)]
    alt = [t == gold[i ^ k] for i, t in enumerate(pred)]
    def sets(bits):
        return [all(bits[i:i+2*k]) for i in range(0, len(bits), 2*k)]
    pairs = [i for i in range(len(hit)) if (i//k)%2 == 0]
    changed = [i for i in pairs if gold[i] != gold[i+k]]
    same = set(pairs)-set(changed)
    def both(bits, indexes):
        return sum(bits[i] and bits[i+k] for i in indexes)
    elsewhere = sum(not hit[i] and t in gold[i//k*k:i//k*k+k] for i, t in enumerate(pred))
    stats = dict(sets=len(panel), full=sum(sets(hit)), reverse_full=sum(sets(alt)),
                 correct=sum(hit), decisions=len(hit), position=[sum(hit[j::k]) for j in range(k)],
                 changed=len(changed), unchanged=len(same), changed_both=both(hit, changed),
                 reversed_both=both(alt, changed), stable=both(hit, same), ties=pred.count(None),
                 other_slot=elsewhere, outside=hit.count(False)-elsewhere-pred.count(None))
    return stats, hit, sets(hit)


def compare(x, y):
    return dict(writer_only=sum(a and not b for a, b in zip(x, y, strict=True)),
                comparator_only=sum(b and not a for a, b in zip(x, y, strict=True)),
                both_wrong=sum(not (a or b) for a, b in zip(x, y, strict=True)))


def audit(panel, arms):
    k = len(panel[0]['keys'])
    twins(arms['writer']['obs'], arms['wrong']['obs'], k)
    twins(arms['blank']['obs'], arms['blank']['obs'], k)
    hits, sets, pairs = {}, {}, {}
    for a, rec in arms.items():
        s, hits[a], sets[a] = recount(panel, rec['obs'])
        assert s == rec['stats'], (a, s, rec['stats'])
    for a in ('visible', 'native', 'standalone', 'raw'):
        pairs[a] = dict(rows=compare(hits['writer'], hits[a]), sets=compare(sets['writer'], sets[a]))
    gold = [v for r in panel for m in r['values'] for v in m]
    bands = {}
    for low, high in [(0, 20000), (20000, 60000), (60000, 128000)]:
        sub = [i for i, t in enumerate(gold) if low <= t < high]
        bands[str(low)] = dict(rows=len(sub), **{a:sum(w[i] for i in sub) for a, w in hits.items()})
    failed = [i for i, h in enumerate(hits['writer']) if not h]
    return dict(pairs=pairs, bands_by_lower_bound=bands, misses=len(failed),
                misses_despite_both=sum(hits['visible'][i] and hits['native'][i] for i in failed),
                distinct_payloads=len(set(gold)), rows=len(gold))


def report():
    old = json.loads((HERE/'prior_ids.json').read_text())
    assert len(set(old)) == len(old) == 1760
    new, panels, records, contracts = [], {}, {}, []
    for name in ('duo', 'independent', 'collision'):
        path, = HERE.parent.glob('*/lexical_'+name+'/result.json')
        d = json.loads(path.read_text())
        contracts.append(d['cpu']['contract']['split'])
        assert d['verdict'] == 'dev_visible_gate' and not d['test']
        for split in ('dev', 'test'):
            panel = d['panels'][split]
            panels[name+'_'+split] = digest(panel)
            new.extend(inventory(panel, name == 'collision'))
        dev = d['panels']['dev']
        for rec in d['lock']['dev_screen']:
            stats, _, _ = recount(dev, rec['obs'])
            assert stats == rec['stats'] and stats['full']*10 < 9*len(dev)
        records[name] = audit(dev, d['lock']['dev_arms'])
    assert len(set(old+new)) == len(old+new) == 3840
    for c in contracts:
        assert panels == c['panels'] and digest(old) == c['prior_sha'] and digest(new) == c['new_sha']
    return dict(dev=records, prior=len(old), fresh=len(new), test_inferences=0)


if __name__ == '__main__':
    assert __debug__
    out = report()
    if sys.argv[1:] == ['--check']:
        assert out == json.loads((HERE/'cycle3.json').read_text())
    else:
        print(json.dumps(out, indent=2, sort_keys=True))
