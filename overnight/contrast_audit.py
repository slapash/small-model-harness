"""Independent target/foil accounting; do not select cases by foil success here."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from contrast import diagnose, rows

ROOT = Path(__file__).resolve().parents[1]
IDS = [334,378,340,1549,766,895,403]


def answers(kind):
    x = 378 if kind == 'value' else 334
    return [334,766,x,766,766,334,766,x]


def classify(obs,candidates,gold,foil):
    pred,top,runner = obs
    scores = dict(zip(IDS,candidates,strict=True))
    assert top >= runner and top >= max(scores.values())
    if pred in scores:
        assert scores[pred] == top
    assert all(v <= runner for k,v in scores.items() if k != pred)
    kind = ('tie' if top == runner else 'hit' if pred == gold else
            'foil' if pred == foil else 'other' if pred in scores else 'outside')
    return kind,scores[gold]-scores[foil]


def summarize(kind,a,n):
    g = answers(kind)*n
    vals = [classify(o,c,g[i],g[i^1]) for i,(o,c) in
            enumerate(zip(a['obs'],a['candidates'],strict=True))]
    assert len(vals) == 8*n
    counts = [dict(Counter(k for k,_ in vals[j::8])) for j in range(8)]
    gaps = [median(m for _,m in vals[j::8]) for j in range(8)]
    passed = [k=='hit' for k,_ in vals]
    st = a['stats']
    assert st['full'] == sum(all(passed[i:i+8]) for i in range(0,len(g),8))
    assert st['slots'] == [c.get('hit',0) for c in counts]
    assert st['both'] == sum(x and y for x,y in zip(passed[::2],passed[1::2]))
    assert st['reverse_correct'] == sum(c.get('foil',0) for c in counts)
    return dict(outcomes=counts,median_gold_minus_foil=gaps,
                total=dict(Counter(k for k,_ in vals)),complete=st['full'])


def report():
    tables,fn,results = set(),{},{}
    for exp in ('key','position','value'):
        d = json.loads((ROOT/'fails'/('contrast_'+exp)/'result.json').read_text())
        assert d['verdict'] == 'writer_gate' and d['lock']['locked_at'] < d['finished_at']
        results[exp] = {}
        for split,aa in [('dev',d['lock']['dev_arms']),('test',d['test'])]:
            panel = d['panels'][split]
            for j,e in enumerate(panel):
                seq = rows(e)
                assert [IDS['ABCXYZH'.index(v[k.index(q)])] for k,v,q in seq] == answers(exp)
                for k,v,q in seq[::2]:
                    assert (k,v) not in tables
                    tables.add((k,v))
                    pair = tuple(sorted(zip(k,v)))
                    assert fn.setdefault(pair,(exp,split,j)) == (exp,split,j)
            arms = {k:summarize(exp,a,len(panel)) for k,a in aa.items()}
            for a,b in [('writer','wrong'),('short','short_wrong'),('blank','blank')]:
                assert aa[a]['stats']['both'] == aa[b]['stats']['reverse_both']
                for field in ['obs','candidates']:
                    assert all(z == aa[b][field][i^1] for i,z in enumerate(aa[a][field]))
            results[exp][split] = dict(arms=arms,conditional=diagnose(panel,aa))
    assert len(tables) == 480 and len(fn) == 400
    return dict(tables=len(tables),functions=len(fn),experiments=results)


if __name__ == '__main__':
    data = report()
    if sys.argv[1:] == ['--check']:
        assert data == json.loads(Path(__file__).with_name('cycle12.json').read_text())
    else:
        print(json.dumps(data,indent=2,sort_keys=True))
