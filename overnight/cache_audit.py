"""Independent consistency tests on the retained top-two scores and logit bounds."""
import json
import math
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def audit_pair(x, y, d):
    assert all(map(math.isfinite, [*x, *y, d])) and d >= 0
    assert x[1] >= x[2] and y[1] >= y[2]
    assert max(abs(x[j]-y[j]) for j in (1,2)) <= d
    if x[0] != y[0]:
        assert max(x[1]-y[2], y[1]-x[2]) <= d
    return (x[0] if x[1]>x[2] else None) != (y[0] if y[1]>y[2] else None)


def check_twins(v, swap):
    assert v and len(v) % 8 == 0 and swap == [v[i ^ 4] for i in range(len(v))]


def split_audit(arms, panel):
    codes = dict(zip('ABXY', (334,378,1549,766)))
    gold = [codes[c] for row in panel for s in row['values'] for c in s]
    summary = {}
    for key, arm in arms.items():
        x, y, d = arm['fresh']['obs'], arm['cached']['obs'], arm['diffs']
        assert len(x) == len(y) == len(d) == len(gold)
        flips = [i for i in range(len(x)) if audit_pair(x[i], y[i], d[i])]
        assert len(x)-len(flips) == arm['agreement']['same']
        summary[key] = dict(max_abs=max(d), median_abs_max=median(d),
                            numerical_differences=sum(v > 0 for v in d),
                            stable_by_margin=sum(a-b>2*z for (_,a,b),z in zip(x,d)),
                            flips=[[i,x[i],y[i],d[i]] for i in flips])
    for mode in ('fresh','cached'):
        def obs(key):
            return arms[key][mode]['obs']
        check_twins(obs('writer'), obs('wrong'))
        check_twins(obs('blank'), obs('blank'))
        wrong = {}
        for k in arms:
            v = obs(k)
            misses = [i for i,(tok,a,b) in enumerate(v) if a==b or tok!=gold[i]]
            wrong[k] = set(misses)
            stats = arms[k][mode]['stats']
            assert stats['correct'] == len(gold) - len(misses)
            assert stats['full'] == len(panel) - len({i//8 for i in misses})
            summary[k][mode+'_ties'] = sum(a==b for _,a,b in v)
        summary['writer'][mode+'_misses'] = [dict(row=i, key=panel[i//8]['keys'][i%4],
            gold=gold[i], response=obs('writer')[i], visible_miss=i in wrong['visible'],
            native_miss=i in wrong['native']) for i in sorted(wrong['writer'])]
    return summary


def report():
    keys, results = [], {}
    paths = sorted(ROOT.glob('*/cache_branch_*/result.json'))
    for path in paths + sorted(ROOT.glob('working/hidden_values_*/result.json')):
        d = json.loads(path.read_bytes())
        for split in ('dev','test'):
            keys.extend(k for row in d['panels'][split] for k in row['keys'])
        if path in paths:
            name = path.parent.name.removeprefix('cache_branch_')
            assert name not in results
            results[name] = {s: split_audit(arms,d['panels'][s])
                for s,arms in [('dev',d['lock']['dev_arms']),('test',d['test'])]}
    assert set(results) == {'fork','chunk','replay'}
    assert len(keys) == len(set(keys)) == 1760
    return dict(unique_keys=len(keys), experiments=results)


if __name__ == '__main__':
    result = report()
    if sys.argv[1:] == ['--check']:
        assert result == json.loads(Path(__file__).with_name('cycle2.json').read_bytes())
        print('Cycle 2: swaps, score bounds and cross-cycle keys OK')
    else:
        print(json.dumps(result, sort_keys=True, indent=2))
