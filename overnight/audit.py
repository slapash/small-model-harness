"""Cycle 1 independent cross-run recount. No imports from the probe or grader."""
import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = dict(A=334, B=378, X=1549, Y=766)


def recount(rows, obs):
    maps = [row['values'] for row in rows]
    n = len(maps[0][0])
    alphabet = {IDS[c] for pair in maps for vs in pair for c in vs}
    gold = [IDS[c] for pair in maps for vs in pair for c in vs]
    assert len(obs) == len(gold) == len(rows)*2*n
    assert all(0 <= i < 128000 and math.isfinite(a-b) and a >= b for i,a,b in obs)
    pred = [i if a > b else None for i,a,b in obs]
    twin = lambda i: i+n if i//n % 2 == 0 else i-n
    right = [x == y for x,y in zip(pred, gold)]
    rev = [p == gold[twin(i)] for i,p in enumerate(pred)]
    fixed, changed = [], []
    for i in range(len(obs)):
        if twin(i) > i:
            (fixed if gold[i] == gold[twin(i)] else changed).append(i)
    both = lambda arr, ix: sum(arr[i] and arr[i+n] for i in ix)
    entire = lambda arr: sum(all(arr[i:i+2*n]) for i in range(0, len(obs), 2*n))
    return dict(sets=len(rows), full=entire(right), reverse_full=entire(rev),
                correct=sum(right), decisions=len(obs), position=[sum(right[j::n]) for j in range(n)],
                invalid=sum(p not in alphabet for p in pred), ties=sum(a==b for _,a,b in obs),
                changed=len(changed), changed_both=both(right, changed), reversed_both=both(rev, changed),
                unchanged=len(fixed), stable=both(right, fixed))


def inspect_run(exp, d, keys):
    lock = d['lock']
    n = 2 if exp == 'pair' else 4
    for split, count in [('dev', 16), ('test', 64)]:
        rows = d['panels'][split]
        assert len(rows) == count
        for row in rows:
            assert len(set(row['keys'])) == n and keys.isdisjoint(row['keys'])
            keys.update(row['keys'])
            a,b = row['values']
            assert sum(x!=y for x,y in zip(a,b)) == (1 if exp == 'edit' else n)
            if exp != 'edit':
                assert sorted(a) == sorted(b) == sorted('ABXY'[:n])
        if exp == 'edit' and split == 'test':
            cells = {(tuple(a), j) for row in rows for a,b in [row['values']]
                     for j in range(n) if a[j] != b[j]}
            assert cells == set(itertools.product(itertools.product('AB',repeat=4),range(4)))
        if split == 'dev':
            screen = [recount(rows,x['obs']) for x in lock['dev_screen']]
            assert len(screen) == 2
            assert lock['choice'] == max(range(2),key=lambda i:(screen[i]['full'],screen[i]['changed_both']))
            arms = lock['dev_arms']
            assert arms['visible'] == lock['dev_screen'][lock['choice']]
        else:
            arms = d['test']
        assert set(arms) == set('blank native standalone raw writer visible wrong'.split())
        for arm in arms.values():
            assert recount(rows, arm['obs']) == arm['stats']
        writer = arms['writer']['obs']
        blank = arms['blank']['obs']
        wrong = arms['wrong']['obs']
        for j in range(0, len(writer), 2*n):
            assert wrong[j:j+2*n] == writer[j+n:j+2*n] + writer[j:j+n]
            assert blank[j:j+n] == blank[j+n:j+2*n]
    bad = {}
    for arm in ('visible','native','writer','standalone'):
        bad[arm] = [[i//(2*n),i//n%2,i%n,p,a-b] for i,(p,a,b) in enumerate(arms[arm]['obs'])
                    if a == b or p != IDS[rows[i//(2*n)]['values'][i//n%2][i%n]]]
    return dict(errors_set_map_key_token_margin=bad, blank_copied=sum(i==8187 and a>b for i,a,b in blank),
                queries=len(writer), wrong_exact_twin=True, blank_identical=True,
                writer_minus_raw_complete_sets=arms['writer']['stats']['full']-arms['raw']['stats']['full'])


def audit():
    keys, report = set(), {}
    for exp in ('pair','quartet','edit'):
        path = next(ROOT.glob('*/hidden_values_'+exp+'/result.json'))
        report[exp] = inspect_run(exp, json.loads(path.read_text()), keys)
    assert len(keys) == 800
    return dict(distinct_keys=len(keys), runs=report)


if __name__ == '__main__':
    result = audit()
    if '--check' in sys.argv:
        assert result == json.loads(Path(__file__).with_name('cycle1.json').read_text())
    else:
        print(json.dumps(result, sort_keys=True))
