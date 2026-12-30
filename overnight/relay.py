"""Disjoint permutation tasks and strict, path-level counterfactual scoring."""
import itertools
import math
import random
from grade import digest

HOPS = {'two': 2, 'three': 3, 'four': 4}
LETTERS = ['ABCXYZ', 'DEFUVW']
IDS = [[334,378,340,1549,766,895], [388,407,410,502,518,422]]
ARMS = ('visible', 'blank', 'native', 'hard', 'soft', 'wrong')


def design():
    pool = list(itertools.permutations(range(6)))
    rng = random.Random(114792)
    rng.shuffle(pool)
    bank = {}
    for name, h in HOPS.items():
        bank[name] = {}
        for split,n in [('dev',10),('test',30)]:
            panel = []
            for i in range(n):
                a = pool.pop()
                b = next(x for x in pool if all(l != r for l,r in zip(a,x)))
                pool.remove(b)
                maps = [list(x) for x in [a,b]+[pool.pop() for _ in range(h-1)]]
                starts = [(3*i+j)%6 for j in range(3)]
                rng.shuffle(starts)
                panel.append(dict(maps=maps, starts=starts))
            bank[name][split] = panel
    validate(bank)
    return bank


def validate(bank):
    seen = set()
    for name,h in HOPS.items():
        for split,n in [('dev',10),('test',30)]:
            panel = bank[name][split]
            assert len(panel) == n
            starts = []
            for e in panel:
                starts.extend(e['starts'])
                fs = e['maps']
                assert len(fs) == h+1 and len(set(e['starts'])) == len(e['starts']) == 3
                assert all(a != b for a,b in zip(*fs[:2]))
                for f in fs:
                    assert sorted(f) == list(range(6)) and tuple(f) not in seen
                    seen.add(tuple(f))
            assert all(starts.count(q) == n//2 for q in range(6))
    assert len(seen) == 480
    return dict(bos=124894, distinct_functions=len(seen), alphabet=IDS,
                panels={k+'_'+s:digest(v) for k,d in bank.items() for s,v in d.items()})


def gold(panel):
    ys = []
    for entry in panel:
        a,b,*tail = entry['maps']
        for start in entry['starts']:
            for f in (a,b):
                row, q = [], start
                for j,fn in enumerate([f]+tail):
                    q = fn[q]
                    row.append(IDS[(j+1)%2][q])
                ys.append(row)
    return ys


def score(panel, obs):
    ys = gold(panel)
    h = len(ys[0])
    assert len(obs) == len(ys) and h >= 2
    paths, ties = [], [0]*h
    for row in obs:
        assert len(row) == h
        path = []
        for j,(v,a,b) in enumerate(row):
            assert type(v) is int and 0 <= v < 128000 and math.isfinite(a) and math.isfinite(b) and a >= b
            path.append(v if a > b else None)
            ties[j] += int(a == b)
        paths.append(path)
    ok = [x == y for x,y in zip(paths,ys)]
    rev = [x == y[:1]+ys[i^1][1:] for i,(x,y) in enumerate(zip(paths,ys))]
    prefix = [sum(x[:j+1] == y[:j+1] for x,y in zip(paths,ys)) for j in range(h)]
    hits = [sum(x[j] == y[j] for x,y in zip(paths,ys)) for j in range(h)]
    def full(v):
        return sum(all(v[i:i+6]) for i in range(0,len(v),6))
    def pairs(v):
        return sum(a and b for a,b in zip(v[::2],v[1::2]))
    return dict(sets=len(panel), rows=len(paths), full=full(ok), correct=sum(ok), both=pairs(ok),
                final=hits[-1], prefix=prefix, hits=hits, ties=ties,
                reverse_full=full(rev), reverse_correct=sum(rev), reverse_both=pairs(rev))


def eligible(s, need=9):
    return 10*s['full'] >= need*s['sets'] and 10*s['both'] >= 27*s['sets']


def choose(stats):
    return max(range(len(stats)), key=lambda i:(stats[i]['full'],stats[i]['both'],stats[i]['correct']))


def grade(stats):
    assert set(stats) == set(ARMS) and stats['blank']['both'] == 0
    for arm in ('visible','native','soft'):
        if not eligible(stats[arm], 8 if arm == 'soft' else 9):
            return arm+'_gate'
    w = stats['wrong']
    if w['both'] or 10*w['reverse_full'] < 8*w['sets'] or 10*w['reverse_both'] < 27*w['sets']:
        return 'reversal_gate'
    return 'pass'


def check_arms(panel, arms):
    stats = {k:score(panel,v['obs']) for k,v in arms.items()}
    assert stats == {k:v['stats'] for k,v in arms.items()}
    for i in range(len(panel)*6):
        assert all(rec['obs'][i][0] == arms['visible']['obs'][i][0] for rec in arms.values())
        assert arms['wrong']['obs'][i][1:] == arms['soft']['obs'][i^1][1:]
        assert arms['blank']['obs'][i][1:] == arms['blank']['obs'][i-i%6][1:], (i,arms['blank']['obs'][i][1:],arms['blank']['obs'][i-i%6][1:])
    return grade(stats)
