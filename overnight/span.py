"""Two keys x two independent maps, scored on free-running continuations."""
import math
from tables import eligible, BLANK, BOS

WIDTHS = {'two': 2, 'three': 3, 'four': 4}
ARMS8 = ('visible','blank','native','short','short_wrong','joint','joint_wrong')


def allocate8(rest, excluded):
    keys = iter(v for v in rest if v not in excluded and v < 20000)
    values = iter(v for v in rest if v not in excluded and 20000 <= v < 60000)
    panels = {}
    for name, w in WIDTHS.items():
        for split, n in [('dev',10),('test',32)]:
            panels[name+'_'+split] = [dict(keys=[next(keys),next(keys)],
                answers=[[next(values) for _ in range(w)] for _ in range(4)]) for _ in range(n)]
    return panels


def validate8(name, panel):
    ids = []
    for r in panel:
        assert len(r['keys']) == 2 and len(r['answers']) == 4
        assert all(0 < v < 20000 for v in r['keys'])
        ids.extend(r['keys'])
        for seq in r['answers']:
            assert len(seq) == WIDTHS[name] and all(20000 <= v < 60000 for v in seq)
            ids.extend(seq)
    assert len(ids) == len(set(ids)) > 0 and {BOS,BLANK}.isdisjoint(ids)
    return ids


def results(panel, obs):
    gold = [seq for r in panel for seq in r['answers']]
    n, w = len(gold), len(gold[0])
    assert n == len(obs) == 4*len(panel) and all(len(row)==w for row in obs)
    assert all(type(t) is int and 0 <= t < 128000 and math.isfinite(a) and math.isfinite(b) and a >= b
               for row in obs for t,a,b in row)
    out = [[t if a>b else None for t,a,b in row] for row in obs]
    ok = [seq == gold[i] for i,seq in enumerate(out)]
    rev = [seq == gold[i^2] for i,seq in enumerate(out)]
    def full(h):
        return sum(all(h[i:i+4]) for i in range(0,n,4))
    return dict(sets=len(panel), full=full(ok), reverse_full=full(rev), rows=n, correct=sum(ok),
                reverse=sum(rev), changed=n//2, changed_both=sum(ok[i] and ok[i+2] for i in range(n) if not i&2),
                ties=sum(v is None for row in out for v in row),
                prefix=[sum(y[:k] == g[:k] for y,g in zip(out,gold)) for k in range(1,w+1)])


def grades(scores):
    assert set(scores) == set(ARMS8)
    assert scores['blank']['changed_both'] == 0
    if not eligible(scores['visible']):
        return ('visible_gate',)*3
    if not eligible(scores['native']):
        return ('native_gate',)*3
    def assess(arm):
        z, swap = scores[arm], scores[arm+'_wrong']
        if 100*z['full'] < 85*z['sets'] or 10*z['changed_both'] < 9*z['changed']:
            return 'span_below_gate'
        if 100*swap['reverse_full'] < 85*z['sets'] or swap['changed_both']:
            return 'reversal_gate'
        return 'pass'
    main = assess('short')
    return main, main, assess('joint')


def route8(trace, n, width):
    def check(v, count, size):
        assert v == dict(count=count, blocks=3, length=size, linf=0., downstream=0,
                         reference_calls=(count+31)//32)
    check(trace['short'], 4*n*width, 2)
    check(trace['joint'], 4*n, width+1)
