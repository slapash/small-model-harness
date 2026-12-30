"""Matched query-write challenges. Score the focal, foil and reversed tables jointly."""
import itertools
import math
import random
from grade import digest
from tables import BOS

EXPS = ('key','position','value')
LETTERS = ('DEFUVWG','ABCXYZH')
IDS = ([388,407,410,502,518,422,417],[334,378,340,1549,766,895,403])
TOKEN = dict(zip(''.join(LETTERS),IDS[0]+IDS[1]))
ARMS = ('visible','blank','native','writer','wrong','short','short_wrong')


def design():
    perms = list(map(''.join,itertools.permutations('BCXZH')))
    random.Random(129017).shuffle(perms)
    return {exp: {split:[dict(kind=exp,fill=p) for p in perms[40*i+a:40*i+b]]
                  for split,a,b in [('dev',0,8),('test',8,40)]} for i,exp in enumerate(EXPS)}


def swap(s,i,j):
    z = list(s)
    z[i], z[j] = z[j], z[i]
    return ''.join(z)


def rows(entry):
    exp, f = entry['kind'], entry['fill']
    keys = LETTERS[0]
    result = []
    for center in ('YA','AY'):
        vals = f[:3]+center+f[3:]
        for twin in (False,True):
            k,v,q = keys,vals,'V'
            if twin:
                if exp in ('key','position'):
                    k = swap(keys,0,4)
                if exp == 'key':
                    q = 'D'
                elif exp == 'position':
                    v = swap(vals,0,4)
                else:
                    assert exp == 'value'
                    v = swap(vals,vals.index('A'),vals.index('B'))
            result.extend([(k,v,q),(k,v,'U')])
    return result


def validate(bank):
    assert set(bank) == set(EXPS)
    tables, funcs = set(), set()
    for exp, panels in bank.items():
        for split,n in [('dev',8),('test',32)]:
            assert len(panels[split]) == n
            for entry in panels[split]:
                assert entry['kind'] == exp and sorted(entry['fill']) == sorted('BCXZH')
                local = set()
                block = rows(entry)
                for i,(k,v,q) in enumerate(block):
                    assert sorted(k) == sorted(LETTERS[0]) and sorted(v) == sorted(LETTERS[1])
                    assert (k,v) == block[i^1][:2] and q != block[i^1][2]
                    assert q == block[i^4][2]
                    if not i%2:
                        assert (k,v) not in tables
                        tables.add((k,v))
                        local.add(tuple(sorted(zip(k,v))))
                assert len(local) == (2 if exp=='position' else 4) and local.isdisjoint(funcs)
                funcs.update(local)
    assert len(tables)==480 and len(funcs)==400
    return dict(panels=digest(bank),tables=len(tables),distinct_functions=len(funcs),bos=BOS)


def gold(panel):
    return [TOKEN[v[k.index(q)]] for entry in panel for k,v,q in rows(entry)]


def decisions(obs):
    for t,a,b in obs:
        assert type(t) is int and 0 <= t < 128000 and math.isfinite(a) and math.isfinite(b) and a>=b
    return [t if a>b else None for t,a,b in obs]


def score(panel,obs):
    g,z = gold(panel),decisions(obs)
    assert len(z)==len(g)==8*len(panel)>0
    ok = [v==g[i] for i,v in enumerate(z)]
    rev = [v==g[i^1] for i,v in enumerate(z)]
    assert all(g[i^4]==g[i^1]!=g[i] for i in range(len(g)))
    def count(bits,n):
        return sum(all(bits[i:i+n]) for i in range(0,len(bits),n))
    return dict(sets=len(panel),rows=len(g),correct=sum(ok),ties=z.count(None),
                full=count(ok,8),both=count(ok,2),slots=[sum(ok[i::8]) for i in range(8)],
                changed_both=sum(ok[i] and ok[i^4] for i in range(len(g)) if not i&4),
                reverse_full=count(rev,8),reverse_both=count(rev,2),reverse_correct=sum(rev))


def diagnose(panel,arms):
    g = gold(panel)
    z = {k:decisions(r['obs']) for k,r in arms.items()}
    w = z['writer']
    fixed = broken = slips = usable = 0
    for i in range(0,len(g),8):
        if not all(z[k][j]==g[j] for k in ('visible','native') for j in range(i,i+4)):
            continue
        if w[i+1]!=g[i+1] or w[i+3]!=g[i+3]:
            continue
        usable += 1
        slips += w[i]==TOKEN['Y']
        fixed += w[i]!=g[i] and w[i+2]==g[i+2]
        broken += w[i]==g[i] and w[i+2]!=g[i+2]
    n = fixed+broken
    p = sum(math.comb(n,k) for k in range(fixed,n+1))/2**n
    return dict(usable=usable,slips=slips,fixed=fixed,broken=broken,p=p,replicated=slips>=8,
                rescue=slips>=8 and fixed-broken>=6 and p<=0.05/3)


def eligible(s, need=9):
    return 10*s['full'] >= need*s['sets'] and 10*s['both'] >= 36*s['sets']


def choose(stats):
    return max(range(len(stats)), key=lambda i:(stats[i]['full'],stats[i]['both'],stats[i]['correct']))


def grade(stats):
    assert set(stats) == set(ARMS) and stats['blank']['both'] == 0
    for arm in ('visible','native','writer'):
        if not eligible(stats[arm], 8 if arm == 'writer' else 9):
            return arm+'_gate'
    w = stats['wrong']
    if w['both'] or 10*w['reverse_full'] < 8*w['sets'] or 10*w['reverse_both'] < 36*w['sets']:
        return 'reversal_gate'
    return 'pass'


def check_arms(panel, arms):
    stats = {k:score(panel,v['obs']) for k,v in arms.items()}
    assert stats == {k:v['stats'] for k,v in arms.items()}
    for r in arms.values():
        for (t,a,b),cand in zip(r['obs'],r['candidates'],strict=True):
            assert len(cand)==len(IDS[1]) and all(math.isfinite(v) for v in cand)
            for token,v in zip(IDS[1],cand):
                assert v==a if token==t else v<=b
    for i in range(len(panel)*8):
        for a,b in [('blank','blank'),('writer','wrong'),('short','short_wrong')]:
            assert arms[a]['candidates'][i] == arms[b]['candidates'][i^1]
            assert arms[a]['obs'][i] == arms[b]['obs'][i^1], (i,a,b)
    return grade(stats)
