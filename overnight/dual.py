"""Independent query and table counterfactuals on identical masked text."""
import itertools
import math
import random
from grade import digest
from tables import BOS

EXPS = {'five':5, 'six':6, 'seven':7}
LETTERS = ('HABCXYZ','GDEFUVW')
IDS = ([403,334,378,340,1549,766,895],[417,388,407,410,502,518,422])
TOKEN = dict(zip(''.join(LETTERS),IDS[0]+IDS[1]))
ARMS = ('visible','blank','native','joint','wrong','other','query_only','values_only','writer','writer_wrong')


def design():
    bank = {}
    for exp,n in EXPS.items():
        rng = random.Random(130953+n)
        keys,vals = (s[:n] for s in LETTERS)
        pool = list(map(''.join,itertools.permutations(vals)))
        rng.shuffle(pool)
        examples = []
        for _ in range(40):
            a = pool.pop()
            b = next(x for x in pool if all(i!=j for i,j in zip(a,x)))
            pool.remove(b)
            orders = list(itertools.permutations(range(n),4))
            rng.shuffle(orders)
            def valid(i,j):
                return len({a[i],a[j],b[i],b[j]})==4
            order = next(t for t in orders if valid(*t[:2]) and valid(*t[2:]))
            examples.append(dict(maps=[a,b],queries=''.join(keys[i] for i in order)))
        bank[exp] = dict(dev=examples[:8],test=examples[8:])
    return bank


def rows(entry):
    keys = LETTERS[0][:len(entry['maps'][0])]
    qs = entry['queries']
    return [(keys,v,q) for pair in (qs[:2],qs[2:]) for v in entry['maps'] for q in pair]


def validate(bank):
    assert set(bank)==set(EXPS)
    seen = set()
    for exp,n in EXPS.items():
        for split,size in [('dev',8),('test',32)]:
            p = bank[exp][split]
            assert len(p)==size
            for e in p:
                a,b = e['maps']
                assert all(x!=y for x,y in zip(a,b,strict=True))
                assert len(e['queries'])==len(set(e['queries']))==4
                assert set(e['queries']) <= set(LETTERS[0][:n])
                for v in (a,b):
                    assert sorted(v)==sorted(LETTERS[1][:n]) and v not in seen
                    seen.add(v)
                y = gold([e])
                assert len(y)==8 and len(set(y[:4]))==len(set(y[4:]))==4
    assert len(seen)==240
    return dict(bos=BOS, distinct_functions=len(seen), panels=digest(bank))


def gold(panel):
    return [TOKEN[v[k.index(q)]] for entry in panel for k,v,q in rows(entry)]


def decisions(obs):
    for t,a,b in obs:
        assert type(t) is int and 0 <= t < 128000 and math.isfinite(a) and math.isfinite(b) and a>=b
    return [t if a>b else None for t,a,b in obs]


def score(panel,obs):
    y = gold(panel)
    pred = decisions(obs)
    assert len(pred)==len(y)==8*len(panel)>0
    def complete(hits):
        return sum(all(hits[i:i+8]) for i in range(0,len(y),8))
    ok = [a==b for a,b in zip(pred,y)]
    s = dict(sets=len(panel),rows=len(y),full=complete(ok),correct=sum(ok),ties=pred.count(None))
    for label,j in [('q',1),('v',2)]:
        s[label+'both'] = sum(ok[i] and ok[i^j] for i in range(len(y)) if not i&j)
        s[label+'reverse'] = complete([p==y[i^j] for i,p in enumerate(pred)])
    return s


def eligible(s,need=9):
    return (10*s['full']>=need*s['sets'] and
            10*min(s['qboth'],s['vboth'])>=9*4*s['sets'])


def choose(stats):
    def rank(i):
        s = stats[i]
        return s['full'],min(s['qboth'],s['vboth']),s['correct'],-i
    return max(range(len(stats)),key=rank)


def grade(stats):
    assert stats['blank']['qboth']==stats['blank']['vboth']==0
    for arm,need in [('visible',9),('native',9),('joint',8)]:
        if not eligible(stats[arm],need):
            return arm+'_gate'
    for arm,which in [('wrong','q'),('other','v')]:
        s = stats[arm]
        if s[which+'both'] or 10*s[which+'reverse'] < 8*s['sets']:
            return arm+'_gate'
    return 'pass'


def check_arms(panel, arms):
    stats = {k:score(panel,v['obs']) for k,v in arms.items()}
    assert stats == {k:v['stats'] for k,v in arms.items()}
    for r in arms.values():
        for (t,a,b),cand in zip(r['obs'],r['candidates'],strict=True):
            assert len(cand)==len(IDS[1]) and all(math.isfinite(v) for v in cand)
            for token,v in zip(IDS[1],cand):
                assert v==a if token==t else v<=b
    assert set(arms)==set(ARMS)
    for field in ('obs','candidates'):
        assert all(x==arms['blank'][field][0] for x in arms['blank'][field])
        for a,b,j in [('joint','wrong',1),('joint','other',2),('writer','writer_wrong',1)]:
            assert arms[b][field]==[arms[a][field][i^j] for i in range(8*len(panel))]
    return grade(stats)
