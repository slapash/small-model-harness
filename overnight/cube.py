"""Counterfactual cubes: independently switch query, key order and value order."""
import math
import random
from grade import digest
from tables import BOS

EXPS = {'eight':8, 'nine':9, 'ten':10}
LETTERS = ('abcdefghijklmnopqrst','KLMNOPQRSTABCDEFGHIJ')
IDS = ([267,293,280,277,320,291,335,311,723,495,442,308,295,316,286,283,8616,376,274,265],
       [483,402,356,427,480,372,1392,408,325,336,334,378,340,388,407,410,417,403,358,461])
TOKEN = dict(zip(''.join(LETTERS), IDS[0]+IDS[1], strict=True))
ARMS = ('visible','blank','native','joint','qswap','kswap','vswap','exposed',
        'early','native0','early_wrong','writer','writer_wrong')


def rows(entry):
    return [(k,v,q) for v in entry['values'] for k in entry['keys'] for q in entry['queries']]


def sample(rng, ks, vs):
    def shuffle(s):
        return ''.join(rng.sample(s,len(s)))
    q = ''.join(rng.sample(ks,2))
    a,c = shuffle(ks),shuffle(vs)
    for _ in range(10000):
        b = shuffle(ks)
        if all(x!=y for x,y in zip(a,b)) and len({k.index(z) for z in q for k in (a,b)})==4:
            break
    else:
        raise RuntimeError('key rejection limit')
    for _ in range(10000):
        d = shuffle(vs)
        e = dict(keys=[a,b], values=[c,d], queries=q)
        if all(x!=y for x,y in zip(c,d)) and len(set(gold([e])))==8:
            return e
    raise RuntimeError('value rejection limit')


def design():
    bank = {}
    maps = set()
    for name,n in EXPS.items():
        rng = random.Random(140953+n)
        bank[name] = {}
        for split,start,count in [('dev',0,8),('test',10,32)]:
            panel = bank[name][split] = []
            for _ in range(5000):
                e = sample(rng,*(s[start:start+n] for s in LETTERS))
                fs = {tuple(sorted(zip(k,v))) for k,v,q in rows(e)}
                if len(fs)==4 and not maps.intersection(fs):
                    maps.update(fs)
                    panel.append(e)
                if len(panel)==count:
                    break
            assert len(panel)==count
    return bank


def validate(bank):
    maps = set()
    symbols = {'dev':set(), 'test':set()}
    assert len(set(TOKEN.values()))==40 and set(bank)==set(EXPS)
    for name,n in EXPS.items():
        assert set(bank[name])==set(symbols)
        for split,start,count in [('dev',0,8),('test',10,32)]:
            panel = bank[name][split]
            assert len(panel)==count
            for e in panel:
                assert len(set(e['queries']))==len(e['queries'])==2
                for field,alphabet in zip(('keys','values'),LETTERS):
                    a,b = e[field]
                    assert sorted(a)==sorted(b)==sorted(alphabet[start:start+n])
                    assert all(x!=y for x,y in zip(a,b))
                    symbols[split].update(TOKEN[x] for x in a)
                assert set(e['queries'])<=set(e['keys'][0]) and len(set(gold([e])))==8
                for k,v,q in rows(e):
                    maps.add(tuple(sorted(zip(k,v))))
    assert len(maps)==480 and symbols['dev'].isdisjoint(symbols['test'])
    return dict(bos=BOS,distinct_functions=len(maps),panels=digest(bank))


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
    for label,j in [('q',1),('k',2),('v',4)]:
        s[label+'both'] = sum(ok[i] and ok[i^j] for i in range(len(y)) if not i&j)
        s[label+'reverse'] = complete([p==y[i^j] for i,p in enumerate(pred)])
    return s


def eligible(s,need=9):
    return (10*s['full']>=need*s['sets'] and
            10*min(s['qboth'],s['kboth'],s['vboth'])>=9*4*s['sets'])


def choose(stats):
    def rank(i):
        s = stats[i]
        return s['full'],min(s['qboth'],s['kboth'],s['vboth']),s['correct'],-i
    return max(range(len(stats)),key=rank)


def grade(stats):
    assert stats['blank']['qboth']==stats['blank']['vboth']==stats['blank']['kboth']==0
    for arm,need in [('visible',9),('native',9),('joint',8)]:
        if not eligible(stats[arm],need):
            return arm+'_gate'
    for arm,which in [('qswap','q'),('kswap','k'),('vswap','v')]:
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
        for a,b,j in [('joint','qswap',1),('joint','kswap',2),('joint','vswap',4),
                      ('early','early_wrong',2),('writer','writer_wrong',2)]:
            assert arms[b][field]==[arms[a][field][i^j] for i in range(8*len(panel))]
    return grade(stats)
