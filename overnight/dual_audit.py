"""Independent reconstruction: counterfactual grid, competing alternatives and factorial misses."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SYMBOL = dict(zip('GDEFUVW',(417,388,407,410,502,518,422)))


def unfold(panel,n):
    keys = 'HABCXYZ'[:n]
    q, y = [], []
    for entry in panel:
        left,right = entry['maps']
        assert len(left)==len(right)==n
        assert all(a!=b for a,b in zip(left,right))
        assert set(left)==set(right)==set('GDEFUVW'[:n])
        address = entry['queries']
        assert len(address)==len(set(address))==4 and set(address)<=set(keys)
        for i in range(8):
            k = address[(i//4)*2+i%2]
            q.append(k)
            y.append(SYMBOL[(left if i%4<2 else right)[keys.index(k)]])
            if i%4==3:
                assert len(set(y[-4:]))==4
    return q,y


def metrics(y,obs):
    assert len(y)==len(obs) and len(y)%8==0
    pred = [t if a>b else None for t,a,b in obs]
    ok = [a==b for a,b in zip(pred,y)]
    def sets(order):
        return sum([pred[s+i] for i in order]==y[s:s+8] for s in range(0,len(y),8))
    def pairs(pattern):
        return sum(ok[s+a] and ok[s+b] for s in range(0,len(y),4) for a,b in pattern)
    return dict(rows=len(y),sets=len(y)//8,correct=sum(ok),ties=pred.count(None),
                full=sets(range(8)),qboth=pairs([(0,1),(2,3)]),vboth=pairs([(0,2),(1,3)]),
                qreverse=sets([1,0,3,2,5,4,7,6]),vreverse=sets([2,3,0,1,6,7,4,5])),ok


def classify(i,y,obs,valid):
    t,a,b = obs
    if a==b:
        return 'tie'
    return dict(zip([y[i//4*4+j] for j in range(4)],
                    [['hit','query','table','both'],['query','hit','both','table'],
                     ['table','both','hit','query'],['both','table','query','hit']][i%4])).get(
                         t,'elsewhere' if t in valid else 'outside')


def details(panel,n,arms):
    q,y = unfold(panel,n)
    valid = tuple(SYMBOL.values())[:n]
    ok,results = {},{}
    for name,r in arms.items():
        s,ok[name] = metrics(y,r['obs'])
        assert s==r['stats']
        errors = Counter(classify(i,y,o,valid) for i,o in enumerate(r['obs']))
        assert errors['hit']==s['correct'] and errors['tie']==s['ties']
        results[name]=dict(s,outputs=dict(errors),miss_by_key=dict(Counter(k for k,b in zip(q,ok[name]) if not b)))
    for arm,j in [('wrong',1),('other',2),('writer_wrong',1)]:
        main = arms['writer' if arm=='writer_wrong' else 'joint']
        for field in ('obs','candidates'):
            v = main[field]
            assert arms[arm][field]==[v[i//4*4+(i%4+j)%4] if j==2 else v[i//2*2+1-i%2] for i in range(len(y))]
    assert len(set(map(tuple,arms['blank']['obs'])))==1
    order = ['visible','query_only','values_only','joint']
    cases = Counter(''.join(str(int(ok[k][i])) for k in order) for i in range(len(y)))
    return dict(rows=len(q),query_coverage=dict(Counter(q)),answer_coverage=dict(Counter(map(str,y))),
                order=order,cases=dict(cases),arms=results)


def report():
    out,seen = {},set()
    for exp,n in [('five',5),('six',6),('seven',7)]:
        path, = ROOT.glob('*/dual_'+exp+'/result.json')
        d = json.loads(path.read_bytes())
        assert d['cpu']['contract']['experiment']==exp
        p = d['panels']
        for split,count in [('dev',8),('test',32)]:
            assert len(p[split])==count
            for e in p[split]:
                for v in e['maps']:
                    assert v not in seen
                    seen.add(v)
        lock=d['lock']
        _,y = unfold(p['dev'],n)
        ranks=[]
        for i,form in enumerate(lock['dev_screen']):
            s,_=metrics(y,form['obs'])
            ranks.append((s['full'],min(s['qboth'],s['vboth']),s['correct'],-i))
        assert lock['choice']==-max(ranks)[-1]
        dev_pairs = set(zip(*unfold(p['dev'],n)))
        repeated = sum(pair in dev_pairs for pair in zip(*unfold(p['test'],n)))
        out[exp] = dict(test_rows_repeating_dev_pair=repeated,verdict=d['verdict'],choice=lock['choice'],dev=details(p['dev'],n,lock['dev_arms']),
                        test=details(p['test'],n,d['test']) if d['test'] else None)
    assert len(seen)==240
    return out


if __name__ == '__main__':
    data = report()
    if sys.argv[1:] == ['--check']:
        assert data == json.loads(Path(__file__).with_name('cycle13.json').read_text())
    else:
        print(json.dumps(data,indent=2,sort_keys=True))
