"""Audit value-only transfers: compare strict sequences and paired losses."""
import sys
import json
from depth_audit import historical as through8
from span_audit import recount, accepted, HERE, digest


def historical():
    old = through8()
    for name in ('two','three','four'):
        path, = HERE.parent.glob('*/depth_'+name+'/result.json')
        d = json.loads(path.read_text())
        for split in ('dev','test'):
            for r in d['panels'][split]:
                old.extend(r['keys'] + sum(r['answers'],[]))
    assert len(old) == 14008
    return old


def compare(a,b):
    def choices(r):
        return [(i,x==y) for i,x,y in r]
    assert len(a) == len(b) and all(len(x) == len(y) for x,y in zip(a,b))
    return dict(rows=len(a), decisions=sum(choices(x)==choices(y) for x,y in zip(a,b)),
                scores=sum(x==y for x,y in zip(a,b)))


def validate_trace(t,n,w):
    pos = t['cols']
    assert t['bos'] == 124894 and t['width'] == w and len(pos) == 2*w
    assert 0 < pos[0] and pos[w-1]+1 < pos[w] and pos[-1] < t['length']
    assert pos == [start+j for start in (pos[0],pos[w]) for j in range(w)]
    assert t['donors'] == n*2 and t['flip'] == [i^1 for i in range(2*n)]


def evaluate(panel,arms):
    scores, detail, flags = {}, {}, {}
    for name,arm in arms.items():
        s, counts, full = recount(panel,arm['obs'])
        assert s == arm['stats']
        scores[name], flags[name] = s, full
        if not name.endswith('_wrong'):
            detail[name] = dict(counts, full=s['full'], prefix=s['prefix'], both=s['changed_both'])
    assert scores['blank']['changed_both'] == 0
    for name in ('native','joint','single','late','blank'):
        reverse = name if name == 'blank' else name+'_wrong'
        rows = arms[name]['obs']
        assert arms[reverse]['obs'] == [rows[i^2] for i in range(len(rows))]
    for key in ('native','joint','single','late'):
        assert scores[key+'_wrong']['reverse_full'] == scores[key]['full']
        detail[key]['vs_text'] = compare(arms[key]['obs'],arms['visible']['obs'])
    for other in ('native','single','late','visible'):
        paired = list(zip(flags['joint'],flags[other]))
        detail['joint_vs_'+other] = dict(won=paired.count((True,False)),lost=paired.count((False,True)),
                                        both=paired.count((True,True)))
    def status(key):
        if not accepted(scores[key],90):
            return 'below_gate'
        return 'reversal_gate' if scores[key+'_wrong']['changed_both'] else 'pass'
    v = 'pass'
    if not accepted(scores['visible'],90):
        v = 'visible_gate'
    elif status('native') != 'pass':
        v = 'native_gate'
    elif any(s['changed_both'] for k,s in scores.items() if k.endswith('_wrong')):
        v = 'reversal_gate'
    elif status('joint') != 'pass':
        v = 'joint_'+status('joint')
    elif detail['joint_vs_native']['lost'] - detail['joint_vs_native']['won'] > 2:
        v = 'native_gap'
    return detail, v, status('joint'), status('single')


def report():
    old, new, contracts, panels, summary = historical(), [], [], {}, {}
    for name,w in [('two',2),('three',3),('four',4)]:
        path, = HERE.parent.glob('*/portable_'+name+'/result.json')
        d = json.loads(path.read_text())
        c = d['cpu']['contract']['split']
        contracts.append(c)
        assert c['bos'] == 124894 and len(c['slots']) == 2*w
        for split,n in [('dev',10),('test',32)]:
            panel = d['panels'][split]
            assert len(panel) == n
            panels[name+'_'+split] = digest(panel)
            for r in panel:
                assert len(r['keys']) == 2 and len(r['answers']) == 4 and all(len(x)==w for x in r['answers'])
                new.extend(r['keys'] + sum(r['answers'],[]))
        lock = d['lock']
        assert digest(lock) == d['lock_sha'] and lock['locked_at'] <= d['finished_at']
        for state in (d,d['cpu']):
            q = state['parity']
            assert q['tap'] == q['identity'] == q['after'] == 0 < q['active'] and q['steps_checked']==w
            assert set(q['checks']) == {'native','joint','single','late'}
            for series in q['checks'].values():
                assert len(series) == w
                for r in series:
                    assert r['tap'] == r['identity'] == r['after'] == 0 < r['active']
        screen = [recount(d['panels']['dev'],r['obs'])[0] for r in lock['dev_screen']]
        best = max(range(2),key=lambda i:(screen[i]['full'],screen[i]['changed_both']))
        assert best == lock['choice'] and lock['dev_arms']['visible'] == lock['dev_screen'][best]
        assert bool(d['test']) == accepted(screen[best],90)
        row = dict(form=best)
        for split,arms,src in [('dev',lock['dev_arms'],lock),('test',d['test'],d)]:
            if not arms:
                assert split == 'test' and d['verdict'] == 'dev_visible_gate'
                continue
            validate_trace(src['route'],len(d['panels'][split]),w)
            counts, v, main, alt = evaluate(d['panels'][split],arms)
            assert src['verdict'] == v and src['base'] == main and src['challenger'] == alt
            row[split] = counts
        summary[name] = row
    assert len(set(old+new)) == len(old+new) == 15772
    for c in contracts:
        assert digest(old) == c['prior_sha'] and digest(new) == c['new_sha'] and panels == c['panels']
    return dict(ids=len(old+new),experiments=summary)


if __name__ == '__main__':
    assert __debug__
    out = report()
    if sys.argv[1:] == ['--check']:
        assert out == json.loads((HERE/'cycle10.json').read_text())
    else:
        print(json.dumps(out, indent=2, sort_keys=True))