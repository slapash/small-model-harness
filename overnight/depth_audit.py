"""Audit site contrasts, including paired losses, greedy ties and restoration extent."""
import sys
import json
from span_audit import historical as through7, recount, accepted, HERE, digest


def historical():
    old = through7()
    for name in ('two','three','four'):
        path, = HERE.parent.glob('*/span_'+name+'/result.json')
        d = json.loads(path.read_text())
        for split in ('dev','test'):
            for r in d['panels'][split]:
                old.extend(r['keys'] + sum(r['answers'],[]))
    assert len(old) == 12244
    return old


def compare(a,b):
    def choices(r):
        return [(i,x==y) for i,x,y in r]
    assert len(a) == len(b) and all(len(x) == len(y) for x,y in zip(a,b))
    return dict(rows=len(a), decisions=sum(choices(x)==choices(y) for x,y in zip(a,b)),
                scores=sum(x==y for x,y in zip(a,b)))


def validate_trace(t,n,w):
    assert t['kernel'] == 7 and len(t['cols']) == 2*w
    assert t['donors'] == 2*n and t['flip'] == [j for i in range(n) for j in (2*i+1,2*i)]
    assert t['expanded'] == [i for i in range(t['length']) if any(0<=i-j<=6 for j in t['cols'])]
    assert max(t['cols'])+6 < t['length']


def evaluate(panel,arms):
    scores, detail, flags = {}, {}, {}
    for name,arm in arms.items():
        s, counts, full = recount(panel,arm['obs'])
        assert s == arm['stats']
        scores[name], flags[name] = s, full
        if not name.endswith('_wrong'):
            detail[name] = dict(counts, full=s['full'], prefix=s['prefix'], both=s['changed_both'])
    assert scores['blank']['changed_both'] == 0
    for name in ('b0','b1','b2','halo','blank'):
        reverse = name if name == 'blank' else name+'_wrong'
        rows = arms[name]['obs']
        assert arms[reverse]['obs'] == [rows[i^2] for i in range(len(rows))]
    for key in ('b0','b1','b2','halo'):
        assert scores[key+'_wrong']['reverse_full'] == scores[key]['full']
        detail[key]['vs_text'] = compare(arms[key]['obs'],arms['visible']['obs'])
    for x,y in [('b0','b2'),('b1','b2'),('b0','b1'),('halo','b0')]:
        both = sum(a and b for a,b in zip(flags[x], flags[y]))
        detail[x+'_vs_'+y] = dict(won=sum(flags[x])-both, lost=sum(flags[y])-both, both=both)
    def status(key):
        if not accepted(scores[key],90):
            return 'below_gate'
        return 'reversal_gate' if scores[key+'_wrong']['changed_both'] else 'pass'
    b0, b1 = status('b0'), status('b1')
    if not accepted(scores['visible'],90):
        v = 'visible_gate'
    elif detail['halo']['vs_text']['decisions'] != len(panel)*4:
        v = 'halo_mismatch'
    elif status('halo') != 'pass':
        v = 'halo_gate'
    elif any(s['changed_both'] for k,s in scores.items() if k.endswith('_wrong')):
        v = 'reversal_gate'
    elif b0 != 'pass':
        v = 'b0_'+b0
    else:
        v = 'pass' if detail['b0_vs_b2']['won'] - detail['b0_vs_b2']['lost'] >= 4 else 'small_gain'
    return detail, v, b0, b1


def report():
    old, new, contracts, panels, summary = historical(), [], [], {}, {}
    for name,w in [('two',2),('three',3),('four',4)]:
        path, = HERE.parent.glob('*/depth_'+name+'/result.json')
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
            assert set(q['checks']) == {'b0','b1','b2','halo'}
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
    assert len(set(old+new)) == len(old+new) == 14008
    for c in contracts:
        assert digest(old) == c['prior_sha'] and digest(new) == c['new_sha'] and panels == c['panels']
    return dict(ids=len(old+new),experiments=summary)


if __name__ == '__main__':
    assert __debug__
    out = report()
    if sys.argv[1:] == ['--check']:
        assert out == json.loads((HERE/'cycle9.json').read_text())
    else:
        print(json.dumps(out, indent=2, sort_keys=True))