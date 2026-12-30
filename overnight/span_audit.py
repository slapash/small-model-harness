"""Rebuild complete sets from raw greedy trajectories and localize first divergence."""
from collections import Counter
import json
import math
import sys
from quad_audit import historical as through6, stock, HERE, digest


def historical():
    old = through6()
    for name in ('independent','edit','collision'):
        path, = HERE.parent.glob('*/quad_'+name+'/result.json')
        d = json.loads(path.read_text())
        for split in ('dev','test'):
            old.extend(stock(name,d['panels'][split]))
    assert len(set(old)) == len(old) == 10480
    return old


def accepted(s, pct):
    return s['full']*100 >= s['sets']*pct and s['changed_both']*100 >= s['changed']*90


def recount(panel, obs):
    n, w = len(panel), len(panel[0]['answers'][0])
    assert len(obs) == n*4
    full, swapped, first, where, prefix = [], [], Counter(), Counter(), [0]*w
    correct = reverse = pairs = ties = 0
    for i, rec in enumerate(panel):
        answers = rec['answers']
        hits, flipped = [], []
        for key in range(2):
            both = True
            for world in range(2):
                index = 2*world+key
                row = obs[4*i+index]
                y = answers[index]
                assert len(y) == len(row) == w
                exact = rev = True
                for j,(v,a,b) in enumerate(row):
                    assert type(v) is int and 0 <= v < 128000 and math.isfinite(a) and math.isfinite(b) and a >= b
                    ties += a == b
                    rev &= a>b and v == answers[2*(1-world)+key][j]
                    if exact and (a==b or v!=y[j]):
                        exact = False
                        where[key] += 1
                        kind = ('tie' if a==b else 'same_span' if v in y else
                                'other_key' if v in answers[2*world+1-key] else
                                'blank' if v == 8187 else 'outside')
                        first[kind] += 1
                    prefix[j] += exact
                hits.append(exact)
                flipped.append(rev)
                both &= exact
            pairs += both
        full.append(all(hits))
        swapped.append(all(flipped))
        correct += sum(hits)
        reverse += sum(flipped)
    assert sum(first.values()) == n*4-correct
    return (dict(sets=n, full=sum(full), reverse_full=sum(swapped), rows=n*4, correct=correct,
                 reverse=reverse, changed=n*2, changed_both=pairs, ties=ties, prefix=prefix),
            dict(first_error=dict(first), errors_by_key=[where[0],where[1]],
                 losses=[u-v for u,v in zip([4*n]+prefix,prefix)]), full)


def evaluate(panel,arms):
    scores, detail, flags = {}, {}, {}
    for name,arm in arms.items():
        s, counts, full = recount(panel,arm['obs'])
        assert s == arm['stats']
        scores[name], flags[name] = s, full
        if not name.endswith('_wrong'):
            detail[name] = dict(counts, full=s['full'], prefix=s['prefix'], both=s['changed_both'])
    assert scores['blank']['changed_both'] == 0
    for name in ('short','joint','blank'):
        reverse = name if name == 'blank' else name+'_wrong'
        rows = arms[name]['obs']
        assert arms[reverse]['obs'] == [rows[i^2] for i in range(len(rows))]
    def branch(name):
        for ctl in ('visible','native'):
            if not accepted(scores[ctl],90):
                return ctl+'_gate'
        if not accepted(scores[name],85):
            return 'span_below_gate'
        wrong = scores[name+'_wrong']
        if wrong['reverse_full']*100 < 85*len(panel) or wrong['changed_both']:
            return 'reversal_gate'
        return 'pass'
    for a,b in [('short','joint'),('native','visible')]:
        detail[a+'_vs_'+b] = dict(only_a=sum(x and not y for x,y in zip(flags[a],flags[b])),
                                   only_b=sum(y and not x for x,y in zip(flags[a],flags[b])))
    return detail, branch('short'), branch('joint')


def report():
    old, new, contracts, panels, summary = historical(), [], [], {}, {}
    for name,w in [('two',2),('three',3),('four',4)]:
        path, = HERE.parent.glob('*/span_'+name+'/result.json')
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
        screen = [recount(d['panels']['dev'],r['obs'])[0] for r in lock['dev_screen']]
        best = max(range(2),key=lambda i:(screen[i]['full'],screen[i]['changed_both']))
        assert best == lock['choice'] and lock['dev_arms']['visible'] == lock['dev_screen'][best]
        assert bool(d['test']) == accepted(screen[best],90)
        row = dict(form=best, fixed_identity_misses=d['parity']['frozen_prefix_mismatch_rows'])
        for split,arms,src in [('dev',lock['dev_arms'],lock),('test',d['test'],d)]:
            if not arms:
                assert split == 'test' and d['verdict'] == 'dev_visible_gate'
                continue
            counts, main, alt = evaluate(d['panels'][split],arms)
            assert src['verdict'] == src['base'] == main and src['challenger'] == alt
            row[split] = counts
        summary[name] = row
    assert len(set(old+new)) == len(old+new) == 12244
    for c in contracts:
        assert digest(old) == c['prior_sha'] and digest(new) == c['new_sha'] and panels == c['panels']
    return dict(ids=len(old+new),experiments=summary)


if __name__ == '__main__':
    assert __debug__
    out = report()
    if sys.argv[1:] == ['--check']:
        assert out == json.loads((HERE/'cycle8.json').read_text())
    else:
        print(json.dumps(out, indent=2, sort_keys=True))