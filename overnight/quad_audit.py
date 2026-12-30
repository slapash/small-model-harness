"""Independent recount of four-slot edits, duplicate sources and early exits."""
import json
import sys
from lex_audit import HERE, digest, inventory, twins, recount, audit, compare
from strata_audit import bound, dev_open, classify
from gain_audit import threshold
from prefix_audit import historical as through5


def historical():
    old = through5()
    for name in ('solo','bos','repeat'):
        path, = HERE.parent.glob('*/prefix_'+name+'/result.json')
        d = json.loads(path.read_text())
        for split in ('dev', 'test'):
            old.extend(inventory(d['panels'][split]))
    assert len(set(old)) == len(old) == 8160
    return old


def stock(name, panel):
    if name == 'independent':
        return inventory(panel)
    assert name in ('edit', 'collision')
    ids = []
    for i, row in enumerate(panel):
        a, b = row['values']
        if (i//4)%2:
            a, b = b, a
        assert len(row['keys']) == len(a) == len(b) == 4
        assert [j for j in range(4) if a[j] != b[j]] == [i%4]
        ids.extend(row['keys']+a)
        if name == 'edit':
            ids.append(b[i%4])
        else:
            assert a.index(b[i%4]) == (i%4+1+(i//4)%3)%4
    if name == 'collision':
        assert inventory(panel, True) == ids
    assert len(ids) == len(set(ids))
    return ids


def positions(panel, hits):
    assert len(hits) == 8*len(panel)
    out = {k:[0]*4 for k in ('changed', 'changed_miss', 'stable', 'stable_miss',
                             'source', 'source_miss', 'destination', 'destination_miss')}
    directions = [[0]*4 for _ in range(4)]
    for i, row in enumerate(panel):
        a, b = row['values']
        for j in range(4):
            tag = 'changed' if a[j] != b[j] else 'stable'
            out[tag][j] += 1
            out[tag+'_miss'][j] += int(not (hits[8*i+j] and hits[8*i+j+4]))
        for m, group in enumerate((a,b)):
            if len(set(group)) == 3:
                src, = [j for j in range(4) if group.count(group[j]) == 2 and a[j] == b[j]]
                dst, = [j for j in range(4) if a[j] != b[j]]
                directions[src][dst] += 1
                for tag, j in [('source',src),('destination',dst)]:
                    out[tag][j] += 1
                    out[tag+'_miss'][j] += int(not hits[8*i+4*m+j])
    return dict(out, directions=directions)


def route(record, length, count):
    assert record == dict(blocks=3, length=length, count=count, linf=0,
                          downstream=0, reference_calls=(count+31)//32)


def parity_check(p):
    assert p['tap'] == p['after'] == p['identity'] == 0 < p['active']


def inspect_arms(panel, arms, receipt):
    result = audit(panel, arms)
    stats = {a: r['stats'] for a, r in arms.items()}
    assert not stats['blank']['changed_both']
    for key, active, swap in [('base', 'writer', 'wrong'),
                              ('verdict', 'short', 'short_wrong'),
                              ('challenger', 'standalone', 'standalone_wrong')]:
        twins(arms[active]['obs'], arms[swap]['obs'], 4)
        grade = classify(stats['visible'], stats['native'], stats[active], stats[swap])
        s = stats[active]
        if grade == 'pass' and 20*s['stable'] < 19*s['unchanged']:
            grade = 'interference_gate'
        if key == 'verdict':
            grade = threshold(grade, stats['writer'], stats[active])
            if grade == 'pass' and 10*s['changed_both'] < 9*s['changed']:
                grade = 'change_gate'
        assert grade == receipt[key], (grade, receipt[key])
        result[key] = grade
    flags = {k: recount(panel, arms[k]['obs'])[1:] for k in ('writer', 'short', 'standalone', 'visible', 'native')}
    for key, left, right in [('vs_base', 'writer', 'short'), ('vs_donor', 'short', 'standalone')]:
        result[key] = {}
        for i, level in enumerate(('rows', 'sets')):
            change = compare(flags[left][i], flags[right][i])
            result[key][level] = dict(left_only=change['writer_only'], right_only=change['comparator_only'],
                                      neither=change['both_wrong'])
    result['short_errors_with_good_controls'] = sum(v and n and not c for v, n, c in zip(
        flags['visible'][0], flags['native'][0], flags['short'][0], strict=True))
    pos = positions(panel, flags['short'][0])
    s = stats['short']
    for key, metric in [('changed','changed_both'), ('stable','stable')]:
        assert sum(pos[key])-sum(pos[key+'_miss']) == s[metric]
    result['by_position'] = pos
    return result


def report():
    old, new, panels, stats, contracts = historical(), [], {}, {}, []
    for name, low, high in [(x, 20000, 60000) for x in ('independent','edit','collision')]:
        path, = HERE.parent.glob('*/quad_'+name+'/result.json')
        d = json.loads(path.read_text())
        contracts.append(d['cpu']['contract']['split'])
        for split in ('dev', 'test'):
            panel = d['panels'][split]
            bound(panel, low, high)
            assert len(panel) == (16 if split == 'dev' else 64)
            assert all(len(row['keys']) == 4 for row in panel)
            new.extend(stock(name, panel))
            panels[name+'_'+split] = digest(panel)
        count = {"independent":8, "edit":5, "collision":4}[name]
        dev, lock = d['panels']['dev'], d['lock']
        lengths = {'solo': 1, 'bos': 2, 'repeat': 4}
        parity_check(d['cpu']['parity'])
        parity_check(d['parity'])
        for condition, length in lengths.items():
            route(d['cpu']['parity'][condition], length, count*16)
        route(lock['route'], 2, count*16)
        if d['test']:
            route(d['route'], 2, count*64)
        else:
            assert d['route'] is None
        assert d['immutable'] and d['cpu']['contract']['experiment'] == name
        assert d['cpu']['contract']['split']['bos'] == 124894
        screen = []
        for rec in lock['dev_screen']:
            s, _, _ = recount(dev, rec['obs'])
            assert s == rec['stats']
            screen.append((s['full'], s['changed_both']))
        assert len(screen) == 2 and screen.index(max(screen)) == lock['choice']
        assert lock['dev_screen'][lock['choice']] == lock['dev_arms']['visible']
        stats[name] = dict(dev=inspect_arms(dev, lock['dev_arms'], lock), test=None)
        if dev_open(lock['dev_arms']['visible']['stats']):
            stats[name]['test'] = inspect_arms(d['panels']['test'], d['test'], d)
        else:
            assert d['test'] == {} and d['verdict'] == d['base'] == d['challenger'] == 'dev_visible_gate'
    assert len(set(old + new)) == len(old + new) == 10480
    for c in contracts:
        assert digest(old) == c['prior_sha'] and digest(new) == c['new_sha']
        assert panels == c['panels']
    return dict(ids=len(old + new), experiments=stats)


if __name__ == '__main__':
    assert __debug__
    out = report()
    if sys.argv[1:] == ['--check']:
        assert out == json.loads((HERE/'cycle7.json').read_text())
    else:
        print(json.dumps(out, indent=2, sort_keys=True))