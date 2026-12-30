"""Cycle 5 independent recount, paired transitions, and dev-grid audit."""
import json
import sys
from lex_audit import HERE, digest, inventory, twins, recount, audit, compare
from strata_audit import bound, prior, dev_open, classify


def historical():
    old = prior()
    for name in ('early', 'middle', 'late'):
        path, = HERE.parent.glob('*/stratum_'+name+'/result.json')
        d = json.loads(path.read_text())
        for split in ('dev', 'test'):
            old.extend(inventory(d['panels'][split]))
    assert len(set(old)) == len(old) == 5280
    return old


def threshold(grade, base, new):
    if grade != 'pass':
        return grade
    minimum = {16: 1, 64: 4}[base['sets']]
    if new['full'] < base['full']+minimum or new['correct'] < base['correct']:
        return 'insufficient_gain'
    return 'pass'


def choose(rows):
    assert [r['g'] for r in rows] == [1, .75, 1.25, 1.5, 2]
    def score(row):
        s = row['direct']['stats']
        return s['full'], s['changed_both'], s['correct']
    return max(rows, key=score)


def check_grid(panel, lock):
    grid, arms = lock['grid'], lock['dev_arms']
    for rec in grid:
        for k in ('direct', 'swap'):
            assert recount(panel, rec[k]['obs'])[0] == rec[k]['stats']
        twins(rec['direct']['obs'], rec['swap']['obs'], 2)
    assert (grid[0]['direct'], grid[0]['swap']) == (arms['writer'], arms['wrong'])
    best = choose(grid)
    assert best['g'] == lock['gain']
    assert (best['direct'], best['swap']) == (arms['calibrated'], arms['calibrated_wrong'])


def inspect_arms(panel, arms, receipt):
    result = audit(panel, arms)
    stats = {a: r['stats'] for a, r in arms.items()}
    assert not stats['blank']['changed_both']
    for key, active, swap in [('base', 'writer', 'wrong'),
                              ('verdict', 'calibrated', 'calibrated_wrong'),
                              ('challenger', 'standalone', 'standalone_wrong')]:
        twins(arms[active]['obs'], arms[swap]['obs'], 2)
        grade = classify(stats['visible'], stats['native'], stats[active], stats[swap])
        if key == 'verdict':
            grade = threshold(grade, stats['writer'], stats[active])
        assert grade == receipt[key], (grade, receipt[key])
        result[key] = grade
    flags = {k: recount(panel, arms[k]['obs'])[1:] for k in ('writer', 'calibrated', 'standalone', 'visible', 'native')}
    for key, left, right in [('vs_base', 'writer', 'calibrated'), ('vs_donor', 'calibrated', 'standalone')]:
        result[key] = {}
        for i, level in enumerate(('rows', 'sets')):
            change = compare(flags[left][i], flags[right][i])
            result[key][level] = dict(left_only=change['writer_only'], right_only=change['comparator_only'],
                                      neither=change['both_wrong'])
    result['adjusted_errors_with_good_controls'] = sum(v and n and not c for v, n, c in zip(
        flags['visible'][0], flags['native'][0], flags['calibrated'][0], strict=True))
    return result


def report():
    old, new, panels, stats, contracts = historical(), [], {}, {}, []
    for name, low, high in [(x, 20000, 60000) for x in ('whole','centered','skip')]:
        path, = HERE.parent.glob('*/gain_'+name+'/result.json')
        d = json.loads(path.read_text())
        contracts.append(d['cpu']['contract']['split'])
        for split in ('dev', 'test'):
            panel = d['panels'][split]
            bound(panel, low, high)
            assert len(panel) == (16 if split == 'dev' else 64)
            assert all(len(row['keys']) == 2 for row in panel)
            new.extend(inventory(panel))
            panels[name+'_'+split] = digest(panel)
        dev, lock = d['panels']['dev'], d['lock']
        check_grid(dev, lock)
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
    assert len(set(old + new)) == len(old + new) == 6720
    for c in contracts:
        assert digest(old) == c['prior_sha'] and digest(new) == c['new_sha']
        assert panels == c['panels']
    return dict(ids=len(old + new), experiments=stats)


if __name__ == '__main__':
    assert __debug__
    out = report()
    if sys.argv[1:] == ['--check']:
        assert out == json.loads((HERE/'cycle5.json').read_text())
    else:
        print(json.dumps(out, indent=2, sort_keys=True))