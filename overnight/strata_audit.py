"""Independent stratum audit. Verify locked screens, both gates and paired errors."""
import json
import sys
from lex_audit import HERE, digest, inventory, twins, recount, audit


def dev_open(text):
    return 10*text['full'] >= 9*text['sets'] > 0 and 10*text['changed_both'] >= 9*text['changed'] > 0


def classify(text, native, good, swapped):
    if not dev_open(text):
        return 'visible_gate'
    if 10*native['full'] < 9*text['sets']:
        return 'native_gate'
    if 20*good['full'] < 17*text['sets']:
        return 'writer_below_gate'
    if 20*swapped['reverse_full'] < 17*text['sets'] or swapped['changed_both']:
        return 'reversal_gate'
    return 'pass'


def bound(panel, lo, hi):
    assert all(lo <= v < hi for row in panel for mapping in row['values'] for v in mapping)


def prior():
    old = json.loads((HERE/'prior_ids.json').read_text())
    for name in ('duo', 'independent', 'collision'):
        path, = HERE.parent.glob('*/lexical_'+name+'/result.json')
        d = json.loads(path.read_text())
        for split in ('dev', 'test'):
            old.extend(inventory(d['panels'][split], name == 'collision'))
    assert len(old) == 3840
    return old


def inspect_arms(panel, arms, receipt):
    result = audit(panel, arms)
    twins(arms['standalone']['obs'], arms['standalone_wrong']['obs'], 2)
    assert not arms['blank']['stats']['changed_both']
    for key, active, swap in [('verdict', 'writer', 'wrong'),
                              ('challenger', 'standalone', 'standalone_wrong')]:
        grade = classify(*(arms[a]['stats'] for a in ('visible', 'native', active, swap)))
        assert grade == receipt[key], (grade, receipt[key])
        result[key] = grade
    return result


def report():
    old, new, panels, stats, contracts = prior(), [], {}, {}, []
    for name, low, high in [('early', 0, 20000), ('middle', 20000, 60000), ('late', 60000, 128000)]:
        path, = HERE.parent.glob('*/stratum_'+name+'/result.json')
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
            assert d['test'] == {} and d['verdict'] == d['challenger'] == 'dev_visible_gate'
    assert len(set(old + new)) == len(old + new) == 5280
    for c in contracts:
        assert digest(old) == c['prior_sha'] and digest(new) == c['new_sha']
        assert panels == c['panels']
    return dict(ids=len(old + new), experiments=stats)


if __name__ == '__main__':
    assert __debug__
    out = report()
    if sys.argv[1:] == ['--check']:
        assert out == json.loads((HERE/'cycle4.json').read_text())
    else:
        print(json.dumps(out, indent=2, sort_keys=True))