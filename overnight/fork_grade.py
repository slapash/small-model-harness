"""Runtime-independent paired decision gate for cache branches."""
import math
from tables import verdict

EXPS = {'fork': 'quartet', 'chunk': 'quartet', 'replay': 'edit'}
ARMS = ('visible', 'blank', 'native', 'writer', 'wrong')


def ranges(kind, cols, length):
    assert kind in EXPS and len(cols) == len(set(cols)) == 4
    start = cols[0] if kind == 'replay' else 0
    end = cols[-1]+1 if kind == 'chunk' else length-2
    assert 0 <= start <= min(cols) <= max(cols) < end <= length-2
    return start, end


def compare(x, y, diffs):
    assert len(x) == len(y) == len(diffs) > 0
    assert all(math.isfinite(z) and z >= 0 for z in diffs)
    def decision(z):
        return z[0] if z[1] > z[2] else None
    mismatches = [i for i, (a, b) in enumerate(zip(x, y)) if decision(a) != decision(b)]
    return dict(n=len(x), same=len(x)-len(mismatches), mismatches=mismatches,
                same_id=sum(a[0] == b[0] for a, b in zip(x, y)), linf=max(diffs))


def passes(c):
    return 100*c['same'] >= 99*c['n'] > 0


def decision(arms):
    for mode in ('fresh', 'cached'):
        state = verdict({a: v[mode]['stats'] for a, v in arms.items()})
        if state != 'pass':
            return mode+'_'+state
    assert set(arms) == set(ARMS)
    return 'pass' if all(passes(v['agreement']) for v in arms.values()) else 'cache_disagreement'
