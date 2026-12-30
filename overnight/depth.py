"""Cycle 9. Block outputs, not inputs. No fitting or post-test layer selection."""
from tables import eligible

SITES = {'b0': 0, 'b1': 1, 'b2': 2, 'halo': 0}
ARMS9 = ('visible', 'blank', *SITES, *(a+'_wrong' for a in SITES))


def halo(cols, length):
    assert cols and min(cols) >= 0
    z = sorted({c+t for c in cols for t in range(7)})
    assert z[-1] < length
    return z


def trajectory(obs):
    return [[(v, top > runner) for v, top, runner in row] for row in obs]


def aligned(arms):
    return trajectory(arms['visible']['obs']) == trajectory(arms['halo']['obs'])


def grades(s, same):
    assert set(s) == set(ARMS9) and s['blank']['changed_both'] == 0
    def status(name):
        w = s[name+'_wrong']
        assert w['reverse_full'] == s[name]['full']
        if not eligible(s[name]):
            return 'below_gate'
        if w['changed_both'] or w['reverse_full']*10 < 9*w['sets']:
            return 'reversal_gate'
        return 'pass'
    b0, b1 = status('b0'), status('b1')
    if not eligible(s['visible']):
        verdict = 'visible_gate'
    elif not same:
        verdict = 'halo_mismatch'
    elif status('halo') != 'pass':
        verdict = 'halo_gate'
    elif any(s[a+'_wrong']['changed_both'] for a in SITES):
        verdict = 'reversal_gate'
    elif b0 != 'pass':
        verdict = 'b0_'+b0
    elif s['b0']['full'] - s['b2']['full'] < 4:
        verdict = 'small_gain'
    else:
        verdict = 'pass'
    return verdict, b0, b1


def route9(trace, n, width):
    c = trace['cols']
    assert len(c) == 2*width and c == sorted(set(c))
    assert all(c[i] == c[i-1]+1 for i in range(1,len(c)) if i%width)
    assert trace['expanded'] == halo(c, trace['length'])
    assert trace['donors'] == 2*n and trace['kernel'] == 7
    assert trace['flip'] == [i^1 for i in range(2*n)]
