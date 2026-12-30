"""Value-only span encodings before first attention. No key or query inputs."""
from tables import eligible, BOS, BLANK

SITES = {'native': 0, 'joint': 0, 'single': 0, 'late': 2}
ARMS10 = ('visible', 'blank', *SITES, *(a+'_wrong' for a in SITES))


def payload(name, seqs, width):
    assert name in ('joint','single','late') and seqs and len(seqs)%4 == 0
    assert all(len(s) == width and all(20000 <= v < 60000 for v in s) for s in seqs)
    if name == 'single':
        return [[BOS, v] for s in seqs for v in s], [1]
    return [[BOS, *s] for s in seqs], list(range(1,width+1))


def grades(s):
    assert set(s) == set(ARMS10) and s['blank']['changed_both'] == 0
    def status(name):
        w = s[name+'_wrong']
        assert w['reverse_full'] == s[name]['full']
        if not eligible(s[name]):
            return 'below_gate'
        if w['changed_both'] or w['reverse_full']*10 < 9*w['sets']:
            return 'reversal_gate'
        return 'pass'
    joint, single = status('joint'), status('single')
    if not eligible(s['visible']):
        verdict = 'visible_gate'
    elif status('native') != 'pass':
        verdict = 'native_gate'
    elif any(s[a+'_wrong']['changed_both'] for a in SITES):
        verdict = 'reversal_gate'
    elif joint != 'pass':
        verdict = 'joint_'+joint
    elif s['native']['full'] - s['joint']['full'] > 2:
        verdict = 'native_gap'
    else:
        verdict = 'pass'
    return verdict, joint, single


def route10(trace, n, width):
    c = trace['cols']
    assert len(c) == 2*width and c == sorted(set(c))
    assert 0 < c[0] and c[-1] < trace['length'] and c[width] > c[width-1]+1
    assert all(c[i] == c[i-1]+1 for i in range(1,len(c)) if i%width)
    assert trace['width'] == width and trace['bos'] == BOS
    assert trace['donors'] == 2*n and trace['flip'] == [i^1 for i in range(2*n)]
