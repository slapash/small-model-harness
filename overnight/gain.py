"""Three dev-only scalar calibrations, each on its own new paired panel."""
from lexical import design, decision
from strata import validate as within, grades as original
from tables import ARMS

EXPS = ('whole', 'centered', 'skip')
GRID = (1., .75, 1.25, 1.5, 2.)


def adjust(method, g, y, center, skip):
    assert method in EXPS and g in GRID
    if g == 1:
        return y
    if method == 'whole':
        return g*y
    if method == 'centered':
        return center + g*(y-center)
    return y + (g-1)*skip


def validate(name, panel):
    assert name in EXPS
    return within('middle', panel)


def allocate(available, banned):
    assert len(set(available)) == len(available)
    clean = [v for v in available if v not in banned]
    payload = [v for v in clean if 20000 <= v < 60000][:960]
    used = set(payload)
    keys = [v for v in clean if v not in used][:480]
    assert len(used) == 960 and len(keys) == 480
    panels = {}
    for j, name in enumerate(EXPS):
        start = j*80
        ids = [v for i in range(start, start+80) for v in keys[2*i:2*i+2]+payload[4*i:4*i+4]]
        for split, group in [('dev', ids[:96]), ('test', ids[96:])]:
            panel = design('duo', group)
            assert validate(name, panel) == group
            panels[name+'_'+split] = panel
    return panels


def select(stats):
    assert len(stats) == len(GRID) and all(s['sets'] == 16 for s in stats)
    ranks = [(s['full'], s['changed_both'], s['correct']) for s in stats]
    return GRID[ranks.index(max(ranks))]


def improved(base, candidate):
    assert base['sets'] == candidate['sets'] in (16, 64)
    return (candidate['full'] - base['full'])*16 >= base['sets'] and candidate['correct'] >= base['correct']


def grades(scores):
    required = set(ARMS) | {'standalone_wrong'}
    assert set(scores) == required | {'calibrated', 'calibrated_wrong'}
    base, donor = original({k: scores[k] for k in required})
    variant = dict(scores, writer=scores['calibrated'], wrong=scores['calibrated_wrong'])
    verdict = decision(variant)
    if verdict == 'pass' and not improved(scores['writer'], scores['calibrated']):
        verdict = 'insufficient_gain'
    return verdict, base, donor
