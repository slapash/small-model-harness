"""Frozen early-exit value encoders; never see keys or queries."""
from lexical import design, decision
from strata import validate as within, grades as original
from tables import ARMS, BOS, BLANK
from gain import improved

PREFIX = {'solo': [], 'bos': [BOS], 'repeat': [BLANK]*3}
EXPS = tuple(PREFIX)


def donor_ids(name, tokens):
    assert name in EXPS and tokens and len(set(tokens)) == len(tokens)
    assert all(20000 <= v < 60000 for v in tokens)
    return [PREFIX[name]+[v] for v in tokens]


def validate_route(name, rec, n):
    assert rec == dict(count=n, blocks=3, length=len(PREFIX[name])+1,
                       linf=0, downstream=0, reference_calls=(n+31)//32)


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


def grades(scores):
    required = set(ARMS) | {'standalone_wrong'}
    assert set(scores) == required | {'short', 'short_wrong'}
    base, donor = original({k: scores[k] for k in required})
    variant = dict(scores, writer=scores['short'], wrong=scores['short_wrong'])
    verdict = decision(variant)
    if verdict == 'pass' and not improved(scores['writer'], scores['short']):
        verdict = 'insufficient_gain'
    return verdict, base, donor
