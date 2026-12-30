"""Disjoint lexical panels by tokenizer index, not by estimated frequency."""
from lexical import design, regenerate, decision
from tables import ARMS

BANDS = {'early': (0, 20000), 'middle': (20000, 60000), 'late': (60000, 128000)}


def validate(name, panel):
    lo, hi = BANDS[name]
    ids = regenerate('duo', panel)
    assert all(lo <= v < hi for r in panel for m in r['values'] for v in m)
    return ids


def allocate(available, banned):
    assert len(set(available)) == len(available)
    clean = [v for v in available if v not in banned]
    payloads = {k: [v for v in clean if lo <= v < hi][:320]
                for k, (lo, hi) in BANDS.items()}
    used = {v for group in payloads.values() for v in group}
    assert len(used) == 960
    keys = [v for v in clean if v not in used][:480]
    assert len(keys) == 480
    panels = {}
    for j, (name, vals) in enumerate(payloads.items()):
        block = keys[160*j:160*(j+1)]
        ids = [v for i in range(80) for v in block[2*i:2*i+2]+vals[4*i:4*i+4]]
        for split, group in [('dev', ids[:96]), ('test', ids[96:])]:
            panel = design('duo', group)
            assert validate(name, panel) == group
            panels[name+'_'+split] = panel
    return panels


def grades(scores):
    assert set(scores) == set(ARMS) | {'standalone_wrong'}
    main = {k: scores[k] for k in ARMS}
    challenger = dict(main, writer=scores['standalone'], wrong=scores['standalone_wrong'])
    return decision(main), decision(challenger)
