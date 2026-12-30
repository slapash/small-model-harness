"""Lexical value panels. Token IDs, not decoded strings, are the unit of scoring."""
import math
from tables import BLANK, BOS, verdict

EXPS = {'duo': 6, 'independent': 12, 'collision': 8}


def design(exp, ids):
    stride = EXPS[exp]
    k = 2 if exp == 'duo' else 4
    assert len(ids) == len(set(ids)) > 0 and len(ids) % stride == 0
    assert all(type(t) is int and 0 < t < 128000 and t not in (BLANK, BOS) for t in ids)
    panel = []
    for i, start in enumerate(range(0, len(ids), stride)):
        group = ids[start:start+stride]
        a, b = group[k:2*k], group[2*k:]
        if exp == 'collision':
            b = a.copy()
            j = i % k
            b[j] = a[(j+1+(i//4)%3) % k]
            if (i//4) % 2:
                a, b = b, a
        panel.append(dict(keys=group[:k], values=[a, b]))
    return panel


def regenerate(exp, panel):
    ids = []
    for row in panel:
        a, b = row['values']
        ids.extend(row['keys'])
        if exp == 'collision':
            assert sorted([len(set(a)), len(set(b))]) == [3, 4]
            ids.extend(a if len(set(a)) == 4 else b)
        else:
            ids.extend(a+b)
    assert design(exp, ids) == panel
    return ids


def score(panel, obs):
    k = len(panel[0]['keys'])
    assert len(obs) == len(panel)*2*k
    s = dict(sets=len(panel), full=0, reverse_full=0, correct=0, ties=0,
             other_slot=0, outside=0, decisions=len(obs), position=[0]*k,
             changed=0, changed_both=0, reversed_both=0, unchanged=0, stable=0)
    for i, row in enumerate(panel):
        preds = []
        for w, m in enumerate(row['values']):
            pred = []
            for j, gold in enumerate(m):
                idx, a, b = obs[(2*i+w)*k+j]
                assert type(idx) is int and 0 <= idx < 128000
                assert math.isfinite(a) and math.isfinite(b) and a >= b
                pred.append(idx if a > b else None)
                if a == b:
                    s['ties'] += 1
                elif idx == gold:
                    s['correct'] += 1
                    s['position'][j] += 1
                elif idx in m:
                    s['other_slot'] += 1
                else:
                    s['outside'] += 1
            preds.append(pred)
        s['full'] += preds == row['values']
        s['reverse_full'] += preds[::-1] == row['values']
        for pair, guess in zip(zip(*row['values']), zip(*preds), strict=True):
            if pair[0] == pair[1]:
                s['unchanged'] += 1
                s['stable'] += pair == guess
            else:
                s['changed'] += 1
                s['changed_both'] += pair == guess
                s['reversed_both'] += pair == guess[::-1]
    assert s['correct'] + s['other_slot'] + s['outside'] + s['ties'] == s['decisions']
    return s


def decision(scores):
    status = verdict(scores)
    if status == 'pass':
        w = scores['writer']
        if 100*w['stable'] < 95*w['unchanged']:
            return 'interference_gate'
    return status
