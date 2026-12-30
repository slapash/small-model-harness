"""Table design and exact paired grading. No inference dependencies."""
import itertools
import random

EXPS = ('pair', 'quartet', 'edit')
FORMS = ('Copy the matching line from the list exactly.\nList:\n',
         'Repeat the entire line for the given key, exactly as written.\nRecords:\n')
LABELS = 'ABXY'
CODES = [334, 378, 1549, 766]
BLANK = 8187
BOS = 124894
PRE = '<|startoftext|><|im_start|>user\n'
POST = '<|im_end|>\n<|im_start|>assistant\n<think></think>'
ARMS = ('visible', 'blank', 'native', 'standalone', 'raw', 'writer', 'wrong')


def worlds(exp, keys):
    k = 2 if exp == 'pair' else 4
    assert exp in EXPS and len(keys) % k == 0
    rows = []
    rng = random.Random(34891 + EXPS.index(exp) + len(keys))
    permutations = list(map(''.join, itertools.permutations(LABELS[:k])))
    for i in range(len(keys) // k):
        if exp == 'edit':
            a = format(i % 16, '04b').replace('0', 'A').replace('1', 'B')
            j = (i // 16 + i) % k
            b = a[:j] + ('A' if a[j] == 'B' else 'B') + a[j+1:]
        else:
            a = permutations[i % len(permutations)]
            b = rng.choice([p for p in permutations if all(x != y for x, y in zip(a, p))])
        rows.append(dict(keys=keys[i*k:(i+1)*k], values=[a, b]))
    return rows


def validate(exp, panel):
    keys = []
    for row in panel:
        a, b = row['values']
        assert len(row['keys']) == len(a) == len(b) == (2 if exp == 'pair' else 4)
        assert sum(x != y for x, y in zip(a, b)) == (1 if exp == 'edit' else len(a))
        if exp != 'edit':
            assert sorted(a) == sorted(b) == list(LABELS[:len(a)])
        else:
            assert set(a+b) <= set('AB')
        keys.extend(row['keys'])
    assert len(keys) == len(set(keys)) and 'item' not in keys
    if exp == 'edit' and len(panel) == 64:
        assert len({(a, b) for a, b in (r['values'] for r in panel)}) == 64


def count(panel, predictions):
    n = len(panel[0]['keys'])
    stats = dict(sets=len(panel), full=0, reverse_full=0, correct=0, invalid=0,
                 changed=0, changed_both=0, reversed_both=0, unchanged=0, stable=0,
                 position=[0]*n, decisions=len(panel)*n*2)
    for row, pred in zip(panel, predictions, strict=True):
        a, b = row['values']
        x, y = pred
        assert len(x) == len(y) == len(a) == len(b) == n
        stats['full'] += (a == x and b == y)
        stats['reverse_full'] += (a == y and b == x)
        stats['invalid'] += sum(c not in (LABELS if 'X' in a else 'AB') for c in x+y)
        for j in range(n):
            correct = int(a[j] == x[j]) + int(b[j] == y[j])
            stats['correct'] += correct
            stats['position'][j] += correct
            if a[j] == b[j]:
                stats['unchanged'] += 1
                stats['stable'] += correct == 2
            else:
                stats['changed'] += 1
                stats['changed_both'] += correct == 2
                stats['reversed_both'] += a[j] == y[j] and b[j] == x[j]
    return stats


def eligible(s):
    return s['full']*10 >= 9*s['sets'] and s['changed_both']*10 >= 9*s['changed']


def verdict(scores):
    if not eligible(scores['visible']):
        return 'visible_gate'
    z, n, w, r = (scores[a] for a in ('blank', 'native', 'writer', 'wrong'))
    assert z['changed_both'] == 0
    if n['full']*10 < 9*n['sets']:
        return 'native_gate'
    if w['full']*100 < 85*w['sets']:
        return 'writer_below_gate'
    if r['reverse_full']*100 < 85*r['sets'] or r['changed_both']:
        return 'reversal_gate'
    return 'pass'
