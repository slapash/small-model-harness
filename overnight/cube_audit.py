"""Independent reconstruction for Cycle 14: 3-axis counterfactual cubes and error taxonomy."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LETTERS = ('abcdefghijklmnopqrst', 'KLMNOPQRSTABCDEFGHIJ')
IDS = (
    [267, 293, 280, 277, 320, 291, 335, 311, 723, 495, 442, 308, 295, 316, 286, 283, 8616, 376, 274, 265],
    [483, 402, 356, 427, 480, 372, 1392, 408, 325, 336, 334, 378, 340, 388, 407, 410, 417, 403, 358, 461],
)
TOKEN = dict(zip(''.join(LETTERS), IDS[0] + IDS[1], strict=True))


def unfold(panel, n, start):
    ks_ref = sorted(LETTERS[0][start:start + n])
    vs_ref = sorted(LETTERS[1][start:start + n])
    q, y, tables = [], [], []
    for entry in panel:
        a, b = entry['keys']
        c, d = entry['values']
        queries = entry['queries']
        assert sorted(a) == sorted(b) == ks_ref and all(x != y0 for x, y0 in zip(a, b))
        assert sorted(c) == sorted(d) == vs_ref and all(x != y0 for x, y0 in zip(c, d))
        assert len(queries) == len(set(queries)) == 2 and set(queries) <= set(a)
        assert len({k.index(z) for z in queries for k in (a, b)}) == 4
        cube_y = []
        for v in (c, d):
            for k in (a, b):
                for z in queries:
                    q.append(z)
                    ans = TOKEN[v[k.index(z)]]
                    y.append(ans)
                    cube_y.append(ans)
                    tables.append({TOKEN[ch] for ch in v})
        assert len(set(cube_y)) == 8
    return q, y, tables


def metrics(y, obs):
    assert len(y) == len(obs) and len(y) % 8 == 0
    pred = [t if a > b else None for t, a, b in obs]
    ok = [a == b for a, b in zip(pred, y)]

    def sets(order):
        return sum([pred[s + i] for i in order] == y[s:s + 8] for s in range(0, len(y), 8))

    def pairs(j):
        return sum(ok[i] and ok[i ^ j] for i in range(len(y)) if not (i & j))

    return (
        dict(
            rows=len(y),
            sets=len(y) // 8,
            correct=sum(ok),
            ties=pred.count(None),
            full=sets(range(8)),
            qboth=pairs(1),
            kboth=pairs(2),
            vboth=pairs(4),
            qreverse=sets([i ^ 1 for i in range(8)]),
            kreverse=sets([i ^ 2 for i in range(8)]),
            vreverse=sets([i ^ 4 for i in range(8)]),
        ),
        ok,
    )


def classify(i, y, obs, table_vals):
    t, a, b = obs
    if a == b:
        return 'tie'
    if t == y[i]:
        return 'hit'
    for label, bit in (('qswap', 1), ('kswap', 2), ('vswap', 4)):
        if t == y[i ^ bit]:
            return label
    return 'other_table' if t in table_vals else 'outside'


def details(panel, n, start, arms):
    q, y, tables = unfold(panel, n, start)
    ok, results = {}, {}
    for name, r in arms.items():
        s, ok[name] = metrics(y, r['obs'])
        assert s == r['stats']
        errors = Counter(classify(i, y, o, tables[i]) for i, o in enumerate(r['obs']))
        assert errors['hit'] == s['correct'] and errors['tie'] == s['ties']
        results[name] = dict(
            s,
            outputs=dict(errors),
            miss_by_key=dict(Counter(k for k, b in zip(q, ok[name]) if not b)),
        )
    for src, dst, bit in [
        ('joint', 'qswap', 1),
        ('joint', 'kswap', 2),
        ('joint', 'vswap', 4),
        ('early', 'early_wrong', 2),
        ('writer', 'writer_wrong', 2),
    ]:
        for field in ('obs', 'candidates'):
            v = arms[src][field]
            assert arms[dst][field] == [v[i ^ bit] for i in range(len(y))]
    assert len(set(map(tuple, arms['blank']['obs']))) == 1
    order = ['visible', 'joint', 'early', 'exposed', 'writer']
    cases = Counter(''.join(str(int(ok[k][i])) for k in order) for i in range(len(y)))
    return dict(
        rows=len(q),
        query_coverage=dict(Counter(q)),
        answer_coverage=dict(Counter(map(str, y))),
        order=order,
        cases=dict(cases),
        arms=results,
    )


def report():
    out, seen = {}, set()
    dev_syms, test_syms = set(), set()
    for exp, n in [('eight', 8), ('nine', 9), ('ten', 10)]:
        (path,) = ROOT.glob('*/cube_' + exp + '/result.json')
        d = json.loads(path.read_bytes())
        assert d['cpu']['contract']['experiment'] == exp
        p = d['panels']
        for split, start, count in [('dev', 0, 8), ('test', 10, 32)]:
            assert len(p[split]) == count
            for e in p[split]:
                for k in e['keys']:
                    (dev_syms if split == 'dev' else test_syms).update(k)
                    for v in e['values']:
                        (dev_syms if split == 'dev' else test_syms).update(v)
                        fn = tuple(sorted(zip(k, v)))
                        assert fn not in seen
                        seen.add(fn)
        lock = d['lock']
        _, y, _ = unfold(p['dev'], n, 0)
        ranks = []
        for i, form in enumerate(lock['dev_screen']):
            s, _ = metrics(y, form['obs'])
            ranks.append((s['full'], min(s['qboth'], s['kboth'], s['vboth']), s['correct'], -i))
        assert lock['choice'] == -max(ranks)[-1]
        out[exp] = dict(
            verdict=d['verdict'],
            choice=lock['choice'],
            dev=details(p['dev'], n, 0, lock['dev_arms']),
            test=details(p['test'], n, 10, d['test']) if d['test'] else None,
        )
    assert len(seen) == 480 and dev_syms.isdisjoint(test_syms)
    return out


if __name__ == '__main__':
    data = report()
    if sys.argv[1:] == ['--check']:
        assert data == json.loads(Path(__file__).with_name('cycle14.json').read_text())
    else:
        print(json.dumps(data, indent=2, sort_keys=True))
