"""Receipt format: one [unrestricted top ID, top logit, second logit] per query."""
import hashlib
import json
import math
from tables import LABELS, CODES, count


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def decode(panel, obs):
    n = len(panel[0]['keys'])
    assert len(obs) == len(panel)*2*n
    lookup = dict(zip(CODES, LABELS))
    chars = []
    for idx, a, b in obs:
        assert type(idx) is int and 0 <= idx < 128000
        assert math.isfinite(a) and math.isfinite(b) and a >= b
        chars.append(lookup.get(idx, '?') if a > b else '?')
    s = ''.join(chars)
    return [[s[i:i+n], s[i+n:i+2*n]] for i in range(0, len(s), 2*n)]


def score(panel, obs):
    stats = count(panel, decode(panel, obs))
    stats['ties'] = sum(a == b for _, a, b in obs)
    return stats


def choose(scores):
    return max(range(len(scores)), key=lambda i: (scores[i]['full'], scores[i]['changed_both']))
