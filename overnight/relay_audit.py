"""Recompute strict paths and paired confounds from observed top-two scores only."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHABETS = ((388,407,410,502,518,422), (334,378,340,1549,766,895))


def measure(gold, rows):
    width = len(gold[0])
    assert len(rows) == len(gold) and len(rows) % 6 == 0
    broken = [0]*width
    ties = [0]*width
    won = []
    recovered = 0
    for target, obs in zip(gold, rows):
        assert len(target) == len(obs) == width
        intact = True
        for j,(answer,(token,hi,lo)) in enumerate(zip(target,obs)):
            assert 0 <= token < 128000 and math.isfinite(hi) and math.isfinite(lo) and hi >= lo
            right = token == answer and hi > lo
            broken[j] += int(intact and not right)
            ties[j] += int(hi == lo)
            intact &= right
        won.append(intact)
        recovered += int(right and not intact)
    prefix = [len(rows)-sum(broken[:j+1]) for j in range(width)]
    both = sum(p and q for p,q in zip(won[::2],won[1::2]))
    full = sum(all(won[i:i+6]) for i in range(0,len(won),6))
    return dict(full=full, both=both, prefix=prefix, ties=ties, recovered=recovered,
                first_loss=broken, correct=sum(won), final=sum(won)+recovered), won


def inspect_split(panel, arms):
    expected = []
    for entry in panel:
        for i in range(6):
            x = entry['starts'][i//2]
            path = []
            for j,f in enumerate([entry['maps'][i%2]]+entry['maps'][2:]):
                x = f[x]
                path.append(ALPHABETS[j%2][x])
            expected.append(path)
    obs = {a:b['obs'] for a,b in arms.items()}
    spread, confident, margins, differences = [], 0, [], 0
    stitched = []
    for i,path in enumerate(expected):
        if i%6 == 0:
            spread.append(len({v[0] for v in expected[i:i+6]}))
        assert all(x != y for x,y in zip(path, expected[i^1]))
        assert all(v[i][0] == obs['visible'][i][0] for v in obs.values())
        assert obs['wrong'][i][1:] == obs['soft'][i^1][1:]
        assert obs['blank'][i][1:] == obs['blank'][i-i%6][1:]
        stitched.append([path[0]] + expected[i^1][1:])
        for j,(_,a,b) in enumerate(obs['soft'][i][:-1]):
            margins.append(a-b)
            # Lower bound even if the remaining logits were equal to the runner-up.
            confident += int(1/(1+127999*math.exp(b-a)) >= .9)
            differences += int(obs['hard'][i][j+1] != obs['soft'][i][j+1])
    out, wins = {}, {}
    for name,rows in obs.items():
        out[name], wins[name] = measure(expected,rows)
        for k in ('full','both','correct','prefix','ties','final'):
            assert arms[name]['stats'][k] == out[name][k]
    out['reversal'], _ = measure(stitched,obs['wrong'])
    for k in ('full','both','correct'):
        assert out['reversal'][k] == arms['wrong']['stats']['reverse_'+k]
    out['path_discordance'] = {a:dict(soft_only=sum(x and not y for x,y in zip(wins['soft'],wins[a])),
                                      other_only=sum(y and not x for x,y in zip(wins['soft'],wins[a])))
                               for a in ('visible','native','hard')}
    out['distinct_downstream_queries'] = sum(spread)
    out['query_histogram'] = {str(i):spread.count(i) for i in range(3,7)}
    out['bridge'] = dict(n=len(margins), min_margin=min(margins), max_margin=max(margins),
                         guaranteed_90pct_mass=confident, soft_hard_observation_changes=differences)
    return out


def report():
    seen, out = set(), {}
    for path in sorted(ROOT.glob('*/relay_*/result.json')):
        d = json.loads(path.read_text())
        name = d['cpu']['contract']['experiment']
        assert name not in out
        out[name] = {}
        for split,panel in d['panels'].items():
            for item in panel:
                for perm in item['maps']:
                    assert sorted(perm) == list(range(6)) and tuple(perm) not in seen
                    seen.add(tuple(perm))
            arms = d['test'] if split == 'test' else d['lock']['dev_arms']
            if arms is not None:
                out[name][split] = inspect_split(panel,arms)
    assert len(seen) == 480 and set(out) == {'two','three','four'}
    return out


if __name__ == '__main__':
    data = report()
    if sys.argv[1:] == ['--check']:
        assert data == json.loads(Path(__file__).with_name('cycle11.json').read_text())
    else:
        print(json.dumps(data,indent=2,sort_keys=True))
