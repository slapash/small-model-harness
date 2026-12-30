"""Re-grade stored logits, including the dev choice. Does not run a model."""
import hashlib
import json
import sys
from pathlib import Path
from grade import choose, decode, digest, score
from tables import EXPS, FORMS, ARMS, eligible, validate, verdict, worlds

ROOT = Path(__file__).resolve().parents[1]


def check_record(panel, rec):
    obs = rec['obs']
    s = score(panel, obs)
    assert rec['stats'] == s
    # Also compute complete sets independently of position counters.
    preds = decode(panel, obs)
    assert s['full'] == sum(row['values'] == pred for row, pred in zip(panel, preds))
    assert sum(s['position']) == s['correct']
    return s


def check_arms(panel, arms):
    scores = {arm: check_record(panel, rec) for arm, rec in arms.items()}
    if eligible(scores['visible']):
        assert set(arms) == set(ARMS)
        k = len(panel[0]['keys'])
        for arm, other in [('blank', 'blank'), ('wrong', 'writer')]:
            x, y = (decode(panel, arms[a]['obs']) for a in (arm, other))
            assert x == [p[::-1] for p in y]
        z = arms['blank']['obs']
        assert all(z[i:i+k] == z[i+k:i+2*k] for i in range(0, len(z), 2*k))
    else:
        assert set(arms) == {'visible'}
    return verdict(scores)


def check(path, seen):
    data = json.loads(path.read_bytes())
    cpu, lock = data['cpu'], data['lock']
    c = cpu['contract']
    exp = c['experiment']
    assert exp in EXPS and c['site'] == 2 and c['cache'] is False
    assert c['revision'] == 'f72dfe953f534820b0cbbbff63b003fd2d43ced5'
    assert c['attention'] == 'sdpa' and data['env']['dtype'] == 'torch.bfloat16'
    assert c['writer_sha'] == '10c77d23929e9763f606eb404113842f00ff6c195a02034087c8f610ea005f66'
    assert c['model_params'] == 1728801536 and c['writer_params'] == 589920
    assert c['split']['distinct_key_ids'] == 800 and c['split']['bos'] == 124894
    assert data['immutable'] and cpu['device'] == 'cpu' and 0 < data['seconds'] < 1200
    for state in (cpu, data):
        diff = state['parity']
        assert diff['tap'] == diff['identity'] == diff['after'] == 0 and diff['active'] > 0
    assert lock['contract_sha'] == digest(c) and data['lock_sha'] == digest(lock)
    assert lock['locked_at'] <= data['finished_at']
    for split, n in [('dev', 16), ('test', 64)]:
        panel = data['panels'][split]
        assert len(panel) == n and digest(panel) == c['split']['panels'][exp+'_'+split]
        validate(exp, panel)
        keys = [s for row in panel for s in row['keys']]
        assert panel == worlds(exp, keys) and seen.isdisjoint(keys)
        seen.update(keys)
    assert c['forms'] == list(FORMS) and len(lock['dev_screen']) == len(FORMS)
    dev = data['panels']['dev']
    screen = [check_record(dev, rec) for rec in lock['dev_screen']]
    idx = choose(screen)
    assert idx == lock['choice'] and lock['dev_screen'][idx] == lock['dev_arms']['visible']
    assert check_arms(dev, lock['dev_arms']) == lock['verdict']
    assert bool(data['test']) == eligible(screen[idx])
    result = check_arms(data['panels']['test'], data['test']) if data['test'] else 'dev_visible_gate'
    assert data['verdict'] == result
    if path.parent.parent.name in ('working', 'fails'):
        assert (result == 'pass') == (path.parent.parent.name == 'working')
    print(path.parent.name, exp, result)
    return c['split']['panels']


if __name__ == '__main__':
    assert __debug__
    paths = list(map(Path, sys.argv[1:])) or sorted(ROOT.glob('*/hidden_values_*/result.json'))
    seen = set()
    assert len({digest(check(p, seen)) for p in paths}) <= 1
