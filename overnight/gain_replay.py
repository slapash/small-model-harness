"""Recompute scalar calibration results from paired raw top-two observations without torch."""
import hashlib
import json
import sys
from pathlib import Path
from grade import choose, digest
from lexical import score
from gain import EXPS, GRID, validate, grades, select
from tables import FORMS, ARMS, eligible

ROOT = Path(__file__).resolve().parents[1]


def check_record(panel, rec):
    obs = rec['obs']
    s = score(panel, obs)
    assert rec['stats'] == s and sum(s['position']) == s['correct']
    k = len(panel[0]['keys'])
    assert s['full'] == sum(all(a > b and t == v for (t, a, b), v in zip(
        obs[i*2*k:(i+1)*2*k], sum(r['values'], []), strict=True)) for i, r in enumerate(panel))
    return s


def check_arms(panel, arms):
    assert set(arms) == set(ARMS) | {'standalone_wrong', 'calibrated', 'calibrated_wrong'}
    scores = {arm: check_record(panel, rec) for arm, rec in arms.items()}
    k = len(panel[0]['keys'])
    for arm, other in [('blank','blank'), ('wrong','writer'), ('standalone_wrong','standalone'), ('calibrated_wrong','calibrated')]:
        z = arms[other]['obs']
        assert arms[arm]['obs'] == [z[i ^ k] for i in range(len(z))]
    assert scores['blank']['changed_both'] == 0
    return grades(scores)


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
    assert c['split']['distinct_ids'] == 6720 and c['split']['bos'] == 124894
    assert set(c['sources']) == {'overnight/'+n+'.py' for n in (
        'gain_probe', 'gain', 'strata', 'lex_probe', 'lexical', 'probe', 'frozen', 'tables', 'panels', 'grade')} | {
            'internals/slot_writer.py', 'internals/__init__.py'}
    for src, sha in c['sources'].items():
        assert hashlib.sha256((ROOT/src).read_bytes()).hexdigest() == sha
    assert cpu['env']['transformers'] == data['env']['transformers'] == '5.24.1'
    assert data['immutable'] and cpu['device'] == 'cpu' and 0 < data['seconds'] < 1200
    for state in (cpu, data):
        diff = state['parity']
        assert diff['tap'] == diff['identity'] == diff['after'] == 0 and diff['active'] > 0
    assert lock['contract_sha'] == digest(c) and data['lock_sha'] == digest(lock)
    assert lock['locked_at'] <= data['finished_at']
    for split, n in [('dev', 16), ('test', 64)]:
        panel = data['panels'][split]
        assert len(panel) == n and digest(panel) == c['split']['panels'][exp+'_'+split]
        keys = validate(exp, panel)
        assert seen.isdisjoint(keys)
        seen.update(keys)
    assert c['forms'] == list(FORMS) and len(lock['dev_screen']) == len(FORMS)
    dev = data['panels']['dev']
    screen = [check_record(dev, rec) for rec in lock['dev_screen']]
    idx = choose(screen)
    assert idx == lock['choice'] and lock['dev_screen'][idx] == lock['dev_arms']['visible']
    assert check_arms(dev, lock['dev_arms']) == (lock['verdict'], lock['base'], lock['challenger'])
    grid = lock['grid']
    assert [r['g'] for r in grid] == list(GRID)
    assert grid[0]['direct'] == lock['dev_arms']['writer'] and grid[0]['swap'] == lock['dev_arms']['wrong']
    for r in grid:
        check_record(dev, r['swap'])
        z = r['direct']['obs']
        assert r['swap']['obs'] == [z[i ^ 2] for i in range(len(z))]
    g = select([check_record(dev, r['direct']) for r in grid])
    assert g == lock['gain']
    best = grid[GRID.index(g)]
    assert best['direct'] == lock['dev_arms']['calibrated'] and best['swap'] == lock['dev_arms']['calibrated_wrong']
    if g == 1 and data['test']:
        assert data['test']['writer'] == data['test']['calibrated']
    assert bool(data['test']) == eligible(screen[idx])
    result, base, other = check_arms(data['panels']['test'], data['test']) if data['test'] else ('dev_visible_gate',)*3
    assert data['base'] == base and data['verdict'] == result and data['challenger'] == other
    if path.parent.parent.name in ('working', 'fails'):
        assert (result == 'pass') == (path.parent.parent.name == 'working')
    print(path.parent.name, exp, result)
    return c['split']['panels']


if __name__ == '__main__':
    assert __debug__
    paths = list(map(Path, sys.argv[1:])) or sorted(ROOT.glob('*/gain_*/result.json'))
    seen = set()
    assert len({digest(check(p, seen)) for p in paths}) <= 1