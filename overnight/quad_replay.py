"""Recompute early-exit results from paired raw top-two observations without torch."""
import hashlib
import json
import sys
from pathlib import Path
from grade import choose, digest
from lexical import score
from prefix import EXPS as SIX, validate_route
from quad import EXPS, validate, grades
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
    assert set(arms) == set(ARMS) | {'standalone_wrong', 'short', 'short_wrong'}
    scores = {arm: check_record(panel, rec) for arm, rec in arms.items()}
    k = len(panel[0]['keys'])
    for arm, other in [('blank','blank'), ('wrong','writer'), ('standalone_wrong','standalone'), ('short_wrong','short')]:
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
    assert c['split']['distinct_ids'] == 10480 and c['split']['bos'] == 124894
    assert set(c['sources']) == {'overnight/'+n+'.py' for n in (
        'quad_probe', 'quad', 'prefix_probe', 'prefix', 'gain', 'strata', 'lex_probe', 'lexical', 'probe', 'frozen', 'tables', 'panels', 'grade')} | {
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
    for name in SIX:
        validate_route(name, cpu['parity'][name], EXPS[exp]*16)
    validate_route('bos', lock['route'], EXPS[exp]*16)
    if data['test']:
        validate_route('bos', data['route'], EXPS[exp]*64)
    else:
        assert data['route'] is None
    assert bool(data['test']) == eligible(screen[idx])
    result, base, other = check_arms(data['panels']['test'], data['test']) if data['test'] else ('dev_visible_gate',)*3
    assert data['base'] == base and data['verdict'] == result and data['challenger'] == other
    if path.parent.parent.name in ('working', 'fails'):
        assert (result == 'pass') == (path.parent.parent.name == 'working')
    print(path.parent.name, exp, result)
    return c['split']['panels']


if __name__ == '__main__':
    assert __debug__
    paths = list(map(Path, sys.argv[1:])) or sorted(ROOT.glob('*/quad_*/result.json'))
    seen = set()
    assert len({digest(check(p, seen)) for p in paths}) <= 1