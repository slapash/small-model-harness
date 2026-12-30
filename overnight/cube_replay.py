"""Verify the frozen cube contract and replay every comparison from scored observations."""
import hashlib
import json
import sys
from pathlib import Path
from grade import digest
from cube import EXPS, validate, design, score, eligible, choose, check_arms
from tables import FORMS

ROOT = Path(__file__).resolve().parents[1]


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
    assert c['split']['distinct_functions'] == 480 and c['split']['bos'] == 124894
    assert set(c['sources']) == {'overnight/'+n+'.py' for n in (
        'cube_probe', 'cube', 'probe', 'frozen', 'tables', 'panels', 'grade')} | {
            'internals/slot_writer.py', 'internals/__init__.py'}
    for src, sha in c['sources'].items():
        assert hashlib.sha256((ROOT/src).read_bytes()).hexdigest() == sha
    assert cpu['env']['transformers'] == data['env']['transformers'] == '5.24.1'
    assert data['immutable'] and cpu['device'] == 'cpu' and 0 < data['seconds'] < 1200
    for state in (cpu, data):
        diff = state['parity']
        assert diff['tap'] == diff['identity'] == diff['after'] == 0 and diff['active'] > 0
        assert len(diff['checks']) == 2*len(FORMS) and c['diagnostic_site']==0
        for d in diff['checks']:
            assert d['tap'] == d['identity'] == d['after'] == 0 and d['active'] > 0
    assert lock['contract_sha'] == digest(c) and data['lock_sha'] == digest(lock)
    assert lock['locked_at'] <= data['finished_at']
    assert c['forms'] == list(FORMS) and exp not in seen
    seen.add(exp)
    bank = design()
    assert validate(bank) == {k:v for k,v in c['split'].items() if k != 'rendered'}
    assert data['panels'] == bank[exp]
    dev = bank[exp]['dev']
    screen = lock['dev_screen']
    assert len(screen) == len(FORMS)
    for r in screen:
        assert r['stats'] == score(dev, r['obs'])
    idx = choose([r['stats'] for r in screen])
    assert lock['choice'] == idx and lock['dev_arms']['visible'] == screen[idx]
    assert lock['verdict'] == check_arms(dev, lock['dev_arms'])
    assert bool(data['test']) == eligible(screen[idx]['stats'])
    result = check_arms(bank[exp]['test'], data['test']) if data['test'] else 'dev_visible_gate'
    assert result == data['verdict']
    if path.parent.parent.name in ('working', 'fails'):
        assert (result == 'pass') == (path.parent.parent.name == 'working')
    print(path.parent.name, exp, result)
    return c['split']['panels']


if __name__ == '__main__':
    assert __debug__
    paths = list(map(Path, sys.argv[1:])) or sorted(ROOT.glob('*/cube_*/result.json'))
    seen = set()
    assert len({digest(check(p, seen)) for p in paths}) <= 1