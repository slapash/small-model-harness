"""Replay all recorded first proposals through the read-only command line, with no references sent."""
import json,subprocess,sys
from bench import CASES
from recheck import load


def verify():
    checked=abstained=0
    for m in ('lfm3','lfm2','qwen4'):
        for row in load(f'dispatch-{m}.jsonl'):
            case,=[c for c in CASES if c['id']==row['id']]
            check,=[v for v in load('policy.jsonl') if (v['model'],v['arm'],v['id'])==(m,row['arm'],row['id'])]
            for inventory,expected in zip(case['worlds'],check['outputs'],strict=True):
                payload=dict(proposal={k:row['first'][k] for k in ('raw','reason')},catalog=list(case['catalog']),stock=inventory,quantity=case['qty'],reserve=case['reserve'])
                result=subprocess.run([sys.executable,'-B','apply_policy.py'],input=json.dumps(payload),text=True,capture_output=True,timeout=5)
                assert result.returncode==(0 if expected['status']=='ok' else 2) and json.loads(result.stdout)==expected
                checked+=1; abstained+=result.returncode==2
    assert checked==2*len(CASES)*2*3
    print(json.dumps(dict(checked=checked,abstained=abstained)))
if __name__=='__main__':verify()
