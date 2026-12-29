"""Rescore saved first-proposal traces; run independent deterministic policy on selected item."""
import hashlib,json,sys
from pathlib import Path
from bench import CASES,first,follow,summarize,grade
from control import score,grammar,options,ARMS
from loop import dispatch

def load(p):return list(map(json.loads,Path(p).read_text().splitlines()))

def check_model(model):
    data=load(f'dispatch-{model}.jsonl'); assert len(data)==2*len(CASES)
    results={};policies=[]; hashes={}
    for arm in ('stock','guard'):
        rows=[r for r in data if r['arm']==arm];result=summarize(rows);results[arm]=result
        denied=altered=measured=right=both=delivered_ok=0; total=0;maxt=0
        for c in CASES:
            r=next(r for r in rows if r['id']==c['id']);assert r['model']=='b2-'+model
            entries=[(r['first'],first(c))]+[(z['decision'],follow(c,z['key'],z['stock'])) for z in r['next']]
            for p,(text,opts) in entries:
                w=p['wire'];assert p['prompt']==text and w['temperature']==0 and w['seed']==17 and w['max_tokens']==32 and not w.get('tools')
                assert w.get('grammar')==(grammar(opts) if arm=='guard' else None)
                assert p['tokens']==p['usage']['completion_tokens']<=32
                maxt=max(maxt,p['usage']['total_tokens']);assert maxt<8192
                assert hashes.setdefault(text,p['messages_sha'])==p['messages_sha'],(model,c['id'],arm)
                denied+=p['extra_requests_blocked']; altered+=int(p['raw']!=p['delivered']); total+=1
                if p['reason']=='stop' and p['raw'].strip() in opts:assert (p['delivered'] or '').strip()==p['raw'].strip()
            # Fork the actual proposed action into two worlds, no use of target when generating decisions.
            outs=[dispatch(r['first'],c['catalog'],inv,c['qty'],c['reserve']) for inv in c['worlds']]
            expected=['release()' if w[c['target']]-c['reserve']>=c['qty'] else 'hold()' for w in c['worlds']]
            assert set(expected)=={'release()','hold()'}
            correct=[o.get('key')==c['target'] and o.get('decision')==y for o,y in zip(outs,expected)]
            right+=sum(correct);both+=all(correct);policies.append(dict(model=model,id=c['id'],arm=arm,outputs=outs,correct=correct))
        assert right==result.pop('with_exact_policy') and right==2*both
        result.update(extra_requests_blocked=denied,delivery_changed=altered,max_context=maxt,policy_correct=right,policy_both=both,policy_model_tokens=sum(r['first']['tokens'] for r in rows))
    return results,policies

def main():
    bridge=load('control.jsonl');assert hashlib.sha256(Path('pilot.jsonl').read_bytes()).hexdigest()=='cf2afe430fcde65297ef73eb43645dfb822ecbfdec4d80a2c0fc2dbff7c3546a'
    pilot={r['case_id']:r for r in load('pilot.jsonl')}
    for r in bridge:
        c=pilot[r['id']];assert r['prompt']==c['prompt_text'] and r['gold']==c['gold_call'] and r['model']=='b2-lfm3'
        assert r['usage']['completion_tokens']<=ARMS[r['arm']] and r['grammar']==(grammar(options(r['prompt'])) if r['arm']=='legal32' else None)
    metrics={'bridge':score(bridge),'dispatch':{}};policies=[]
    for m in ('lfm3','lfm2','qwen4'):
        metrics['dispatch'][m],pairs=check_model(m);policies.extend(pairs)
    print(json.dumps(metrics,indent=2))
    if '--save' in sys.argv:
        Path('metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');Path('policy.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in policies))
    else:
        assert metrics==json.loads(Path('metrics.json').read_text()) and policies==load('policy.jsonl')
if __name__=='__main__':main()
