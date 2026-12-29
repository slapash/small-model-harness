"""No inference. Score groups from saved predictions before admitting any feedback."""
import argparse, json
from collections import defaultdict
from pathlib import Path
from diagnostics import registry_trial
from recheck import load


def evaluate(rows,field,n):
    groups=defaultdict(list)
    for r in rows:groups[r['group_id']].append(r)
    if len(rows)!=5*n or len({r['case_id'] for r in rows})!=5*n or len(groups)!=n or n<1:
        raise ValueError('incomplete or duplicate evaluation')
    triples=pairs=complete=spurious=all_exact=0
    for group in groups.values():
        ys=[r['gold'] for r in group]
        if (len(ys)!=5 or len(set(ys))!=5 or not {'CLARIFY','NONE'}.issubset(ys)
                or sum(y.startswith('lookup(') for y in ys)!=1 or sum(y.startswith('reach(') for y in ys)!=2):
            raise ValueError('not one status triple and one reach pair')
        ok=[r[field]==r['gold'] for r in group]
        a,b=([s for y,s in zip(ys,ok) if y.startswith('reach(')==reach] for reach in (False,True))
        all_exact+=sum(ok);triples+=all(a);pairs+=all(b);complete+=all(ok)
        spurious+=sum(r['gold'] in ('NONE','CLARIFY') and str(r[field]).startswith(('reach(','lookup(')) for r in group)
    return dict(n=n,exact=all_exact,triples=triples,reach_pairs=pairs,all_five=complete,spurious_calls=spurious)


def adjudicate(replay,fresh,shuffle):
    original=evaluate(replay,'pred',4); x=evaluate(fresh,'pred',16); s=evaluate(fresh,shuffle,16)
    checks=dict(replay=original['all_five']>=3,registry=x['triples']>=12,above_shuffled=x['triples']>s['triples'],no_spurious=x['spurious_calls']==0)
    return {'pass':all(checks.values()),'checks':checks,'replay':original,'fresh':x,'shuffled':s}


def wiring(rows):
    traces=[];both=spurious=calls=0
    for r in rows:
        if r['gold'].startswith('reach('):continue
        v=registry_trial(r['pred'],r['candidates'])
        if r['gold'] in ('NONE','CLARIFY'):spurious+=v['calls']>0
        elif r['gold']==r['pred'] and [o.get('decision') for o in v['worlds']]==['release()','hold()']:both+=1
        calls+=v['calls'];traces.append(dict(case_id=r['case_id'],proposal=r['pred'],**v))
    return dict(simulated_calls=calls,correct_lookups_both=both,spurious_lookups=spurious,traces=traces)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('predictions');p.add_argument('--shuffle',required=True)
    p.add_argument('--baselines',nargs='*',default=[]);p.add_argument('--save',action='store_true');args=p.parse_args()
    rows=load(args.predictions)
    if {r['split'] for r in rows}!={'fresh','replay'}:raise ValueError('unknown or missing split')
    replay,fresh=([r for r in rows if r['split']==s] for s in ('replay','fresh'))
    res=adjudicate(replay,fresh,args.shuffle)
    res['baselines']={key:evaluate(fresh,key,16) for key in args.baselines}
    info=wiring(fresh);traces=info.pop('traces');res['wiring']=info
    output=Path('integration.json');trace=Path('registry.jsonl')
    if args.save:
        output.write_text(json.dumps(res,indent=2)+'\n');trace.write_text(''.join(json.dumps(t)+'\n' for t in traces))
    else:assert res==json.loads(output.read_text()) and traces==load(trace)
    print(json.dumps(res,indent=2))
