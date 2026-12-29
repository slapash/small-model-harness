"""Descriptive, post-hoc comparisons on the saved development traces; no model calls."""
import json,re,sys
from pathlib import Path
from bench import CASES, bound, grade, read, follow, first
from loop import dispatch, registry, stock_policy
from recheck import load


def overlap(request,catalog):
    words=lambda text:set(re.findall('[a-z]+',text.lower()))
    q=words(request)
    return max(catalog,key=lambda key:len(q & words(catalog[key])))


def registry_trial(pred,names):
    calls=[]; worlds=[]
    for n in (7,6):
        def lookup(key):
            calls.append(key)
            return n
        worlds.append(registry(pred,names,lookup,lambda k,x:stock_policy(x,5,2)))
    return {'calls':len(calls),'worlds':worlds}


def sensitivity(actual,expected):
    actions={'release()','hold()'}
    n=miss=unsafe=flips=declined=0
    for a,e in zip(actual,expected,strict=True):
        if len(e)!=2 or set(e)!=actions:raise ValueError('not opposite worlds')
        n+=1;flips+=set(a)==actions
        for x,y in zip(a,e,strict=True):
            declined+=x not in actions
            miss+=y=='release()' and x!=y
            unsafe+=x=='release()' and y!=x
    return dict(matched_pairs=n,legal_flips=flips,missed_release=miss,unsafe_release=unsafe,declined=declined)


def control_cases(selector):
    correct=[]; routes=[]
    for c in CASES:
        key=selector(c['request'],c['catalog'])
        actions=[dispatch({'raw':f'check({key})','reason':'stop'},c['catalog'],world,c['qty'],c['reserve']) for world in c['worlds']]
        pair=all(a.get('key')==c['target'] and a.get('decision')==bound(c,w[c['target']]) for a,w in zip(actions,c['worlds'],strict=True))
        correct.append(pair);routes.append(dict(id=c['id'],key=key,both=pair))
    return dict(n=len(correct),both=sum(correct),routes=routes)


def analyze():
    headers={};stats={};user={}
    for m in ('lfm3','lfm2','qwen4'):
        rows=load('dispatch-'+m+'.jsonl'); assert len(rows)==2*len(CASES)
        systems={p['system_sha'] for r in rows for p in [r['first']]+[t['decision'] for t in r['next']]}
        assert len(systems)==1;headers[m]=systems.pop();stats[m]={}
        for arm in ('stock','guard'):
            actual=[];expected=[];missed=[]
            for c in CASES:
                r,=[r for r in rows if r['id']==c['id'] and r['arm']==arm]
                assert r['first']['prompt']==user.setdefault(c['id'],first(c)[0])
                if not grade(c,r)['route']:
                    missed.append(c['id']);continue
                actual.append([read(x['decision'],follow(c,x['key'],x['stock'])[1]) for x in r['next']])
                expected.append([bound(c,w[c['target']]) for w in c['worlds']])
            stats[m][arm]=dict(missed_routing=missed,**sensitivity(actual,expected))
    return dict(system_sha=headers,distinct_systems=len(set(headers.values())),common_first_prompts=len(user),
                correct_routes_only=stats,posthoc=dict(first=control_cases(lambda q,c:next(iter(c))),overlap=control_cases(overlap)))

if __name__=='__main__':
    metrics=analyze(); out=Path('diagnostics.json'); text=json.dumps(metrics,indent=2)+'\n'
    if '--save' in sys.argv:out.write_text(text)
    else:assert json.loads(out.read_text())==metrics
    print(text,end='')
