"""Read-only audit of B3-T: no model, prediction, generation, tuning or regeneration."""
import hashlib, json, sys, subprocess, tempfile
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

root = Path(__file__).resolve().parent
if not __debug__: raise RuntimeError('Run without -O')
def sha(f): return hashlib.sha256((root/f).read_bytes()).hexdigest()
def load(f): return json.loads((root/f).read_text())
def lines(f): return [json.loads(x) for x in (root/f).read_text().splitlines()]
def index(rows,key='case_token'):
    d={r[key]:r for r in rows}
    assert len(d)==len(rows)
    return d
manifest = load('freeze_manifest.json')
assert sha('freeze_manifest.json')=='8d8335490a354362be23918780a398e3fb067825711f4c427a1da77a3b4e5d75'
assert len(manifest['files'])==manifest['count']==28
for f,h in manifest['files'].items(): assert sha(f)==h, f
sys.path.insert(0,str(root))
from verify_replay import verify_gold
from public import validate_action, render_public_prompt
raw=lines('out/raw.jsonl')
gold=index(lines('data/gold.jsonl'))
pub=index(lines('data/public_inputs.jsonl'))
prompts=index(lines('model_ready/prompts.jsonl'))
assert len(gold)==48 and gold.keys()==pub.keys()==prompts.keys()
assert all(set(x)=={'case_token','prompt_text'} for x in prompts.values())
pairs=defaultdict(list); shared=defaultdict(list)
for t,g in gold.items():
    s=pub[t]['public_state']; assert set(s)=={'request','catalog','events'}
    assert verify_gold(s,g['gold'])[0] and render_public_prompt(s)==prompts[t]['prompt_text']
    pairs[g['pair_id']].append(t)
    shared[json.dumps(s,sort_keys=True)].append(t)
assert len(pairs)==24
for group,ids in pairs.items():
    assert len(ids)==2 and {gold[t]['world'] for t in ids}=={'A','B'}
    assert gold[ids[0]]['gold']!=gold[ids[1]]['gold']
clusters=[{k} for k in pairs]
repeats=[]
for ids in shared.values():
    assert len({json.dumps(gold[t]['gold'],sort_keys=True) for t in ids})==1
    if len(ids)==1: continue
    ps={gold[t]['pair_id'] for t in ids}; repeats.append(sorted(ps))
    merged=set.union(*(c for c in clusters if c&ps))
    clusters=[c for c in clusters if not c&ps]+[merged]
noaction={t for t,g in gold.items() if g['gold']['kind'] in ('NO_CALL','CLARIFY')}
summary={'manifest_verified':len(manifest['files']),'raw_sha256':sha('out/raw.jsonl'),'rows':len(raw),'pairs':len(pairs),'unique_states':len(shared),'unique_prompts':len({r['prompt_text'] for r in prompts.values()}),'shared_between_pairs':repeats,'disjoint_state_components':len(clusters),'state_components_nontrivial':[sorted(c) for c in clusters if len(c)>1],'no_call_or_clarify':len(noaction),'gold_counts':Counter(g['gold']['kind'] for g in gold.values()),'split_overlap':{},'arms':{}}
splits={}
for name,file in [('eval','public_inputs'),('dev','dev_smoke_inputs'),('donor','donors_public')]:
    states=[r['public_state'] for r in lines('data/'+file+'.jsonl')]
    objs=[o for s in states for k in ('records','limits') for o in s['catalog'][k]]
    splits[name]={'ids':{o['id'] for o in objs},'aliases':{a.lower() for o in objs for a in o['aliases']},'requests':{' '.join(s['request']['text'].lower().split()) for s in states},'prompts':{render_public_prompt(s) for s in states}}
for a,b in combinations(splits,2):
    overlap={k:len(splits[a][k]&splits[b][k]) for k in splits[a]};assert not any(overlap.values())
    summary['split_overlap'][a+'-'+b]=overlap
arms=['rule','retrieval_disabled','constant_wait','position_first_tool','B','C','D']
assert len(raw)==len(gold)*len(arms) and set(arms)=={r['predictor'] for r in raw}
records={a:index([r for r in raw if r['predictor']==a]) for a in arms}
with tempfile.TemporaryDirectory(prefix='offline-rescore-') as folder:
    for arm,d in records.items():
        assert d.keys()==gold.keys()
        if arm in ('B','C','D'):
            examples=index(lines('data/index_'+arm+'.jsonl'),'exemplar_id')
            assert len(examples)==24 and set(Counter(e['family'] for e in examples.values()).values())=={2}
        correct=set();accepted=set();final=set();m=Counter()
        for t,r in d.items():
            f=r['first_response']; y=gold[t]['gold']; state=pub[t]['public_state']
            valid=validate_action(state,f)['valid']
            if valid: accepted.add(t)
            if f==y: correct.add(t)
            assert r['revision_triggered']==(not valid)
            if valid: assert r['revised_response'] is None
            else: assert r['revised_response']==records['rule'][t]['first_response']
            if (f if valid else r['revised_response'])==y: final.add(t)
            if arm=='retrieval_disabled': assert f==records['rule'][t]['first_response'] and r['retrieval']['fallback_used']
            bad=f.get('kind')=='__bad_exemplar_kind__'
            if arm in ('B','C','D'):
                e=examples[r['retrieval']['selected_exemplar_id']]
                assert bad==(e['kind'] in ('NO_CALL','WAIT','CLARIFY'))
            m['bad_bindings']+=bad
            is_call=f.get('kind')=='call'
            m['spurious_proposals']+=is_call and t in noaction
            m['accepted_spurious']+=is_call and t in noaction and valid
            if is_call and y['kind']=='call' and y['tool']==f.get('tool'):
                params=next(u['params'] for u in state['catalog']['tools'] if u['name']==y['tool'])
                m['wrong_handle_same_tool']+=any(p['role'] in ('record_id','limit_id') and v!=w for p,v,w in zip(params,f['args'],y['args']))
        assert correct==accepted and final==gold.keys()
        passed={k for k,tokens in pairs.items() if set(tokens)<=correct}
        m.update(first_rows=len(correct),first_pairs=len(passed),repaired=len(final)-len(correct),final_rows=len(final),accepted=len(accepted),unique_first_correct=len({prompts[t]['prompt_text'] for t in correct}))
        scorefile=Path(folder)/f'score_{arm}.json'
        subprocess.run([sys.executable,'-B','score.py','--inputs','data/public_inputs.jsonl','--gold','data/gold.jsonl','--raw','out/raw.jsonl','--predictor',arm,'--out',str(scorefile),'--expected-pairs','24'],cwd=root,check=True,stdout=subprocess.DEVNULL)
        report=json.loads(scorefile.read_text());assert report==load('out/'+scorefile.name)
        assert report['first']['exact_rows']==len(correct) and report['first']['pair_both_correct']==len(passed)
        assert report['final']['pair_both_correct']==24
        rate=len(accepted-correct)/len(accepted) if accepted else None
        assert report['first']['false_accept_rate_among_accepted']==rate
        summary['arms'][arm]={**m,'conditional_false_accept_rate':rate}
assert summary['arms']['rule']['first_pairs']==24
print(json.dumps(summary,indent=2))
