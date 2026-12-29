"""Read only the frozen math trial. Run without arguments. No inference."""
from pathlib import Path
import sys, json, re, hashlib, math, statistics
from collections import Counter
base=run=Path(__file__).resolve().parent
def sha(x): return hashlib.sha256(x).hexdigest()
def load(p):return json.loads(p.read_text())
digests=dict(re.findall(r'\| `([^`]+)` \| `([a-f0-9]{64})` \|',(base/'PROTOCOL.md').read_text()))
assert len(digests)==8
del digests['run_b3.py']  # Live runner not part of this replay release.
for fname,val in digests.items():assert sha((base/fname).read_bytes())==val,fname
from dataset import build_arm_prefix, NEUTRAL_REVIEW_TEMPLATE, cheap_text_number_rule
qs=load(base/'questions.json'); keys=load(base/'keys.json'); donors=load(base/'donors.json')
def up(x,y):return (x+y-1)//y
expected=[(up(x,y),x//y) for x,y in [(4*100,65),(3*1000,420),(5*1000,750),(3*60,35)]]+[(n*(v-r),n*v-r) for n,v,r in [(6,15,2),(7,24,3),(8,30,4),(4,22,3)]]+ [((40-12)*2,40*2-12),((24+10)*3,24*3+10),((50-14)*2//10,(50*2-14)//10),(up((36+12)//2,7),up(36//2+12,7))]
gold={f'P{i:02d}_w{w}':n for i,ns in enumerate(expected,1) for w,n in enumerate(ns)}
assert {k:v['answer'] for k,v in keys.items()}==gold,[(k,v,keys[k]['answer']) for k,v in gold.items() if v!=keys[k]['answer']]
assert all(a!=b for a,b in expected)
assert len(qs)==len(set(q['question'] for q in qs))==24 and set(gold)=={q['case_id'] for q in qs}
assert [d['answer'] for d in donors]==[up(300,40),5*(14-2),18*2-6,2000//350]
assert [d['bad_answer'] for d in donors]==[300//40,5*14-2,(18-6)*2,None]
for d in donors:
    for k in ['clean_solution','repair_solution']:assert d[k].strip().endswith('FINAL: '+str(d['answer']))
normalize=lambda x: re.sub('[^a-z]+',' ',x.lower()).strip()
assert not {normalize(q['question']) for q in qs} & {normalize(d['question']) for d in donors}
nums=lambda qs:set(re.findall(r'\d+', ' '.join(q['question'] for q in qs)))
def pairs(ok):return {f'P{i:02d}' for i in range(1,13) if all(f'P{i:02d}_w{w}' in ok for w in [0,1])}
rule={q['case_id'] for q in qs if cheap_text_number_rule(q['question'])==gold[q['case_id']]}
facts={'hashes_checked':len(digests),'checked_questions':len(gold),'donors':len(donors),'shared_numerals':sorted(nums(qs)&nums(donors)),'rule':[len(rule),len(pairs(rule))],'constant_max':max(Counter(gold.values()).values())}
if '--inputs' in sys.argv:print(json.dumps(facts));sys.exit()
manifest=load(run/'manifest.json');rawpath=run/'raw.jsonl'
assert sha(rawpath.read_bytes())==manifest['raw_jsonl_sha256']
for k,v in manifest['frozen_file_hashes'].items():assert digests[k]==v,k
assert manifest['bcd_token_diff_pct']<=10 and manifest['decoding']['max_tokens']==160
rows=[json.loads(l) for l in rawpath.read_text().splitlines()]
assert [r['request_order'] for r in rows]==list(range(1,124))
assert [r['is_smoke'] for r in rows]==[True]*3+[False]*120
arms='ABCDE'; raw={(r['arm'],r['case_id']):r for r in rows[3:]}
assert list(raw)==[(a,q['case_id']) for a in arms for q in qs]
valid={a:set() for a in arms}; ok={a:set() for a in arms}; results={}
for a in arms:
    for q in qs:
        cid=q['case_id'];r=raw[a,cid]
        assert all(r[k]==q[k]==keys[cid][k] for k in ('pair_id','world','family'))
        prompt=(build_arm_prefix(a,donors)+q['question'] if a!='E' else NEUTRAL_REVIEW_TEMPLATE.format(question=q['question'],prev_response=raw['A',cid]['raw_response']))
        assert r['prompt']==prompt and r['prompt_sha256']==sha(prompt.encode())[:16]
        assert 0<r['completion_tokens']<=160 and r['prompt_tokens']>0 and 0<r['latency_ms']<math.inf
        lines=[s.strip() for s in r['raw_response'].splitlines() if s.strip()]
        if r['finish_reason']!='stop' or sum(bool(re.match(r'(?i)^FINAL\s*:',s)) for s in lines)!=1:continue
        m=re.fullmatch(r'FINAL:\s*(-?\d+)',lines[-1]);
        if not m: continue
        valid[a].add(cid)
        if int(m[1])==gold[cid]:ok[a].add(cid)
    calls='AE' if a=='E' else a
    lat=[sum(raw[t,k]['latency_ms'] for t in calls)/1000 for k in gold]
    toks=sum(raw[t,k]['prompt_tokens']+raw[t,k]['completion_tokens'] for t in calls for k in gold)
    passed=pairs(ok[a]);hits=len(ok[a]);nq=len(gold)
    results[a]={'correct':hits,'both':len(passed),'pair_ids':sorted(passed),'valid':len(valid[a]),'correct_families':dict(Counter(q['family'] for q in qs if q['case_id'] in ok[a])),'stops':dict(Counter(raw[a,k]['finish_reason'] for k in gold)),'heldout_pairs':len(passed&{'P11','P12'}),'latency_s_total':round(sum(lat),3),'median_s':round(statistics.median(lat),3),'tokens_total':toks,'s_per_correct':round(sum(lat)/hits,3) if hits else None,'tokens_per_correct':round(toks/hits,1) if hits else None}
A,B,C,D,E=[ok[a] for a in arms];pa,pb,pc,pd,pe=map(pairs,[A,B,C,D,E]); recovered=E-A
facts.update(raw_sha256=sha(rawpath.read_bytes()),measured=len(raw),smoke=len(rows)-len(raw),arms=results,review_fixes=sorted(recovered),review_losses=sorted(A-E),C_conversions=sorted(recovered&C),C_losses=sorted(A-C),C_wins=sorted(C-A),B_wins=sorted(B-A),B_losses=sorted(A-B),review_pair_fixes=sorted(pe-pa),C_pair_conversions=sorted((pe-pa)&pc),gate=bool(len(pc)>=max(len(pa)+2,len(pb)+2,len(pd)+1,len(pe)) and recovered&C))
print(json.dumps(facts,indent=2))
