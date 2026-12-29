"""Budget and legal-output test. Public development groups only. Stdlib."""
import json, re
from itertools import product
ARMS={'free32':32,'free96':96,'legal32':32}
IDS=[f'pilot-{i:02}-{j:03b}' for i in (8,9) for j in range(8)]

def grammar(choices):
    choices=list(choices)
    if not choices or not all(re.fullmatch(r'[A-Za-z0-9_(), -]{1,80}',x) for x in choices): raise ValueError('empty or unsafe')
    return 'root ::= '+' | '.join(map(json.dumps,choices))+'\n'

def options(text):
    m=re.fullmatch('Key -> module: ([a-z]+) -> ([a-z]+); ([a-z]+) -> ([a-z]+)\\.',text.splitlines()[0])
    if not m or len(set(m.groups()))!=4:raise ValueError('bad table')
    return [f'{op}({n})' for op,n in product(('dependents','dependencies'),sorted(m.groups()))]

def clean(raw,reason,choices):
    value=(raw or '').strip()
    if reason=='stop' and value in choices:return value

def score(rows):
    if len(rows)!=len(IDS)*len(ARMS) or set((r['arm'],r['id']) for r in rows)!=set(product(ARMS,IDS)):raise ValueError('incomplete run')
    result={}
    for arm in ARMS:
        rr=[r for r in rows if r['arm']==arm];p={r['id']:clean(r['raw'],r['reason'],options(r['prompt'])) for r in rr}
        ok={r['id']:p[r['id']]==r['gold'] for r in rr}
        pairs={k:sum(ok[i] and ok[i[:-3]+f'{int(i[-3:],2)^bit:03b}'] for i in IDS if not int(i[-3:],2)&bit) for k,bit in zip(['key','map','goal'],[4,2,1])}
        result[arm]=dict(n=len(rr),legal=sum(x is not None for x in p.values()),correct=sum(ok.values()),length=sum(r['reason']=='length' for r in rr),pairs_of_8=pairs,tokens=sum(r['usage']['completion_tokens'] for r in rr),seconds=round(sum(r['seconds'] for r in rr),2))
    return result
