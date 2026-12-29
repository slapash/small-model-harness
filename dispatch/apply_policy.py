"""Single read-only decision from an untrusted proposal + caller-owned inventory."""
import json,re,sys
from loop import dispatch


def unique(pairs):
    result=dict(pairs)
    if len(pairs)!=len(result):raise ValueError('duplicate field')
    return result


def apply(text):
    rejected={'status':'abstain','cause':'invalid input'}
    try:
        if len(text)>65536:return rejected
        data=json.loads(text,object_pairs_hook=unique)
        if not isinstance(data,dict) or data.keys()!={'proposal','catalog','stock','quantity','reserve'}:return rejected
        p=data['proposal']; names=data['catalog']; inventory=data['stock']
        if not isinstance(p,dict) or p.keys()!={'raw','reason'} or not isinstance(p['raw'],str):return rejected
        if not isinstance(names,list) or not names or not isinstance(inventory,dict):return rejected
        if not all(isinstance(n,str) and re.fullmatch('[a-zA-Z0-9_]{1,48}',n) for n in names):return rejected
        if len(set(names))!=len(names):return rejected
        return dispatch(p,names,inventory,data['quantity'],data['reserve'])
    except (ValueError,RecursionError):return rejected

if __name__=='__main__':
    verdict=apply(sys.stdin.buffer.read(65537))
    print(json.dumps(verdict))
    sys.exit(0 if verdict['status']=='ok' else 2)
