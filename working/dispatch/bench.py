"""Paired local dispatch simulator. Never execute arbitrary model text."""
from control import clean

def case(i,items,request,target,qty,reserve,stock):
    return dict(id=i,catalog=dict(items),request=request,target=target,qty=qty,reserve=reserve,worlds=[dict(zip(dict(items),w,strict=True)) for w in stock])

CASES=[
 case('c1',[('pine','large blue gloves'),('lake','large red gloves'),('drum','small blue gloves')],'Send the larger gloves in the color of the sky.','pine',7,2,[(9,13,6),(8,13,6)]),
 case('c2',[('elm','battery desk lamp'),('arch','mains wall lamp'),('reef','battery wall lamp')],'We need a lamp mounted on the wall where there is no outlet.','reef',12,1,[(8,19,12),(8,19,16)]),
 case('c3',[('bird','canvas bag with zip'),('kite','cotton bag with zip'),('vine','cotton bag with drawstring')],'Choose cotton, not canvas. It should zip shut.','kite',4,3,[(5,5,8),(5,7,8)]),
 case('c4',[('hill','book in Spanish, print'),('bay','book in French, print'),('glen','book in French, audio')],'The customer reads French and wants a paper copy rather than a recording.','bay',6,4,[(7,12,4),(7,9,4)]),
 case('c5',[('moss','sterile single-use kit'),('snow','sterile reusable kit'),('oak','nonsterile single-use kit')],'Pick the sterile kit that must be thrown away after one use.','moss',15,2,[(14,9,20),(17,9,20)]),
 case('c6',[('rock','wired mouse for right hand'),('dune','wireless mouse for left hand'),('fern','wired mouse for left hand')],'Find a mouse for a left-handed user who wants a cable.','fern',8,1,[(3,14,11),(3,14,7)])]

def first(c):
    opts=['check('+k+')' for k in c['catalog']]
    listing='; '.join(k+': '+v for k,v in c['catalog'].items())
    return (f"Catalog: {listing}.\nOrder: {c['request']}\nSelect the matching item for a stock check. Reply ONLY with one exact call from: "+' | '.join(opts),opts)

def evidence(c,key,world):return c['worlds'][world][key]

def follow(c,key,in_stock):
    opts=['release()','hold()']
    return (f"Stock check for {key}: {in_stock} units on hand. The order needs {c['qty']} units. Keep at least {c['reserve']} units in reserve after shipment. Release if there is enough including the reserve; otherwise hold. Reply ONLY with one exact call from: "+' | '.join(opts),opts)

def bound(c,in_stock):return 'release()' if in_stock-c['qty']>=c['reserve'] else 'hold()'

def read(r,opts):return clean(r['raw'],r['reason'],opts)

def execute(c,propose):
    p,opts=first(c); r=propose(p,opts); action=read(r,opts)
    data={'id':c['id'],'first':r,'next':[]}
    if action:
        key=action[6:-1]
        for world in (0,1):
            n=evidence(c,key,world)
            data['next'].append(dict(key=key,stock=n,decision=propose(*follow(c,key,n))))
    return data

def grade(c,row):
    assert row['id']==c['id']
    action=read(row['first'],first(c)[1]); valid=action is not None
    route=action=='check('+c['target']+')'
    assert len(row['next'])==(2 if valid else 0)
    good=[]; nvalid=0
    for j,packet in enumerate(row['next']):
        key=action[6:-1]; n=evidence(c,key,j)
        assert packet['key']==key and packet['stock']==n
        response=read(packet['decision'],follow(c,key,n)[1]);nvalid+=int(response is not None)
        good.append(route and response==bound(c,n))
    return dict(valid=valid,route=route,final_valid=nvalid,verified=sum(good),both=len(good)==2 and all(good),with_exact_policy=2*int(route))

def summarize(rows):
    if len(rows)!=len(CASES) or {r['id'] for r in rows}!={c['id'] for c in CASES}:raise ValueError('incomplete/duplicate groups')
    grades=[grade(c,next(r for r in rows if r['id']==c['id'])) for c in CASES]
    calls=[x for row in rows for x in [row['first']]+[p['decision'] for p in row['next']]]
    return dict(groups=len(rows),worlds=2*len(rows),**{k:sum(g[k] for g in grades) for k in grades[0]},calls=len(calls),length=sum(r['reason']=='length' for r in calls),tokens=sum(r['tokens'] for r in calls),seconds=round(sum(r['seconds'] for r in calls),3))
