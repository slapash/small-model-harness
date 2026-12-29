"""Read-only, dependency-injected policy loop. No reference outcomes admitted here."""
from control import clean

def resolve(proposal,actions,lookup,integrate):
    action=clean(proposal.get('raw'),proposal.get('reason'),actions)
    if action is None:return {'status':'abstain','cause':'invalid proposal'}
    key=actions[action]
    try:
        evidence=lookup(key)
        if evidence is None:raise ValueError('missing evidence')
        decision=integrate(key,evidence)
        if decision is None:raise ValueError('invalid conclusion')
    except (KeyError,ValueError,TimeoutError):
        return {'status':'abstain','cause':'unavailable evidence or decision','key':key}
    return dict(status='ok',action=action,key=key,evidence=evidence,decision=decision)

def stock_policy(on_hand,quantity,reserve):
    if not all(type(x)==int and x>=0 for x in (on_hand,quantity,reserve)) or not quantity:raise ValueError('bad counts')
    return 'release()' if on_hand>=quantity+reserve else 'hold()'

def dispatch(proposal,catalog,inventory,quantity,reserve):
    actions={f'check({key})':key for key in catalog}
    return resolve(proposal,actions,inventory.__getitem__,lambda k,n:stock_policy(n,quantity,reserve))

def registry(pred,names,lookup,integrate):
    if pred in ('NONE','CLARIFY'):return dict(status='terminal',decision=pred)
    return resolve(dict(raw=pred,reason='stop'),{f'lookup({n})':n for n in names},lookup,integrate)
