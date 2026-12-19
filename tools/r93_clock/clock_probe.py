"""R93 offline probes only. No model registration, rollout or update entry point."""
from types import SimpleNamespace
import torch
import arena
import yesno_policy as yn


def exposure(vector, deck_count):
    """Only public information available at the cost prompt."""
    v = yn.validate(vector)
    if type(deck_count) is not int or deck_count < 0:
        raise ValueError("deck count")
    if not v[9]:
        return "other"
    if v[4:6] == (3, 6):
        return "direct"
    if v[13] and v[4:6] == (3, 5) and deck_count == 1:
        return "conditional"
    return "unflagged"


def check(ok):
    if not ok:
        raise ValueError("incomplete refresh chain")


def selection_exposure(tag, request, deck_count):
    """At search time use only the presented legal request, never the hidden top."""
    if tag != 'conditional':
        return 'not_applicable'
    if request is None:
        return 'no_request'
    check(request['t']=='choose' and request['meta']=='SearchDeck'
          and type(deck_count) is int and deck_count==1
          and len(request['uids'])==1 and request['amt']==1 and type(request['opt']) is bool)
    return 'take_or_skip' if request['opt'] else 'mandatory'


def outcome(rec, row, tx):
    """Verify only the observed one-stock, one-clock optional search contract."""
    v = yn.reconstruct(row, {tx['id']: tx})
    check(list(v) == row['yesno_v1'] and exposure(v, len(tx['before']['deck'])) == 'conditional')
    check(v[6] == 1 and row['receipt'] is True and row['episode'] == tx['episode']
          and row['parent'] == tx['id'] and row['source']=='model' and row['t']=='yesno')
    seat = row['seat']
    qs, moves = tx['requests'], tx['moves']
    for q in qs:
        r = rec['rows'][q['seq']]
        check(q['episode']==r['episode']==row['episode'] and q['tx']==r['parent']==tx['id']
              and q['seat']==r['seat']==seat and r['receipt'] is True and q['answer']==r['answer'])
    check(qs[0]['answer'] is row['answer'] and type(row['answer']) is bool
          and tx['paid']==[row['answer']])
    if not row['answer']:
        check(len(qs)==1 and not moves and tx['returned'] is True)
        return 'decline'
    check(len(qs) in (2,3) and qs[1]['pc']==0 and qs[1]['t']=='choose')
    pay=qs[1]
    check(len(pay['answer'])==1 and type(pay['answer'][0]) is int
          and 0<=pay['answer'][0]<len(pay['uids']))
    check(len(moves)>=2 and moves[0][1:]==['stock','wr']
          and moves[1]==[pay['uids'][pay['answer'][0]],'wr','clock'])
    check(tx['cmd_windows']==[dict(pc=0,start=0,end=2),dict(pc=2,start=2,end=len(moves))])
    deck=tx['before']['deck']
    if len(qs)==2:
        check(len(moves)==2 and tx['after']['deck']==deck and tx['returned'] is True)
        return 'no_selection_request'
    q=qs[2]
    w=rec['rows'][q['seq']]
    check(selection_exposure('conditional',w['choose_request'],len(deck))=='take_or_skip')
    check(q['pc']==2 and q['meta']=='SearchDeck' and q['opt'] is True and q['uids']==deck
          and w['source']=='model' and w['choose_request']['uids']==deck
          and w['choose_request']['opt'] is True and w['mask']==[True,True]
          and [a[0] for a in w['menu']]==['choose','skip'] and w['menu'][0][6]==deck[0]
          and w['selected']==w['menu'][w['index']])
    if q['answer']==[]:
        check(w['index']==1 and len(moves)==2 and tx['after']['deck']==deck and tx['returned'] is True)
        return 'skip'
    check(w['index']==0 and q['answer']==[0] and moves[2]==[deck[0],'deck','hand'])
    penalty=next((i for i,m in enumerate(moves) if m[1:]==['deck','clock']),-1)
    check(penalty>3 and penalty+1<len(moves) and deck[0] in tx['after']['hand'])
    refill=moves[3:penalty]
    check(all(m[1:]==[None,'deck'] for m in refill) and moves[penalty][0] in [m[0] for m in refill])
    check(moves[penalty+1][1:]==['clock','level'] and moves[penalty+1][0] in tx['after']['level']
          and moves[penalty+1][0] not in tx['before']['level']
          and len(tx['after']['level'])==4 and tx['returned'] is False and rec['winner']==3-seat)
    return 'refresh_loss'


def isolated_logp(model, base, states, candidates, ids, cats, mask, vectors, *, deck_counts=None):
    """Zero-mix diagnostic. Freeze only the shared baseline on clock searches."""
    if model.yesno_mode != 'learned_v1' or base.yesno_mode != 'learned_v1':
        raise ValueError('requires learned_v1')
    live=model.policy_distribution(states,candidates,ids,categories=cats,mask=mask,yesno_v1=vectors)[0]
    a,b=(arena.CATEGORY_INDEX['yesno_'+k] for k in ('accept','decline'))
    use=(vectors[:,0]==1)&(vectors[:,9]==1)&(vectors[:,13]==1)
    # None is the original, unrestricted diagnostic arm. Both are offline only.
    if deck_counts is not None:
        check(len(deck_counts)==len(vectors) and torch.equal(vectors,vectors.long().float()))
        eligible=[exposure(v,n)=='unflagged' for v,n in zip(vectors.long().tolist(),deck_counts)]
        use=use & use.new_tensor(eligible)
    with torch.no_grad():
        logits=base.category_head(base.state_encoder(states))
    head=SimpleNamespace(bias=base.category_head.bias.detach(),
                         yesno_learned_v1=model.category_head.yesno_learned_v1)
    logits=yn.adjust(head,'learned_v1',logits,cats,mask,vectors,a,b)
    # Exactly one action per legal category, so within-category scores cancel.
    ref=arena.hierarchical_log_probs(logits,torch.zeros_like(live),cats,mask)[0]
    return torch.where(use[:,None],ref,live)
