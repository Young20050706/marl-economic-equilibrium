"""Price lessons labeled by actual buyer payouts and cash receipts on paired paths."""
import numpy as np
from market_factorial.long_cases import BIDS,Lesson
from market_factorial.long_market import Market


def scene(cfg,name,ids,seed,adjustment):
    m=Market(cfg,len(ids))
    k,n,L=m.k,m.n,m.layout
    is_core=name.startswith("核心")
    slack="压价" in name
    rngs=[np.random.default_rng(np.random.SeedSequence([seed,int(i),411+int(is_core)])) for i in ids]
    row=np.arange(n)
    customers=np.flatnonzero(m.present[:k])
    customer=np.array([customers[r.integers(len(customers))] for r in rngs])
    intermediary=np.array([r.integers(2*k) for r in rngs])
    source=np.array([r.integers(k) for r in rngs])
    qty=np.array([r.uniform(.78,1.04) for r in rngs])
    reference=(5.80 if is_core else 2.)+np.array([r.uniform(-.025,.025) for r in rngs])
    # Store ordinary visible public reports and the buyer's own past bilateral quote.
    m.cash[:]+=12
    m.age[:]=4
    m.prices[:]=24.
    m.stock[row,customer,1-intermediary//k]=qty
    if is_core:
        m.stock[row,k+intermediary,0]=qty
        m.stock[row,k+intermediary,1]=qty if slack else 0.
    else:
        m.stock[row,3*k+source,0]=qty if slack else 0.
    parts_q=np.zeros((n,k,2*k))
    parts_p=np.full_like(parts_q,8.)
    raw_q=np.zeros((n,2*k,k))
    raw_p=np.full_like(raw_q,4.)
    parts_q[row,customer,intermediary]=qty
    stage="core" if is_core else "middle"
    buyer=customer if is_core else intermediary
    seller=intermediary if is_core else source
    if is_core:
        parts_p[row,customer,intermediary]=reference+adjustment
        edge=customer*(2*k)+intermediary
    else:
        parts_p[row,customer,intermediary]=9.
        raw_q[row,intermediary,source]=qty
        raw_p[row,intermediary,source]=reference+adjustment
        edge=L.block+intermediary*k+source
    m.history[:,:, :,1]=np.repeat([8.,4.],L.block)
    m.history[row,:,edge,0]=qty[:,None]
    m.history[row,:,edge,1]=reference[:,None]
    m.history[row,:,edge,5]=qty[:,None]
    def contracts(q,p):
        return q,p,np.ones_like(q),np.zeros_like(q,int)
    fix=dict(parts=contracts(parts_q,parts_p),raw=contracts(raw_q,raw_p),no_bank=True,no_draw=True,
             no_build=True,assembly=1.)
    # For the middle buyer its downstream sale is contracted in all three arms.
    m.mask_fixture()
    return m,fix,dict(stage=stage,buyer=buyer,seller=seller,firm=buyer+(0 if is_core else k),
                      edge=edge,reference=reference,qty=qty)


def cases(cfg,name,ids,seed):
    values=[]
    first=None
    for change in (-.25,0.,.25):
        market,fix,target=scene(cfg,name,ids,seed,change)
        row=np.arange(market.n)
        own=target["firm"]
        pv=np.zeros((market.n,2))
        lesson=Lesson(fix)
        for day in range(4):
            if day:
                lesson=Lesson(dict(no_orders=True,no_draw=True,no_bank=True,no_build=True,assembly=0.))
                lesson.needs_obs=False
            _,_,f=market.step(lesson,np.full(market.n,24.))
            pv+=cfg["training"]["discount"]**day*np.column_stack((f["payout"][row,own],f["ocf_after_interest"][row,own]))
            if day==0:
                units=f["delivered"][row,target["edge"]].copy()
                paid=f["cash_on_delivery"][row,target["edge"]].copy()
                if change==0:
                    first=(lesson.data,target)
        values.append(np.column_stack((pv,units,paid)))
    arms=np.stack(values,axis=1)
    best=np.argmax(arms[:,:,:2],axis=1)
    gap=np.sort(arms[:,:,:2],axis=1)
    valid=(best[:,0]==best[:,1])&(best[:,0]!=1)&np.all(gap[:,-1]-gap[:,-2]>1e-7,axis=1)
    data,target=first
    stage=target["stage"]
    for s,(obs,a,mask,t,possible) in data.items():
        mask.fill(False)
    obs,a,mask,t,possible=data[stage]
    k=cfg["copies"]
    cols=(0 if stage=="core" else 2*k)+5*target["seller"]+1
    index=(target["buyer"],np.arange(len(ids)),cols)
    price_cap=16. if stage=="core" else 8.
    a[index]=(target["reference"]+.25*(best[:,0]-1))/price_cap
    mask[index]=valid&possible[index]
    return data,dict(arms=arms,best=best,valid=valid,target=target)
