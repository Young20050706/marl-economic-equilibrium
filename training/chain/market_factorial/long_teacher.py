"""Observable-information teacher for the role curriculum. PPO never invokes this policy."""
import numpy as np
from market import PRICE,Q,UPFRONT,TERM,DISCOUNT
from market_factorial.economy import TOL, safe_ratio
from market_factorial.framework_cases import opening_view,ratios

def core_plan(m):
    observed=m.prices>0
    expectation=(2*m.cfg["price_mean"]+m.prices.sum(1))/(2+observed.sum(1))
    price=np.clip(.40*(expectation-m.cost[0]),6.1,10.5)
    cash=m.cash[:,m.layout.core];stock=m.stock[:,m.layout.core]
    target=np.clip((expectation-14)/9.,0,1.25)[:,None]*np.ones_like(cash)
    # A missing component without any supplier limits assembly to existing stocks of that component.
    live=m.trading[:,m.layout.middle].reshape(m.n,2,m.k).any(2)
    for g in range(2):
        target=np.minimum(target,np.where(live[:,g,None],np.inf,stock[:,:,g]))
    cod=np.where(cash>=10.,.62,.45)
    unit=cod*price[:,None]
    target=np.minimum(target,cash/m.cost[0])
    target=np.minimum(target,((cash[:,:,None]+unit[:,:,None]*stock)/(m.cost[0]+unit[:,:,None])).min(2))
    target=np.minimum(target,(cash+unit*stock.sum(2))/(m.cost[0]+2*unit))
    return np.maximum(0.,target),price,cod


def early_terms(m,edges,buyers):
    face=m.ledger[:,edges,:].sum(2)
    cash=m.cash[:,buyers]-m.locked[:,buyers]
    keep=np.repeat([7.,3.,3.,2.],m.k)[buyers]
    frac=ratios(np.maximum(cash-keep,0),np.maximum(face,1.))
    return np.where(face>TOL,frac,0.),np.where(face>TOL,.025,0.)


def early_reply(m,edges,sellers,risk):
    due=m.ledger[:,edges,:];face=due.sum(2)
    avg=safe_ratio((due*np.arange(len(m.terms))[None,None,:]).sum(2),face)
    tight=(m.cash[:,sellers]-m.locked[:,sellers])<2.
    threshold=.022+.018*avg+.018*tight+.015*risk["stressed"][:,m.layout.buy[edges]]
    return (m.offers[:,edges,DISCOUNT]<=threshold).astype(float)



class Teacher:
    needs_obs = False

    def act(self,s,m,ids,obs,mask):
        return self.actions(s,m,mask)

    def actions(self,s,m,mask):
        layout,k = m.layout,m.k
        core,mid,raw = layout.core,layout.middle,layout.source
        width,roles = layout.width[s],len(layout.stage[s])
        a = np.zeros((roles,m.n,width))
        terms = np.zeros((roles,m.n,layout.categories.get(s,0)),int)
        if s=="bank":
            self.open = o = opening_view(m)
            scarce = (m.cap-(m.principal+m.estate_p).sum(1)) < .30*m.cap
            base = np.where(o["stressed"],.12,.85)
            base = np.where(scarce[:,None]&o["stressed"],.035,base)
            a[0,:,:layout.firms] = np.where(o["extreme"]|o["no_service"],0.,base)
            a[0,:,layout.firms:] = np.where(o["stressed"],.065,.026)/m.cfg["max_contract_rate"]
        elif s=="exit":
            a[:,:,0] = (self.open["extreme"] & (self.open["gap"]>m.line+.5)).T
        elif s=="finance":
            buffer = np.broadcast_to(np.repeat([9.,3.8,3.8,2.5],k),m.cash.shape).copy()
            buffer[:,core] -= np.minimum(2.,m.stock[:,core].min(2))*2
            buffer[:,mid] -= np.minimum(1.,m.stock[:,mid,1])*1.8
            buffer[:,raw] -= np.minimum(1.,m.stock[:,raw,0])*2
            need = np.maximum(0,self.open["gap"]+np.where(m.rate<=.055,np.maximum(buffer,0),0.))
            a[:,:,0] = ratios(need,m.line).T
        elif s=="assembly":
            a[:,:,0] = core_plan(m)[0].T/m.cfg["assembly_capacity"]
        elif s in ("core","middle"):
            if s=="core":
                target,price,cod = core_plan(m)
                want = np.maximum(0.,target[:,:,None]-m.stock[:,core])
                count,start,offset,firms = 2*k,0,0,k
            else:
                missing = np.maximum(0.,m.intent.sum(1)-m.stock[:,mid,1]-m.stock[:,mid,0])
                free = np.maximum(0.,m.cash[:,mid]-m.locked[:,mid])
                want = np.minimum(missing,free/2.)[:,:,None]
                count,start,offset,firms = k,2*k,layout.block,2*k
            for j in range(count):
                col = start+5*j
                kind = j//k if s=="core" else 0
                slots = start+5*np.arange(kind*k,(kind+1)*k)
                live = mask[:,:,slots].sum(2)
                a[:,:,col] = want[:,:,kind].T/np.maximum(1,live)
                edges = offset+count*np.arange(firms)+j
                norm = m.price_caps[edges][None,:]
                base = np.broadcast_to(price[:,None],(m.n,firms)) if s=="core" else np.full((m.n,firms),4.)
                a[:,:,col+1] = (base/norm).T
                a[:,:,col+2] = cod.T if s=="core" else .5
                if s=="core":
                    terms[:,:,j] = (cod.T<.5).astype(int)
                f,d = early_terms(m,edges,layout.buy[edges])
                a[:,:,col+3] = f.T
                a[:,:,col+4] = d.T/m.cfg["max_early_discount"]
        elif s=="intent":
            inc = m.offers[:,:layout.block].reshape(m.n,k,2*k,6)
            pv = inc[:,:,:,PRICE]*(inc[:,:,:,UPFRONT]+(1-inc[:,:,:,UPFRONT])*
                      self.open["recovery"][:,core,None]*.98**inc[:,:,:,TERM])
            q = inc[:,:,:,Q]
            fresh = pv>=5.91
            stock = m.stock[:,mid,1]
            material = m.stock[:,mid,0]
            cash = m.cash[:,mid]
            can_make = np.minimum(cash/m.cost[mid],(cash+2*material)/(m.cost[mid]+2))
            can_make = np.where(m.trading[:,raw].any(1)[:,None],can_make,np.minimum(material,cash/m.cost[mid]))
            high = q*fresh
            filled = high*ratios(stock+can_make,high.sum(1))[:,None,:]
            old = q*((~fresh)&(pv>=2.1))
            filled += old*ratios(np.maximum(0.,stock-filled.sum(1)),old.sum(1))[:,None,:]
            a[:,:,::2] = safe_ratio(filled,q).transpose(2,0,1)
            for j in range(2*k):
                edges = j+2*k*np.arange(k)
                a[j,:,1::2] = early_reply(m,edges,layout.sell[edges],self.open)
        elif s=="confirm":
            cap = m.stock[:,mid,1]+np.minimum(m.stock[:,mid,0],m.locked[:,mid]/m.cost[mid])
            a[:] = ratios(cap,m.intent.sum(1)).T[:,:,None]
        elif s=="source":
            inc = m.offers[:,layout.block:].reshape(m.n,2*k,k,6)
            q,p,share,term = (inc[:,:,:,kk] for kk in (Q,PRICE,UPFRONT,TERM))
            pv = p*(share+(1-share)*self.open["recovery"][:,mid,None]*.98**term)
            good = pv>=m.cost[raw]+.075
            high = q*good
            stock = m.stock[:,raw,0]
            filled = high*ratios(stock+m.cash[:,raw]/m.cost[raw],high.sum(1))[:,None,:]
            old = q*((~good)&(pv>=m.cost[raw]*m.cfg["inventory_recovery"]+.075))
            filled += old*ratios(np.maximum(0.,stock-filled.sum(1)),old.sum(1))[:,None,:]
            a[:,:,::2] = safe_ratio(filled,q).transpose(2,0,1)
            for j in range(k):
                edges = np.arange(layout.block+j,layout.edges,k)
                a[j,:,1::2] = early_reply(m,edges,layout.sell[edges],self.open)
        elif s=="operations":
            extra = np.zeros_like(m.cash)
            for j in range(k,layout.firms):
                hist = m.history[:,:,layout.sell==j]
                regular = (hist[:,:,:,5]*(hist[:,:,:,1]>=(5.91 if j<3*k else 2.075))).sum(2).mean(1)
                held = m.stock[:,j,int(j<3*k)]
                spare = np.maximum(0,m.cash[:,j]-m.principal[:,j]*(1+m.old_rate[:,j])-2.)/m.cost[j]
                if j<3*k:
                    spare = np.minimum(spare,m.stock[:,j,0])
                extra[:,j] = np.minimum(np.maximum(0.,np.minimum(.8,.45*regular)-held),spare)
            a[:,:,1] = (m.made_orders+extra).T
            a[raw,:,1] /= 2
        else:
            next_due = m.ledger[:,:,0]
            keep = np.repeat([8.,5.,5.,3.],k)
            slack = m.cash-m.principal*(1+m.old_rate)-next_due@layout.buyers+.5*(next_due@layout.sellers)-keep
            a[:,:,0] = np.minimum(.75,ratios(np.maximum(0,slack),m.divcap)).T
        return a*mask[:,:,:width],terms
