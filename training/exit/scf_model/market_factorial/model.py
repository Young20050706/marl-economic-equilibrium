"""Padded nine-actor observations, bilateral actions, and the demonstration rule."""
import numpy as np
from market import Q, PRICE, UPFRONT, EARLY, EPS
from market_factorial.economy import BUY, SELL, BUYERS, SELLERS

STAGES={"bank":(0,), "exit":tuple(range(1,9)), "core":(1,2), "middle":(3,4,5,6),
        "source":(7,8),"operations":tuple(range(1,9)),"dividends":tuple(range(1,9))}
WIDTH={"bank":16,"exit":1,"core":20,"middle":14,"source":8,"operations":2,"dividends":1}
CATS={"core":4,"middle":2}
LOCAL=np.array([[0,0,0,0],[0,1,2,3],[4,5,6,7]]+
               [[i,i+4,8+2*i,9+2*i] for i in range(4)]+[[8,10,12,14],[9,11,13,15]])
BOOK_SCALE=np.array([12,8,12,8,8,8,8,8,8,4,4,12,12,8,8,2,4])
HIST_SCALE=np.array([1,8,1,3,1,1,6,6])
OFFER_SCALE=np.array([1,8,1,3,1,.1])


def public(m):
    ranked=np.concatenate((m.book()/BOOK_SCALE,m.trading[:,:,None],m.resolved[:,:,None]*m.present[None,:,None],
                           m.estate_p[:,:,None]/4,m.estate_i[:,:,None]/4),axis=2)
    return np.concatenate((ranked.reshape(m.n,-1),m.estate_trade/8,np.broadcast_to(m.present,(m.n,8)),
                           (m.age[:,None]>np.arange(4))),axis=1)


def state(m):
    return np.arcsinh(np.concatenate((public(m),m.stock.reshape(m.n,-1)/2,m.ledger.reshape(m.n,-1)/8,
            (m.history/HIST_SCALE).reshape(m.n,-1),(m.credit_history/[4,4,4]).reshape(m.n,-1),
            m.prices/m.cfg["price_mean"],m.old_rate/.08),axis=1)).astype(np.float32)


def encode_static(m):
    shared=np.arcsinh(public(m)).astype(np.float32)
    p=np.concatenate((m.book()/BOOK_SCALE,m.stock/2,
          (m.credit_history/[4,4,4]).transpose(0,2,1,3).reshape(m.n,8,12)),axis=2)
    own=np.zeros((m.n,9,p.shape[2]+4)); own[:,1:,:p.shape[2]]=p
    own[:,1:3,-4:]=m.prices[:,None,:]/m.cfg["price_mean"]
    h=np.arcsinh((m.history/HIST_SCALE).transpose(0,2,1,3)).astype(np.float32)
    local=h[:,LOCAL].reshape(m.n,9,-1)
    local[:,0]=0
    local[:,0,:96]=np.arcsinh((m.credit_history/[4,4,4]).reshape(m.n,96))
    balances=np.arcsinh(m.ledger[:,LOCAL,:]/8).reshape(m.n,9,12); balances[:,0]=0
    return np.concatenate((np.broadcast_to(shared[:,None,:],(m.n,9,shared.shape[1])),
                           np.arcsinh(own).astype(np.float32),local,balances.astype(np.float32)),axis=2).transpose(1,0,2)


class Decision:
    def __init__(self,market,policy):
        self.m,self.policy=market,policy
        self.base=encode_static(market) if getattr(policy,"needs_obs",False) else None

    def act(self,stage,eligible=None):
        m=self.m; ids=STAGES[stage]; w=WIDTH[stage]; nc=CATS.get(stage,0)
        mask=np.zeros((len(ids),m.n,w+nc),bool)
        edge=m.trading[:,BUY]&m.trading[:,SELL]
        pending=m.ledger.sum(2)>EPS
        if stage=="bank":
            valid=(m.borrowing_base()>EPS)&((m.principal+m.estate_p).sum(1)<m.cap-EPS)[:,None]
            mask[0,:,:8]=valid; mask[0,:,8:]=valid
        elif stage=="exit":
            mask[:,:,0]=eligible.T
        elif stage in ("core","middle"):
            for row,idx in enumerate(ids):
                if stage=="core":
                    dest=np.arange(4*row,4*row+4); start=0
                else:
                    incoming=np.array([row,row+4])
                    mask[row,:,0:4:2]=(m.offers[:,incoming,Q]>EPS)&edge[:,incoming]
                    mask[row,:,1:4:2]=pending[:,incoming]&(m.offers[:,incoming,EARLY]>EPS)&edge[:,incoming]
                    dest=np.array([8+2*row,9+2*row]); start=4
                block=mask[row,:,start:w].reshape(m.n,len(dest),5)
                block[:,:,:3]=edge[:,dest,None]
                block[:,:,3:]=edge[:,dest,None]&pending[:,dest,None]
                mask[row,:,w:]=edge[:,dest]
        elif stage=="source":
            for j in range(2):
                dest=LOCAL[7+j]
                mask[j,:,::2]=edge[:,dest]&(m.offers[:,dest,Q]>EPS)
                mask[j,:,1::2]=edge[:,dest]&pending[:,dest]&(m.offers[:,dest,EARLY]>EPS)
        elif stage=="operations":
            mask[:,:,0]=(m.line.T>EPS)&m.trading.T; mask[:,:,1]=m.trading.T
        else:
            mask[:,:,0]=(m.divcap.T>EPS)&m.trading.T
        obs=None
        if self.base is not None:
            if stage=="dividends": self.base=encode_static(m)
            role=slice(ids[0],ids[-1]+1)
            packed=np.concatenate((m.offers/OFFER_SCALE,m.accept[:,:,None],m.early_accept[:,:,None]),axis=2)
            local=packed[:,LOCAL[role]].reshape(m.n,len(ids),32)
            if stage=="bank": local.fill(0)
            firms=np.maximum(0,np.asarray(ids)-1)
            own=np.stack((m.line[:,firms]/8,m.rate[:,firms]/.08,m.divcap[:,firms]/6),axis=2)
            if stage=="bank": own.fill(0)
            flags=np.broadcast_to(m.trading[:,None,:],(m.n,len(ids),8))
            known=m.current_price[:,None,None]/m.cfg["price_mean"]*((np.asarray(ids)==1)|(np.asarray(ids)==2))[None,:,None]
            dynamic=np.arcsinh(np.concatenate((local,own,flags,known),axis=2)).astype(np.float32).transpose(1,0,2)
            tag=np.zeros((len(ids),m.n,len(STAGES)),np.float32); tag[:,:,list(STAGES).index(stage)]=1.
            obs=np.concatenate((self.base[role],dynamic,tag),axis=2)
        actions,terms=self.policy.act(stage,m,ids,obs,mask)
        actions=np.where(mask[:,:,:w],actions,0.)
        return actions,np.where(mask[:,:,w:],terms,0)


class Rule:
    needs_obs=False

    @staticmethod
    def goals(m):
        cash=m.cash[:,:2]+m.line[:,:2]; stock=m.stock[:,:2]; cc=m.cost[0]
        price=m.cfg["rule_prices"][0]*m.cfg["rule_down_payment"]
        return np.minimum(np.minimum(np.full_like(cash,m.cfg["rule_target"]),cash/cc),
               np.minimum(((cash[:,:,None]+price*stock)/(cc+price)).min(2),
                          (cash+price*stock.sum(2))/(cc+2*price)))

    def act(self,stage,m,ids,obs,mask):
        w=WIDTH[stage]; a=np.zeros((len(ids),m.n,w)); t=np.zeros((len(ids),m.n,CATS.get(stage,0)),int)
        if stage=="bank":
            a[0,:,:8]=np.repeat([1.,.45,.45,.6],2); a[0,:,8:]=m.cfg["rule_rate"]/m.cfg["max_contract_rate"]
        elif stage=="core":
            goal=self.goals(m)
            for j in range(4):
                slots=[5*(2*(j//2)),5*(2*(j//2)+1)]
                partners=np.maximum(1,mask[:,:,slots].sum(2))
                a[:,:,5*j]=np.maximum(0.,goal-m.stock[:,:2,j//2]).T/partners
                a[:,:,5*j+1]=m.cfg["rule_prices"][j//2]/m.price_caps[j]
                a[:,:,5*j+2]=m.cfg["rule_down_payment"]
        elif stage=="middle":
            a[:,:,:4]=1.
            order=m.offers[:,:8,Q].reshape(m.n,2,4).sum(1)
            need=np.maximum(0.,order-m.stock[:,2:6,1]-m.stock[:,2:6,0])
            for j in (4,9):
                a[:,:,j]=need.T/np.maximum(1,mask[:,:,[4,9]].sum(2))
                a[:,:,j+1]=m.cfg["rule_prices"][2]/m.price_caps[8]
                a[:,:,j+2]=m.cfg["rule_down_payment"]
        elif stage=="source":
            a.fill(1.)
        elif stage=="operations":
            deals=m.offers[:,:,Q]*m.accept
            need=deals@SELLERS
            production=np.concatenate((self.goals(m),np.maximum(0.,need[:,2:6]-m.stock[:,2:6,1]),
                                       np.maximum(0.,need[:,6:8]-m.stock[:,6:8,0])),axis=1)
            monetary=production*m.cost+(deals*m.offers[:,:,PRICE]*m.offers[:,:,UPFRONT])@BUYERS
            a[:,:,0]=np.clip((monetary-m.cash)/np.maximum(EPS,m.line),0,1).T
            a[:,:,1]=production.T
            a[:2,:,1]/=m.cfg["assembly_capacity"]; a[6:,:,1]/=2
        elif stage=="dividends":
            a[:,:,0]=m.cfg["rule_payout"]
        return a,t
