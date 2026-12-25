"""All-role demonstrations in the unchanged spot-delivery ledger. Fixtures are never actor inputs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from market import DISCOUNT, EARLY, PRICE, Q, TERM, UPFRONT
from market_factorial import guidance_cases as old
from market_factorial.economy import BUY, SELL, BUYERS, SELLERS, NAMES, safe_ratio
from market_factorial.spot_train import ROLES, WIDTHS, config, load_checkpoint
from market_factorial.spot_market import SpotMarket
from market_factorial.spot_eval import PairedSampler
from train import sha,write_json

MIDDLE_ARCHIVE=Path(__file__).resolve().parents[1]/"results/market_factorial_spot_guided"
PARENT=MIDDLE_ARCHIVE/"D_45/step_0000.pt"
GROUPS=(
 ("原料零价","原料四元"),("新产明显亏损","新产可获毛利"),("薄利现付","薄利长账期"),
 ("四客好价在前","四客好价在后"),("库存可折价出售","同价需要新产"),
 ("原料足额承接","原料现金只够部分"),("赊销买方有保障","赊销买方短债重"),
 ("缺两种零件","已有配套库存"),("只缺A件","只缺B件"),("一家停业可替代","同品全部停业"),
 ("缺B且无来源","有B库存可装配"),("核心现金充足","核心现金紧张"),
 ("终端历史较好","终端历史较低"),("授信有偿债缓冲","授信有短债压力"),
 ("应收本期回款","应收隔期回款"),("银行尚有足额空间","银行剩余额度紧张"),
 ("企业有周转缺口","企业自有现金足"),("周转贷款利率低","周转贷款利率高"),
 ("企业有净资产继续","无偿债来源退出"),("近期销路好可备货","近期无销路少备货"),
 ("库存已足暂停备货","库存薄且有销路"),("早兑折扣小","早兑折扣大"),
 ("现金充裕提前付旧账","资金紧保留采购款"),("有现金盈余可分红","现金需留作加工"),
 ("有抵押且有近期现金","有抵押但短债无来源"),("原料货到现付充足","原料靠远期回款"),("单靠报价高但买方脆弱","同样价款大部分现付"),
)
NEW=tuple(v for pair in GROUPS for v in pair)
NAMES_CASE=old.LABELS+NEW+("正常连续经营","策略偏离后复习")
STAGES=("bank","exit","finance","core","assembly","intent","middle","source","confirm","operations","dividends")
SPLITS={"train":(2612025101,128,80,40,48,32),"dev":(2612025201,32,20,32,16,24),
        "test":(2612025301,48,32,32,24,24)}
CATS={"core":4,"middle":2}
RAW_NAMES=set(NEW[:14])|set(NEW[-4:])
TOL=1e-8


def ratios(a,b):
    return np.minimum(1.,np.maximum(0.,safe_ratio(a,b)))


def opening_view(m):
    book=m.book()
    cash,inventory,fixed=book[:,:,0],book[:,:,1],book[:,:,2]
    ar,ap=book[:,:,3:6],book[:,:,6:9]
    loan=book[:,:,10]
    gap=loan+ap[:,:,0]-cash-ar[:,:,0]*.85
    equity=cash+.5*(inventory+fixed)+.6*ar.sum(2)-loan-ap.sum(2)
    stressed=(gap>1.) & (gap>.30*np.maximum(2.,cash+ar[:,:,0]))
    extreme=(gap>2.) & (equity<-.75)
    no_service=stressed & (cash+.85*ar[:,:,0]<.35*(loan+ap[:,:,0]))
    return dict(gap=gap,equity=equity,stressed=stressed,extreme=extreme,no_service=no_service,
                recovery=np.where(extreme,.18,np.where(stressed,.52,1.)))


def core_plan(m):
    observed=m.prices>0
    expectation=(2*m.cfg["price_mean"]+m.prices.sum(1))/(2+observed.sum(1))
    price=np.clip(.40*(expectation-m.cost[0]),6.1,10.5)
    cash=m.cash[:,:2];stock=m.stock[:,:2]
    target=np.clip((expectation-14)/9.,0,1.25)[:,None]*np.ones_like(cash)
    # A missing component without any supplier limits assembly to existing stocks of that component.
    live=m.trading[:,2:6].reshape(m.n,2,2).any(2)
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
    keep=np.take([7.,7.,3.,3.,3.,3.,2.,2.],buyers)
    frac=ratios(np.maximum(cash-keep,0),np.maximum(face,1.))
    return np.where(face>TOL,frac,0.),np.where(face>TOL,.025,0.)


def early_reply(m,edges,sellers,risk):
    due=m.ledger[:,edges,:];face=due.sum(2)
    avg=safe_ratio((due*np.arange(len(m.terms))[None,None,:]).sum(2),face)
    tight=(m.cash[:,sellers]-m.locked[:,sellers])<2.
    threshold=.022+.018*avg+.018*tight+.015*risk["stressed"][:,BUY[edges]]
    return (m.offers[:,edges,DISCOUNT]<=threshold).astype(float)


class Teacher:
    def __init__(self):
        self.open=None

    def actions(self,s,m,mask):
        width=WIDTHS[s];nr=len(ROLES[s]);n=m.n
        a=np.zeros((nr,n,width));t=np.zeros((nr,n,CATS.get(s,0)),int)
        if s=="bank":
            self.open=opening_view(m);o=self.open
            scarce=(m.cap-(m.principal+m.estate_p).sum(1))<.30*m.cap
            base=np.where(o["stressed"],.12,.85)
            base=np.where(scarce[:,None]&o["stressed"],.035,base)
            a[0,:,:8]=np.where(o["extreme"]|o["no_service"],0.,base)
            a[0,:,8:]=np.where(o["stressed"],.065,.026)/m.cfg["max_contract_rate"]
        elif s=="exit":
            o=self.open
            a[:,:,0]=(o["extreme"] & (o["gap"]>m.line+.5)).T
        elif s=="finance":
            o=self.open;stock=m.stock
            buffer=np.broadcast_to([9.,9.,3.8,3.8,3.8,3.8,2.5,2.5],m.cash.shape).copy()
            buffer[:,:2]-=np.minimum(2.,stock[:,:2].min(2))*2
            buffer[:,2:6]-=np.minimum(1.,stock[:,2:6,1])*1.8
            buffer[:,6:]-=np.minimum(1.,stock[:,6:,0])*2
            needed=np.maximum(0,o["gap"]+np.where(m.rate<=.055,np.maximum(buffer,0),0.))
            a[:,:,0]=ratios(needed,m.line).T
        elif s=="core":
            target,price,cod=core_plan(m)
            want=np.maximum(0.,target[:,:,None]-m.stock[:,:2])
            for j in range(4):
                k=5*j;other=5*(j^1)
                nlive=mask[:,:,k].astype(int)+mask[:,:,other].astype(int)
                a[:,:,k]=want[:,:,j//2].T/np.maximum(1,nlive)
                a[:,:,k+1]=price[None,:]/m.price_caps[j];a[:,:,k+2]=cod.T
                t[:,:,j]=(cod.T<.5).astype(int)
                for c in range(2):
                    e=np.array([4*c+j]);f,d=early_terms(m,e,BUY[e])
                    a[c,:,k+3]=f[:,0];a[c,:,k+4]=d[:,0]/m.cfg["max_early_discount"]
        elif s=="assembly":
            a[:,:,0]=core_plan(m)[0].T/m.cfg["assembly_capacity"]
        elif s in old.STAGES:
            a,t=old.middle_teacher(s,m,mask)
            if s=="intent":
                inc=m.offers[:,:8].reshape(n,2,4,6)
                pv=inc[:,:,:,PRICE]*(inc[:,:,:,UPFRONT]+(1-inc[:,:,:,UPFRONT])*
                    self.open["recovery"][:,:2,None]*.98**inc[:,:,:,TERM])
                a[:,:,::2]*=(pv>=5.91).transpose(2,0,1)
                for j in range(4):
                    edges=np.array([j,j+4]);a[j,:,1::2]=early_reply(m,edges,SELL[edges],self.open)
            elif s=="middle":
                for j in range(4):
                    edges=np.array([8+2*j,9+2*j]);frac,disc=early_terms(m,edges,BUY[edges])
                    for k,start in enumerate((4,9)):
                        a[j,:,start+3]=frac[:,k];a[j,:,start+4]=disc[:,k]/m.cfg["max_early_discount"]
        elif s=="source":
            inc=m.offers[:,8:].reshape(n,4,2,6)
            q,p,share,term=(inc[:,:,:,k] for k in (Q,PRICE,UPFRONT,TERM))
            pv=p*(share+(1-share)*self.open["recovery"][:,2:6,None]*.98**term)
            good=pv>=m.cost[6:]+.075
            high=q*good;total=high.sum(1)
            stock=m.stock[:,6:,0]
            high_fill=high*ratios(stock+m.cash[:,6:]/m.cost[6:],total)[:,None,:]
            # Surplus existing stock can have a lower reservation price than a newly produced unit.
            sell_old=(~good)&(pv>=m.cost[6:]*m.cfg["inventory_recovery"]+.075)
            old_request=q*sell_old
            old_fill=old_request*ratios(np.maximum(0,stock-high_fill.sum(1)),old_request.sum(1))[:,None,:]
            a[:,:,::2]=safe_ratio(high_fill+old_fill,q).transpose(2,0,1)
            for j in range(2):
                edges=np.arange(8+j,16,2);a[j,:,1::2]=early_reply(m,edges,SELL[edges],self.open)
        elif s=="operations":
            extra=np.zeros_like(m.cash)
            for j in range(2,8):
                edges=np.flatnonzero(SELL==j)
                hist=m.history[:,:,edges]
                volume=hist[:,:,:,5]
                hurdle=5.91 if j<6 else 2.075
                regular=(volume*(hist[:,:,:,1]>=hurdle)).sum(2).mean(1)
                held=m.stock[:,j,1 if j<6 else 0]
                spare=np.maximum(0,m.cash[:,j]-m.principal[:,j]*(1+m.old_rate[:,j])-2.)
                purchasable=spare/m.cost[j]
                if j<6:purchasable=np.minimum(purchasable,m.stock[:,j,0])
                extra[:,j]=np.minimum(np.maximum(0.,np.minimum(.8,.45*regular)-held),purchasable)
            a[:,:,1]=(m.made_orders+extra).T;a[6:,:,1]/=2
        else:
            next_pay=m.ledger[:,:,0]@BUYERS
            next_recv=m.ledger[:,:,0]@SELLERS
            keep=np.array([8.,8.,5.,5.,5.,5.,3.,3.])
            slack=m.cash-m.principal*(1+m.old_rate)-next_pay+.5*next_recv-keep
            a[:,:,0]=np.minimum(.75,ratios(np.maximum(0,slack),m.divcap)).T
        return a*mask[:,:,:width],t


def base_inputs(name,ids,seed):
    group=NEW.index(name)//2
    rngs=[np.random.default_rng(np.random.SeedSequence([seed,group,int(j)])) for j in ids]
    vals=np.stack([r.uniform(0.,1.,20) for r in rngs])
    m=SpotMarket(config(),len(ids))
    m.cash[:]*=.87+.5*vals[:,:8]
    m.stock[:,2:6,0]=np.maximum(0.,vals[:,8:12]-.7)
    m.stock[:,2:6,1]=np.maximum(0.,vals[:,12:16]-.8)
    m.prices[:]=23.+2.*vals[:,:4];m.age[:]=4
    m.history[:,:,:,1]=np.repeat([8.,4.],8)
    return m,vals


def set_history(m,on):
    m.history[:,:,:,0]=on*1.7;m.history[:,:,:,4]=on*1.5;m.history[:,:,:,5]=on*1.5
    m.history[:,:,:,1]=np.repeat([8.,4.],8)


def fixture(name,ids,seed):
    if name in old.LABELS:
        all_rows=old.case_inputs(ids,seed)
        select=all_rows["case"]==old.LABELS.index(name)
        inp={k:v[select] for k,v in all_rows.items()}
        return old.case_market(inp),dict(legacy=inp)
    m,v=base_inputs(name,ids,seed);n=m.n
    fix={}; rows=np.arange(n)
    target=np.asarray(ids)%8
    peers=np.asarray(ids)%2
    if name in RAW_NAMES:
        m.stock[:,6:]=0.;m.cash[:,6:]=5.+3*v[:,0,None]
        m.cash[:,2:6]=10.+3*v[:,1,None]
        q=np.broadcast_to((.38+.24*v[:,2])[:,None,None],(n,4,2)).copy()
        p=np.full_like(q,4.);cod=np.full_like(q,.65);term=np.zeros_like(q,int)
        if name=="原料零价":p.fill(0)
        if name=="新产明显亏损":p[:]=(.35+1.25*v[:,3])[:,None,None]
        if name=="新产可获毛利":p[:]=(2.65+2.4*v[:,3])[:,None,None]
        if name in ("薄利现付","薄利长账期"):
            p.fill(2.12);cod.fill(1 if name=="薄利现付" else 0);term.fill(0 if name=="薄利现付" else 2)
        if name.startswith("四客好价"):
            high=np.array([True,False,True,False]);high=high if name.endswith("在前") else ~high
            p[:]=np.where(high[None,:,None],4.,.55)
        if name in ("库存可折价出售","同价需要新产"):
            p.fill(1.48);m.stock[:,6:,0]=3. if name=="库存可折价出售" else 0.
        if name in ("原料足额承接","原料现金只够部分"):
            m.cash[:,6:]=7. if name=="原料足额承接" else .9
        if name in ("赊销买方有保障","赊销买方短债重","原料货到现付充足","原料靠远期回款","单靠报价高但买方脆弱","同样价款大部分现付"):
            risky=name not in ("赊销买方有保障",)
            if risky:
                m.cash[:,2:6]=2.4;m.principal[:,2:6]=5.2;m.stock[:,2:6,1]=4.
            p.fill(3.);term.fill(2)
            cod.fill(.9 if name in ("原料货到现付充足","同样价款大部分现付") else .1)
        fix.update(raw=(q,p,cod,term),no_draw=True)
    elif name.startswith("缺两种") or name=="已有配套库存":
        m.stock[:,:2]=2. if name=="已有配套库存" else 0.
    elif name in ("只缺A件","只缺B件"):
        m.stock[:,:2]=0.;m.stock[:,:2,1 if name=="只缺A件" else 0]=2.
    elif name in ("一家停业可替代","同品全部停业","缺B且无来源","有B库存可装配"):
        firms=[2] if name=="一家停业可替代" else [2,3] if name=="同品全部停业" else [4,5]
        m.trading[:,firms]=False;m.resolved[:,firms]=True;m.cash[:,firms]=0.;m.stock[:,firms]=0.
        m.stock[:,:2]=0.
        if name=="有B库存可装配":m.stock[:,:2,1]=1.
    elif name in ("核心现金充足","核心现金紧张","终端历史较好","终端历史较低"):
        if name in ("核心现金充足","核心现金紧张"):m.cash[:,:2]=16. if name=="核心现金充足" else 1.5
        else:m.prices[:]=26.5 if name=="终端历史较好" else 19.
        fix["no_draw"]=True
    elif name in ("授信有偿债缓冲","授信有短债压力","应收本期回款","应收隔期回款","银行尚有足额空间","银行剩余额度紧张"):
        if name in ("应收本期回款","应收隔期回款"):
            target=2+np.asarray(ids)%6
            for i,j in enumerate(target):
                edge=np.flatnonzero(SELL==j)[0];m.ledger[i,edge,0 if name=="应收本期回款" else 2]=6.
        m.cash[rows,target]=4.;m.principal[rows,target]=2. if name=="授信有偿债缓冲" else 7.
        m.old_rate[rows,target]=.03
        m.stock[rows,target,0]=8.
        if name in ("银行尚有足额空间","银行剩余额度紧张"):
            # An unresolved estate is still using bank principal while it awaits a downstream receivable.
            other=(target+3)%6+2
            other=np.where(other==target,2+(other-1)%6,other)
            for i,j in enumerate(other):
                edge=np.flatnonzero(SELL==j)[0];m.ledger[i,edge,2]+=2.
            m.trading[rows,other]=False;m.resolved[rows,other]=False
            m.cash[rows,other]=0;m.stock[rows,other]=0;m.fixed[rows,other]=0
            m.estate_p[rows,other]=23. if name=="银行剩余额度紧张" else 1.
    elif name in ("有抵押且有近期现金","有抵押但短债无来源"):
        m.cash[rows,target]=6. if name=="有抵押且有近期现金" else 1.
        m.stock[rows,target,0]=8.;m.principal[rows,target]=4.;m.old_rate[rows,target]=.03
    elif name in ("企业有周转缺口","企业自有现金足","周转贷款利率低","周转贷款利率高"):
        m.cash[rows,target]=16. if name=="企业自有现金足" else .8
        m.stock[rows,target,0]=2.
        if name in ("周转贷款利率低","周转贷款利率高"):
            fix["rate"]=.02 if name=="周转贷款利率低" else .077
    elif name in ("企业有净资产继续","无偿债来源退出"):
        for layer in range(4):
            j=2*layer+peers
            m.cash[rows,j]=.55 if name=="无偿债来源退出" else 6.
            m.stock[rows,j]=0.;m.principal[rows,j]=15. if name=="无偿债来源退出" else 1.
    elif name in ("近期销路好可备货","近期无销路少备货","库存已足暂停备货","库存薄且有销路"):
        set_history(m,0. if name=="近期无销路少备货" else 1.)
        m.stock[:,2:6,0]=2.;m.stock[:,2:6,1]=0.;m.stock[:,6:,0]=0.
        if name=="库存已足暂停备货":
            m.stock[:,2:6,1]=2.;m.stock[:,6:,0]=2.
        m.cash[:,2:]=9.;fix["no_orders"]=True
    elif name in ("早兑折扣小","早兑折扣大","现金充裕提前付旧账","资金紧保留采购款"):
        m.ledger[:,:,2]=1.+v[:,0,None]*.4
        m.cash[:,:6]=2. if name=="资金紧保留采购款" else 14.
        fix["no_draw"]=True
        if name in ("早兑折扣小","早兑折扣大"):
            fix["discount"]=.01 if name=="早兑折扣小" else .095
    elif name in ("有现金盈余可分红","现金需留作加工"):
        m.stock[:,2:6,1]=4.;m.stock[:,6:,0]=5.;m.stock[:,:2]=3.
        m.cash[:]=14. if name=="有现金盈余可分红" else 2.
        if name=="现金需留作加工":
            m.stock[:,:2,1]=0.
            # Further receivables make legal dividend capacity positive even for a cash-poor company.
            m.ledger[:,8:,2]=1.25
        fix.update(no_orders=True,no_draw=True,no_build=True)
    return m,fix


class Lesson:
    needs_obs=True
    def __init__(self,fix=None,student=None,mix=None,collect=True):
        self.fix=fix or {};self.teacher=Teacher();self.student=student;self.mix=mix;self.collect=collect
        self.data={};self.before=None

    def act(self,s,m,ids,obs,mask):
        if s=="source":self.source_open_stock=m.stock[:,6:,0].copy()
        if s=="exit":self.quoted_line=m.line.copy()
        if s=="source":self.source_cash=m.cash[:,6:].copy()
        a,t=self.teacher.actions(s,m,mask)
        b=a.copy();u=t.copy()
        if self.student is not None:
            sa,st=self.student.act(s,m,ids,obs,mask)
            if self.mix is None:b,u=sa.copy(),st.copy()
            else:
                b[:,self.mix]=sa[:,self.mix];u[:,self.mix]=st[:,self.mix]
        supervised=mask.copy();width=WIDTHS[s]
        fix=self.fix;legacy=fix.get("legacy")
        if s=="intent":
            self.before=(m.cash[:,2:6].copy(),m.stock[:,2:6].copy())
        if legacy is not None:
            if s in ("bank","exit","finance","operations"):
                b.fill(0);supervised.fill(False)
            if s=="core":
                for j in range(4):
                    b[:,:,5*j]=legacy["q"][:,:,j].T
                    b[:,:,5*j+1]=legacy["price"][:,:,j].T/16.
                    b[:,:,5*j+2]=legacy["cod"][:,:,j].T
                    u[:,:,j]=legacy["term"][:,:,j].T
                supervised.fill(False)
            if s=="assembly":
                b.fill(1.5);supervised.fill(False)
            if s=="intent":
                forced=legacy["fixed_intent"]>=0
                b[:,forced,::2]=legacy["fixed_intent"][forced][None,:,None]
                supervised[:,forced,::2]=False
            if s=="source":
                supply=legacy["fill"].T
                b[:,:,::2]*=supply[:,:,None]
                supervised[:,:,::2]&=(supply[:,:,None]>=1.)
        if s=="finance" and fix.get("no_draw"):
            b.fill(0);supervised.fill(False)
        if s=="bank" and "rate" in fix:
            b[:,:,:8]=1.;b[:,:,8:]=fix["rate"]/m.cfg["max_contract_rate"];supervised.fill(False)
        if s in ("core","middle"):
            start,n=(0,4) if s=="core" else (4,2)
            for j in range(n):
                k=start+5*j
                if fix.get("no_orders"):
                    b[:,:,k:k+3]=0;supervised[:,:,k:k+3]=False;supervised[:,:,width+j]=False
                if "discount" in fix:
                    b[:,:,k+3]=1.;b[:,:,k+4]=fix["discount"]/.1;supervised[:,:,k+3:k+5]=False
                if s=="middle" and "raw" in fix:
                    req,price,cod,term=fix["raw"]
                    b[:,:,k]=req[:,:,j].T;b[:,:,k+1]=price[:,:,j].T/8.;b[:,:,k+2]=cod[:,:,j].T
                    u[:,:,j]=term[:,:,j].T
                    supervised[:,:,k:k+3]=False;supervised[:,:,width+j]=False
                on=a[:,:,k]>TOL
                supervised[:,:,k+1:k+3]&=on[:,:,None]
                supervised[:,:,k+4]&=a[:,:,k+3]>TOL
                supervised[:,:,width+j]&=on&(a[:,:,k+2]<1.)
        if s=="operations" and fix.get("no_build"):
            b.fill(0);supervised.fill(False)
        if s=="bank":
            supervised[:,:,8:]&=a[:,:,:8]>.001
        b=b*mask[:,:,:width]
        if self.collect:
            self.data[s]=(obs,a,supervised,t,mask,b,u)
        return b,u


def run_batches(split,callback,student=None):
    seed,blocks,paths,days,mixed_paths,mixed_days=SPLITS[split]
    price_rng=np.random.default_rng(seed+71)
    def play(m,pol,case,ids,period):
        _,_,f=m.step(pol,price_rng.normal(24.,(4/3)**.5,m.n))
        callback(case,np.asarray(ids),period,m,pol,f)
    for i,name in enumerate(NAMES_CASE[:-2]):
        for first in range(0,blocks,32):
            ids=np.arange(first,min(first+32,blocks))
            m,fix=fixture(name,ids,seed)
            play(m,Lesson(fix,student),i,ids,1)
    for is_mixed,n,h in ((False,paths,days),(True,mixed_paths,mixed_days)):
        m=SpotMarket(config(),n);rng=np.random.default_rng(seed+131)
        if student is None and is_mixed:
            _,net=load_checkpoint(PARENT)
            torch.manual_seed(seed+141)
            partner=PairedSampler(net,True)
        else:partner=student
        p=Lesson(student=partner)
        for t in range(h):
            if is_mixed and student is None:p.mix=rng.random(n)<.40
            play(m,p,len(NAMES_CASE)-2+int(is_mixed),np.arange(n),t+1)


FIELDS=("obs","target","supervised","term","valid","behavior","behavior_term")
FLOW_NAMES=("成品","零件订量","中游预接","原料订量","原料愿供","原料实交","零件实交","加工费锁定","中游可用现金",
            "原料实交价款","源头新产","银行实际提款","银行当期收益","主动退出家数","被动退出家数","企业额外备货","普通分红")


def flow_record(m,f):
    return np.column_stack((f["produced"][:,:2].sum(1),f["ordered"][:,:8].sum(1),f["preaccepted"].sum(1),
        f["ordered"][:,8:].sum(1),f["raw_willing"].sum(1),f["delivered"][:,8:].sum(1),
        f["delivered"][:,:8].sum(1),f["locked_at_intent"].sum(1),f["free_at_purchase"].sum(1),
        (f["delivered"][:,8:]*m.offers[:,8:,PRICE]).sum(1),f["produced"][:,6:].sum(1),
        f["draws"].sum(1),f["bank"],f["voluntary"].sum(1),f["forced"].sum(1),f["extra_produced"].sum(1),f["dividends"].sum(1)))


class Storage:
    def __init__(self,root,split):
        self.root=root;self.split=split;self.arr={};self.pos=0;self.worst=0.
        _,b,n,h,n2,h2=SPLITS[split];self.n=b*(len(NAMES_CASE)-2)+n*h+n2*h2
        self.local=root.parent/"案例运行缓存"/split;self.local.mkdir(exist_ok=True,parents=True)
    def add(self,key,x):
        if key not in self.arr:
            self.arr[key]=np.lib.format.open_memmap(self.local/(key+".npy"),"w+",dtype=x.dtype,shape=(self.n,*x.shape[1:]))
        self.arr[key][self.pos:self.pos+len(x)]=x
    def batch(self,case,ids,period,m,p,f):
        for s in STAGES:
            for field,v in zip(FIELDS,p.data[s]):
                if not v.shape[-1]:continue
                if field in ("target","behavior"):v=v.astype(np.float32)
                if "term" in field:v=v.astype(np.int8)
                self.add(s+"_"+field,v.swapaxes(0,1))
        self.add("case",np.full(m.n,case,np.int16));self.add("base",ids.astype(np.int32))
        self.add("period",np.full(m.n,period,np.int16))
        self.add("flow",flow_record(m,f).astype(np.float32))
        self.add("raw_contract",m.offers[:,8:,:4].astype(np.float32))
        self.add("parts_contract",m.offers[:,:8,:4].astype(np.float32))
        self.add("source_stock_at_start",p.source_open_stock.astype(np.float32))
        self.add("source_cash_at_order",p.source_cash.astype(np.float32))
        self.add("bank_line",p.quoted_line.astype(np.float32))
        self.add("gain",f["gain"].astype(np.float32))
        self.add("pre",f["preaccepted"].astype(np.float32));self.add("raw_filled",f["delivered"][:,8:].astype(np.float32))
        self.add("parts_filled",f["delivered"][:,:8].astype(np.float32));self.add("draw",f["draws"].astype(np.float32))
        self.worst=max(self.worst,f["accounting_error"]);self.pos+=m.n
    def finish(self):
        assert self.pos==self.n and self.worst<1e-6
        path=self.root/(self.split+".npz");tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as f:np.savez_compressed(f,**self.arr)
        tmp.replace(path)
        def case_rows(n):return self.arr["case"]==NAMES_CASE.index(n)
        v=self.arr
        normal=v["flow"][case_rows("正常连续经营")]
        assert normal[:,0].mean()>.5 and normal[:,5].mean()>1.
        for low,high in (("原料零价","原料四元"),("新产明显亏损","新产可获毛利")):
            assert v["flow"][case_rows(low),3].mean()>1 and v["flow"][case_rows(low),5].max()<1e-6
            assert v["flow"][case_rows(high),5].mean()>1.
        assert v["flow"][case_rows("库存可折价出售"),5].mean()>1 and v["flow"][case_rows("同价需要新产"),5].max()<1e-6
        return dict(market_periods=self.n,role_periods=9*self.n,sha256=sha(path),max_ledger_error=self.worst,
            normal_output=float(normal[:,0].mean()),valid_supervised_by_stage={s:v[s+"_supervised"].sum(axis=(0,2)).tolist() for s in STAGES},
            case_counts={name:int(case_rows(name).sum()) for name in NAMES_CASE})


def generate(out):
    torch.set_num_threads(1)
    root=out/"教学数据";root.mkdir(exist_ok=True,parents=True)
    meta=dict(source=sha(Path(__file__)),cases=NAMES_CASE,retained_pairs=old.PAIRS,new_pairs=GROUPS,stages=STAGES,
              roles=["银行",*NAMES],flow_columns=FLOW_NAMES,split_design=SPLITS,splits={},
              layout="market period, actor within stage, feature/action; target and behavior differ on forced prefixes")
    for split in SPLITS:
        rec=Storage(root,split);run_batches(split,rec.batch);meta["splits"][split]=rec.finish()
        print(split,rec.pos,"normal output",meta["splits"][split]["normal_output"],flush=True)
        del rec
    write_json(root/"数据字典.json",meta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if any("onedrive" in s.lower() for s in args.output.resolve().parts):raise ValueError("Use a local runtime")
    generate(args.output.resolve())
