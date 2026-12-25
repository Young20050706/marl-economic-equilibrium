"""Paired ledgers for each topology. Forced contract prefixes are excluded from labels."""
import numpy as np
from market import PRICE,Q,TERM,UPFRONT
from market_factorial import framework_cases as archived, guidance_cases as middle
from market_factorial.long_market import Market
from market_factorial.long_teacher import Teacher

PAIRS = middle.PAIRS+archived.GROUPS
ORDINARY = tuple(name for pair in PAIRS for name in pair)
BIDS = ("核心压价仍成交","核心提价保供","中游压价仍成交","中游提价保供")
CASES = ORDINARY+BIDS+("正常连续经营","策略偏离后复习")
RAW_NAMES = archived.RAW_NAMES
TOL = 1e-8


def base_inputs(cfg,name,ids,seed):
    m = Market(cfg,len(ids))
    group = ORDINARY.index(name)//2
    v = np.stack([np.random.default_rng(np.random.SeedSequence([seed,group,int(i)]))
                  .random(12*m.k+4) for i in ids])
    m.cash[:] *= .87+.5*v[:,:4*m.k]
    start=4*m.k
    m.stock[:,m.layout.middle,0] = np.maximum(0,v[:,start:start+2*m.k]-.7)
    m.stock[:,m.layout.middle,1] = np.maximum(0,v[:,start+2*m.k:start+4*m.k]-.8)
    m.prices[:] = 23+2*v[:,:4]
    m.age[:]=4
    m.history[:,:,:,1]=np.repeat([8.,4.],m.layout.block)
    return m,v


def set_history(m,on):
    m.history[:,:,:,0]=on*1.7
    m.history[:,:,:,4:6]=on*1.5
    m.history[:,:,:,1]=np.repeat([8.,4.],m.layout.block)


def middle_fixture(cfg,name,ids,seed):
    m = Market(cfg,len(ids))
    k,n,L=m.k,m.n,m.layout
    rngs=[np.random.default_rng(np.random.SeedSequence([seed,37,int(i)])) for i in ids]
    total=np.stack([r.uniform(.8,2.3,2*k) for r in rngs])
    weights=np.stack([r.uniform(.23,.77,(k,2*k)) for r in rngs])
    weights[:, ~m.present[:k]] = 0.
    q=weights/weights.sum(1,keepdims=True)*total[:,None,:]
    high=np.stack([r.uniform(7.1,9.35,(k,2*k)) for r in rngs])
    low=np.stack([r.uniform(1.,4.1,(k,2*k)) for r in rngs])
    price=high.copy()
    cod=np.stack([r.uniform(.45,.95,(k,2*k)) for r in rngs])
    term=np.stack([r.integers(0,3,(k,2*k)) for r in rngs])
    m.cash[:,L.core]=np.stack([r.uniform(25,35,k) for r in rngs])
    m.cash[:,L.middle]=3.8*total+np.stack([r.uniform(1,3.5,2*k) for r in rngs])
    m.cash[:,L.source]=np.stack([r.uniform(12,17,k) for r in rngs])
    fix=dict(parts=(q,price,cod,term),no_draw=True,no_bank=True,no_build=True,assembly=1.5)
    if name=="低价亏损":
        price[:]=low
    elif name=="已有足量原料":
        m.stock[:,L.middle,0]=total*1.12
    elif name=="已有足量成品":
        m.stock[:,L.middle,1]=total*1.12
    elif name in ("锁后宽裕","锁后现金紧","固定正预接","固定零预接"):
        fix["intent"]=0. if name=="固定零预接" else 1.
        if name=="锁后现金紧":
            m.cash[:,L.middle]=1.8*total+np.array([r.choice([0.,0.,.12,.3]) for r in rngs])[:,None]
    elif name=="单一来源":
        chosen=np.asarray(ids)%k
        live=np.arange(k)[None,:]==chosen[:,None]
        m.trading[:,L.source]=live
        m.resolved[:,L.source]=~live
        m.cash[:,L.source]*=live
    elif name=="只到部分":
        fix["fill"]=np.array([r.uniform(.2,.65) for r in rngs])
    elif name in ("只接C1","只接C2"):
        live_core=np.flatnonzero(m.present[:k])
        chosen=live_core[(np.asarray(ids)+(name=="只接C2"))%len(live_core)]
        keep=np.arange(k)[None,:]==chosen[:,None]
        if k==1 and name=="只接C2":
            keep[:]=False
        price[:]=np.where(keep[:,:,None],high,low)
    elif name=="没有下游订单":
        q.fill(0)
    m.mask_fixture()
    return m,fix


def fixture(cfg,name,ids,seed):
    if name in middle.LABELS:
        return middle_fixture(cfg,name,ids,seed)
    m,v=base_inputs(cfg,name,ids,seed)
    n,k,layout=m.n,m.k,m.layout
    fix={}; rows=np.arange(n)
    available=np.flatnonzero(m.present)
    target=available[np.asarray(ids)%len(available)]
    peers=np.asarray(ids)%k
    if name in RAW_NAMES:
        m.stock[:,layout.source]=0.;m.cash[:,layout.source]=5.+3*v[:,0,None]
        m.cash[:,layout.middle]=10.+3*v[:,1,None]
        q=np.broadcast_to((.38+.24*v[:,2])[:,None,None],(n,2*k,k)).copy()
        p=np.full_like(q,4.);cod=np.full_like(q,.65);term=np.zeros_like(q,int)
        if name=="原料零价":p.fill(0)
        if name=="新产明显亏损":p[:]=(.35+1.25*v[:,3])[:,None,None]
        if name=="新产可获毛利":p[:]=(2.65+2.4*v[:,3])[:,None,None]
        if name in ("薄利现付","薄利长账期"):
            p.fill(2.12);cod.fill(1 if name=="薄利现付" else 0);term.fill(0 if name=="薄利现付" else 2)
        if name.startswith("四客好价"):
            high=(np.arange(2*k)%2==0);high=high if name.endswith("在前") else ~high
            p[:]=np.where(high[None,:,None],4.,.55)
        if name in ("库存可折价出售","同价需要新产"):
            p.fill(1.48);m.stock[:,layout.source,0]=3. if name=="库存可折价出售" else 0.
        if name in ("原料足额承接","原料现金只够部分"):
            m.cash[:,layout.source]=7. if name=="原料足额承接" else .9
        if name in ("赊销买方有保障","赊销买方短债重","原料货到现付充足","原料靠远期回款","单靠报价高但买方脆弱","同样价款大部分现付"):
            risky=name not in ("赊销买方有保障",)
            if risky:
                m.cash[:,layout.middle]=2.4;m.principal[:,layout.middle]=5.2;m.stock[:,layout.middle,1]=4.
            p.fill(3.);term.fill(2)
            cod.fill(.9 if name in ("原料货到现付充足","同样价款大部分现付") else .1)
        fix.update(raw=(q,p,cod,term),no_draw=True)
    elif name.startswith("缺两种") or name=="已有配套库存":
        m.stock[:,layout.core]=2. if name=="已有配套库存" else 0.
    elif name in ("只缺A件","只缺B件"):
        m.stock[:,layout.core]=0.;m.stock[:,layout.core,1 if name=="只缺A件" else 0]=2.
    elif name in ("一家停业可替代","同品全部停业","缺B且无来源","有B库存可装配"):
        firms=[k] if name=="一家停业可替代" else list(range(k,2*k)) if name=="同品全部停业" else list(range(2*k,3*k))
        m.trading[:,firms]=False;m.resolved[:,firms]=True;m.cash[:,firms]=0.;m.stock[:,firms]=0.
        m.stock[:,layout.core]=0.
        if name=="有B库存可装配":m.stock[:,layout.core,1]=1.
    elif name in ("核心现金充足","核心现金紧张","终端历史较好","终端历史较低"):
        if name in ("核心现金充足","核心现金紧张"):m.cash[:,layout.core]=16. if name=="核心现金充足" else 1.5
        else:m.prices[:]=26.5 if name=="终端历史较好" else 19.
        fix["no_draw"]=True
    elif name in ("授信有偿债缓冲","授信有短债压力","应收本期回款","应收隔期回款","银行尚有足额空间","银行剩余额度紧张"):
        if name in ("应收本期回款","应收隔期回款"):
            target=k+np.asarray(ids)%(3*k)
            for i,j in enumerate(target):
                edge=np.flatnonzero(layout.sell==j)[0];m.ledger[i,edge,0 if name=="应收本期回款" else 2]=6.
        m.cash[rows,target]=4.;m.principal[rows,target]=2. if name=="授信有偿债缓冲" else 7.
        m.old_rate[rows,target]=.03
        m.stock[rows,target,0]=8.
        if name in ("银行尚有足额空间","银行剩余额度紧张"):
            # An unresolved estate is still using bank principal while it awaits a downstream receivable.
            other=k+(target+1)%(3*k)
            other=np.where(other==target,k+(other-k+1)%(3*k),other)
            for i,j in enumerate(other):
                edge=np.flatnonzero(layout.sell==j)[0];m.ledger[i,edge,2]+=2.
            m.trading[rows,other]=False;m.resolved[rows,other]=False
            m.cash[rows,other]=0;m.stock[rows,other]=0;m.fixed[rows,other]=0
            m.estate_p[rows,other]=(.82*m.cap) if name=="银行剩余额度紧张" else 1.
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
            j=k*layer+peers
            if layer == 0:
                available_core=np.flatnonzero(m.present[:k])
                j=available_core[np.asarray(ids)%len(available_core)]
            m.cash[rows,j]=.55 if name=="无偿债来源退出" else 6.
            m.stock[rows,j]=0.;m.principal[rows,j]=15. if name=="无偿债来源退出" else 1.
    elif name in ("近期销路好可备货","近期无销路少备货","库存已足暂停备货","库存薄且有销路"):
        set_history(m,0. if name=="近期无销路少备货" else 1.)
        m.stock[:,layout.middle,0]=2.;m.stock[:,layout.middle,1]=0.;m.stock[:,layout.source,0]=0.
        if name=="库存已足暂停备货":
            m.stock[:,layout.middle,1]=2.;m.stock[:,layout.source,0]=2.
        m.cash[:,k:]=9.;fix["no_orders"]=True
    elif name in ("早兑折扣小","早兑折扣大","现金充裕提前付旧账","资金紧保留采购款"):
        m.ledger[:,:,2]=1.+v[:,0,None]*.4
        m.cash[:,:3*k]=2. if name=="资金紧保留采购款" else 14.
        fix["no_draw"]=True
        if name in ("早兑折扣小","早兑折扣大"):
            fix["discount"]=.01 if name=="早兑折扣小" else .095
    elif name in ("有现金盈余可分红","现金需留作加工"):
        m.stock[:,layout.middle,1]=4.;m.stock[:,layout.source,0]=5.;m.stock[:,layout.core]=3.
        m.cash[:]=14. if name=="有现金盈余可分红" else 2.
        if name=="现金需留作加工":
            m.stock[:,layout.core,1]=0.
            # Further receivables make legal dividend capacity positive even for a cash-poor company.
            m.ledger[:,layout.block:,2]=1.25
        fix.update(no_orders=True,no_draw=True,no_build=True)
    m.mask_fixture()
    return m,fix



class Lesson:
    needs_obs=True

    def __init__(self,fix=None,student=None,mix=None):
        self.fix,self.student,self.mix=fix or {},student,mix
        self.teacher=Teacher()
        self.data={}

    def act(self,s,m,ids,obs,mask):
        L,k=m.layout,m.k
        a,t=self.teacher.actions(s,m,mask)
        b,u=a.copy(),t.copy()
        if self.student is not None:
            sa,st=self.student.act(s,m,ids,obs,mask)
            rows=slice(None) if self.mix is None else self.mix
            b[:,rows]=sa[:,rows]
            u[:,rows]=st[:,rows]
        valid=mask.copy()
        fix=self.fix
        if (s=="finance" and fix.get("no_draw")) or (s=="operations" and fix.get("no_build")) or (s in ("bank","exit") and fix.get("no_bank")):
            b.fill(0)
            valid.fill(False)
        if s=="assembly" and "assembly" in fix:
            b.fill(fix["assembly"])
            valid.fill(False)
        if s=="intent" and "intent" in fix:
            b[:,:,::2]=fix["intent"]
            valid[:,:,::2]=False
        if s=="bank" and "rate" in fix:
            b[:,:,:L.firms]=1.
            b[:,:,L.firms:]=fix["rate"]/m.cfg["max_contract_rate"]
            valid.fill(False)
        if s=="source" and "fill" in fix:
            b[:,:,::2]*=fix["fill"][None,:,None]
            valid[:,:,::2]=False
        if s in ("core","middle"):
            count=L.categories[s]
            start=0 if s=="core" else 2*k
            forced=fix.get("parts" if s=="core" else "raw")
            for j in range(count):
                col=start+5*j
                if fix.get("no_orders"):
                    b[:,:,col:col+3]=0
                    valid[:,:,col:col+3]=False
                    valid[:,:,L.width[s]+j]=False
                if forced is not None:
                    req,price,cod,term=forced
                    b[:,:,col]=req[:,:,j].T
                    b[:,:,col+1]=price[:,:,j].T/m.price_caps[0 if s=="core" else L.block]
                    b[:,:,col+2]=cod[:,:,j].T
                    u[:,:,j]=term[:,:,j].T
                    valid[:,:,col:col+3]=False
                    valid[:,:,L.width[s]+j]=False
                if "discount" in fix:
                    b[:,:,col+3]=1.
                    b[:,:,col+4]=fix["discount"]/.1
                    valid[:,:,col+3:col+5]=False
                valid[:,:,col+1:col+3]&=(a[:,:,col]>TOL)[:,:,None]
                valid[:,:,col+4]&=a[:,:,col+3]>TOL
                valid[:,:,L.width[s]+j]&=(a[:,:,col]>TOL)&(a[:,:,col+2]<1.)
        if s=="bank":
            valid[:,:,L.firms:]&=a[:,:,:L.firms]>.001
        self.data[s]=(obs,a,valid,t,mask)
        return b*mask[:,:,:L.width[s]],u
