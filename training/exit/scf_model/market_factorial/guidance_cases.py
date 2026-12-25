"""Paired, stage-local demonstrations for the original spot-delivery D45 environment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from market import PRICE, Q, TERM, UPFRONT
from market_factorial.economy import NAMES, safe_ratio
from market_factorial.spot_market import SpotMarket
from market_factorial.spot_train import WIDTHS, config

PAIRS = (
    ("有毛利", "低价亏损"), ("缺原料", "已有足量原料"), ("缺成品", "已有足量成品"),
    ("锁后宽裕", "锁后现金紧"), ("固定正预接", "固定零预接"), ("双来源", "单一来源"),
    ("足量到货", "只到部分"), ("只接C1", "只接C2"), ("没有下游订单", "恢复下游订单"))
LABELS = tuple(s for pair in PAIRS for s in pair)
NORMAL = "连续经营"
STAGES = ("intent","middle","confirm")
PRICE_X, CASH_SHARE_X = 4., .5
TRAIN_SEED, DEV_SEED, TEST_SEED = 2612013101,2612013201,2612013301
SPLITS = {"train":(TRAIN_SEED,192,64,24), "dev":(DEV_SEED,40,16,16), "test":(TEST_SEED,64,24,20)}
COLUMNS = ("C1订量","C2订量","C1价格","C2价格","账面现金","原有原料","原有成品","预接C1","预接C2",
           "锁定加工费","锁后自由现金","向X1订料","向X2订料","X1原料实交","X2原料实交",
           "终确给C1","终确给C2","零件实交合计","本期净权益收益")


def case_inputs(block_ids,seed):
    """Every pair uses the same underlying quantities, terms and initial endowments."""
    n=len(block_ids)*len(LABELS)
    data={name:np.empty((n,)+shape) for name,shape in
          (("q",(2,4)),("price",(2,4)),("cod",(2,4)),("term",(2,4)),
           ("cash",(8,)),("stock",(8,2)),("live_x",(2,)),("fill",(2,)))}
    data["case"]=np.tile(np.arange(len(LABELS)),len(block_ids))
    data["block"]=np.repeat(np.asarray(block_ids),len(LABELS))
    data["fixed_intent"]=np.full(n,-1.)
    for j,block in enumerate(block_ids):
        rng=np.random.default_rng(np.random.SeedSequence([seed,int(block)]))
        total=rng.uniform(.8,2.3,4)
        c1=rng.uniform(.23,.77,4)
        quantities=np.stack((total*c1,total*(1-c1)))
        high=rng.uniform(7.1,9.35,(2,4)); low=rng.uniform(1.,4.1,(2,4))
        cod=rng.uniform(.45,.95,(2,4)); term=rng.integers(0,3,(2,4))
        balances=np.r_[rng.uniform(25,35,2),3.8*total+rng.uniform(1.,3.5,4),rng.uniform(12,17,2)]
        warehouse=np.zeros((8,2))
        missing_x=int(rng.integers(2)); partial=float(rng.uniform(.2,.65))
        tight_spare=float(rng.choice([0.,0.,.12,.3]))
        for i,name in enumerate(LABELS):
            row=j*len(LABELS)+i
            q=quantities.copy(); price=high.copy(); cash=balances.copy(); stock=warehouse.copy()
            live=np.ones(2); fill=np.ones(2)
            if name=="低价亏损":
                price[:]=low
            elif name=="已有足量原料":
                stock[2:6,0]=total*1.12
            elif name=="已有足量成品":
                stock[2:6,1]=total*1.12
            elif name in ("锁后宽裕","锁后现金紧","固定正预接","固定零预接"):
                data["fixed_intent"][row]=0. if name=="固定零预接" else 1.
                if name=="锁后现金紧":
                    cash[2:6]=1.8*total+tight_spare
            elif name=="单一来源":
                live[missing_x]=0
                cash[6+missing_x]=0
            elif name=="只到部分":
                fill[:]=partial
            elif name in ("只接C1","只接C2"):
                price[1 if name=="只接C1" else 0]=low[1 if name=="只接C1" else 0]
            elif name=="没有下游订单":
                q[:]=0
            for key,value in (("q",q),("price",price),("cod",cod),("term",term),("cash",cash),
                              ("stock",stock),("live_x",live),("fill",fill)):
                data[key][row]=value
    return data


def middle_teacher(stage,m,mask):
    """Use local incoming contracts, own balances/inventories and observable supplier eligibility."""
    a=np.zeros((4,m.n,WIDTHS[stage])); terms=np.zeros((4,m.n,2 if stage=="middle" else 0),int)
    cost=m.cost[2:6]
    finished=m.stock[:,2:6,1]; inputs=m.stock[:,2:6,0]
    if stage=="intent":
        incoming=m.offers[:,:8].reshape(m.n,2,4,6)
        pv=incoming[:,:,:,PRICE]*(incoming[:,:,:,UPFRONT]+
            (1-incoming[:,:,:,UPFRONT])*m.config["training"]["discount"]**incoming[:,:,:,TERM])
        raw_pv=PRICE_X*(CASH_SHARE_X+(1-CASH_SHARE_X)*m.config["training"]["discount"])
        attractive=pv>=raw_pv+cost+.15
        demand=incoming[:,:,:,Q]*attractive
        cash=m.cash[:,2:6]
        raw_cash=PRICE_X*CASH_SHARE_X
        can_make=np.minimum(cash/cost,(cash+raw_cash*inputs)/(cost+raw_cash))
        can_make=np.where(m.trading[:,6:].any(1)[:,None],can_make,np.minimum(inputs,cash/cost))
        ratio=np.minimum(1.,safe_ratio(finished+can_make,demand.sum(1)))
        a[:,:,::2]=(attractive*ratio[:,None,:]).transpose(2,0,1)
        a[:,:,1::2]=1.
    elif stage=="middle":
        need=np.maximum(0.,m.intent.sum(1)-finished-inputs)
        free=np.maximum(0.,m.cash[:,2:6]-m.locked[:,2:6])
        quantity=np.minimum(need,free/(PRICE_X*CASH_SHARE_X)).T
        live=mask[:,:,[4,9]]
        shares=live/np.maximum(1,live.sum(2,keepdims=True))
        for k,index in enumerate((4,9)):
            a[:,:,index]=quantity*shares[:,:,k]
            a[:,:,index+1]=PRICE_X/m.price_caps[8]
            a[:,:,index+2]=CASH_SHARE_X
    else:
        cap=finished+np.minimum(inputs,m.locked[:,2:6]/cost)
        frac=np.minimum(1.,safe_ratio(cap,m.intent.sum(1)))
        a[:]=frac.T[:,:,None]
    return a*mask[:,:,:a.shape[-1]],terms


def label_mask(stage,valid,a,forced):
    width=WIDTHS[stage]; selected=np.zeros_like(valid)
    if stage=="intent":
        selected[:,:,[0,2]]=valid[:,:,[0,2]] & (~forced)[None,:,None]
    elif stage=="confirm":
        selected[:]=valid
    else:
        for k,start in enumerate((4,9)):
            selected[:,:,start]=valid[:,:,start]
            positive=a[:,:,start]>1e-8
            selected[:,:,start+1:start+3]=valid[:,:,start+1:start+3] & positive[:,:,None]
            selected[:,:,width+k]=valid[:,:,width+k] & positive
    return selected


class CasesPolicy:
    needs_obs=True

    def __init__(self,terms=None,student=None,behavior_seed=0,capture=True):
        self.fixture=terms
        self.student=student
        self.capture=capture
        self.samples={}
        self.before=None
        self.generator=torch.Generator().manual_seed(behavior_seed)

    def learner_action(self,s,obs,mask):
        with torch.no_grad():
            mean,sd,logits=self.student.parameters_at(s,torch.from_numpy(obs))
            raw=mean+sd*torch.randn(mean.shape,generator=self.generator)
            valid=torch.from_numpy(mask)
            a=torch.where(getattr(self.student,"positive_"+s),raw.clamp_min(0),raw.clamp(0,1))*valid[:,:,:WIDTHS[s]]
            if logits is None:
                return a.numpy(),np.zeros((*a.shape[:2],0),int)
            u=torch.rand(logits.shape,generator=self.generator).clamp_(1e-7,1-1e-7)
            t=(logits-(-u.log()).log()).argmax(-1)
            for k,i in enumerate((4,9)):
                on=a[:,:,i]>0
                a[:,:,i+1:i+3]*=on[:,:,None]
                a[:,:,i+4]*=a[:,:,i+3]>0
                t[:,:,k]*=valid[:,:,WIDTHS[s]+k]&on&(a[:,:,i+2]<1.)
            return a.numpy(),t.numpy()

    def act(self,s,m,ids,obs,mask):
        n=m.n; width=WIDTHS[s]
        if s in STAGES:
            target,t=middle_teacher(s,m,mask)
            forced=(self.fixture["fixed_intent"]>=0 if self.fixture is not None else np.zeros(n,bool))
            action,terms=(target.copy(),t) if self.student is None else self.learner_action(s,obs,mask)
            if s=="intent":
                self.before=(m.cash[:,2:6].copy(),m.stock[:,2:6].copy())
                if forced.any():
                    action[:,forced,::2]=self.fixture["fixed_intent"][forced][None,:,None]
            if self.capture:
                self.samples[s]=(obs.copy(),target.astype(np.float32),label_mask(s,mask,target,forced),t.astype(np.int8),
                                 mask.copy(),(action*mask[:,:,:width]).astype(np.float32))
            return action,terms
        a=np.zeros((len(ids),n,width));t=np.zeros((len(ids),n,4 if s=="core" else 0),int)
        if s=="core":
            if self.fixture is not None:
                q,price,cod=(self.fixture[k] for k in ("q","price","cod"));t=self.fixture["term"].transpose(1,0,2).astype(int)
            else:
                # A matched target for one A and one B per finished unit; each C budgets its own cash.
                goal=np.minimum(1.,m.cash[:,:2]/12.)
                missing=np.maximum(0.,goal[:,:,None]-m.stock[:,:2])
                sellers=m.trading[:,2:6].reshape(n,1,2,2)
                q=(missing[:,:,:,None]*sellers/np.maximum(1,sellers.sum(3,keepdims=True))).reshape(n,2,4)
                price=np.full_like(q,8.);cod=np.full_like(q,.5)
            for k in range(4):
                col=5*k
                a[:,:,col]=q[:,:,k].T
                a[:,:,col+1]=price[:,:,k].T/16.
                a[:,:,col+2]=cod[:,:,k].T
        elif s=="source":
            o=m.offers[:,8:].reshape(n,4,2,6)
            pv=o[:,:,:,PRICE]*(o[:,:,:,UPFRONT]+(1-o[:,:,:,UPFRONT])*m.config["training"]["discount"]**o[:,:,:,TERM])
            willingness=(pv>=m.cost[6:]+.1).astype(float)
            if self.fixture is not None:
                willingness*=self.fixture["fill"][:,None,:]
            a[:,:,::2]=willingness.transpose(2,0,1)
            a[:,:,1::2]=1.
        elif s=="assembly":
            a[:,:,0]=1.5 if self.fixture is not None else .5
        elif s=="dividends":
            a.fill(.8)
        return a,t


def case_market(inp):
    m=SpotMarket(config(),len(inp["case"]))
    m.cash[:]=inp["cash"]; m.stock[:]=inp["stock"]
    m.trading[:,6:]=inp["live_x"].astype(bool)
    m.resolved[:,6:]=~m.trading[:,6:]
    return m


def economy_log(m,fl,p):
    q=fl["ordered"][:,:8].reshape(m.n,2,4)
    price=m.offers[:,:8,PRICE].reshape(m.n,2,4)
    pre=fl["preaccepted"].reshape(m.n,2,4)
    buy=fl["ordered"][:,8:].reshape(m.n,4,2); raw=fl["delivered"][:,8:].reshape(m.n,4,2)
    done=fl["delivered"][:,:8].reshape(m.n,2,4)
    cash,stock=p.before
    cols=(q[:,0],q[:,1],price[:,0],price[:,1],cash,stock[:,:,0],stock[:,:,1],pre[:,0],pre[:,1],
          fl["locked_at_intent"],fl["free_at_intent"],buy[:,:,0],buy[:,:,1],raw[:,:,0],raw[:,:,1],
          done[:,0],done[:,1],done.sum(1),fl["gain"][:,2:6])
    return np.stack(cols,axis=2).astype(np.float32)


class Recorder:
    def __init__(self):
        self.tables={};self.cases=[];self.blocks=[];self.periods=[];self.ledgers=[];self.output=[];self.errors=[]

    def add(self,policy,m,fl,case,block,period):
        for stage,values in policy.samples.items():
            for key,val in zip(("obs","target","supervised","term","valid","behavior"),values):
                self.tables.setdefault(stage+"_"+key,[]).append(val)
        self.cases.append(case);self.blocks.append(block);self.periods.append(period)
        self.ledgers.append(economy_log(m,fl,policy));self.output.append(fl["produced"][:,:2].sum(1))
        self.errors.append(fl["accounting_error"])

    def finish(self):
        d={name:np.concatenate(rows,axis=1) for name,rows in self.tables.items()}
        for k,rows in (("case",self.cases),("block",self.blocks),("period",self.periods),
                       ("ledger",self.ledgers),("core_output",self.output)):
            d[k]=np.concatenate(rows)
        d["max_ledger_error"]=np.array(max(self.errors))
        return d


def build_data(split,student=None,include_normal=True,capture=True):
    seed,blocks,paths,horizon=SPLITS[split];rec=Recorder()
    for first in range(0,blocks,16):
        inp=case_inputs(range(first,min(first+16,blocks)),seed)
        m=case_market(inp);p=CasesPolicy(inp,student,seed+first+301,capture)
        _,_,f=m.step(p,np.full(m.n,24.))
        rec.add(p,m,f,inp["case"],inp["block"],np.ones(m.n,int))
    if include_normal:
        m=SpotMarket(config(),paths);p=CasesPolicy(None,student,seed+401,capture)
        rng=np.random.default_rng(seed+402)
        for j in range(horizon):
            _,_,f=m.step(p,rng.normal(24.,(4/3)**.5,paths))
            rec.add(p,m,f,np.full(paths,len(LABELS)),np.arange(paths),np.full(paths,j+1))
    return rec.finish()


def check_data(d):
    assert d["max_ledger_error"]<1e-6
    ledger=d["ledger"]
    assert np.abs(ledger[:,:,4]-ledger[:,:,9]-ledger[:,:,10]).max()<1e-4
    for name in ("有毛利","低价亏损","已有足量原料","已有足量成品","固定零预接","锁后现金紧","只到部分"):
        v=ledger[d["case"]==LABELS.index(name)]
        raw=v[:,:,[11,12]].sum(2);parts=v[:,:,17]
        if name in ("有毛利","只到部分"):
            assert raw.mean()>.25 and parts.mean()>.15
        if name in ("低价亏损","已有足量原料","已有足量成品","固定零预接"):
            assert raw.max()<1e-5
        if name in ("已有足量原料","已有足量成品"):
            assert parts.mean()>.5
        if name=="锁后现金紧":
            assert (2*raw<=v[:,:,10]+1e-5).all()
    a=ledger[d["case"]==LABELS.index("足量到货")];b=ledger[d["case"]==LABELS.index("只到部分")]
    np.testing.assert_allclose(a[:,:,:13],b[:,:,:13])
    assert b[:,:,17].mean()<.8*a[:,:,17].mean()
    if np.any(d["case"]==len(LABELS)):
        assert d["core_output"][d["case"]==len(LABELS)].mean()>.5


def save_examples(d,path):
    with Path(path).open("w",encoding="utf-8-sig",newline="") as fp:
        out=csv.writer(fp);out.writerow(("案例","配对底稿","期","中游企业",*COLUMNS))
        for case,name in enumerate(LABELS+(NORMAL,)):
            indices=np.flatnonzero(d["case"]==case)
            for row in indices[:2]:
                for role in range(4):
                    out.writerow((name,int(d["block"][row]),int(d["period"][row]),NAMES[2+role],
                                  *(round(float(x),5) for x in d["ledger"][row,role])))


def generate(out):
    from market_factorial.spot_eval import atomic_npz
    from train import sha,write_json
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    description=dict(case_names=LABELS+(NORMAL,),ledger_columns=COLUMNS,teacher_price=PRICE_X,
        cash_on_delivery=CASH_SHARE_X,groups_in_order=PAIRS,
        tensor_layout="obs, valid, target, supervised, term and behavior use [middle role, market period, field]; ledger uses [market period, middle role, field]",
        status="synthetic coaching cases executed in SpotMarket; benchmark counterparties; forced intent targets excluded",
        source_sha256=sha(Path(__file__)),splits={})
    for split,(seed,blocks,n,h) in SPLITS.items():
        d=build_data(split);check_data(d)
        file=out/(split+".npz");atomic_npz(file,**d)
        if split=="train":
            save_examples(d,out/"逐笔教学示例.csv")
        case_stats={}
        for j,name in enumerate(LABELS+(NORMAL,)):
            rows=d["case"]==j;ledger=d["ledger"][rows]
            case_stats[name]=dict(markets=int(rows.sum()),mean_intent=float(ledger[:,:,7:9].sum(2).mean()),
                mean_raw_requested=float(ledger[:,:,11:13].sum(2).mean()),mean_parts_delivered=float(ledger[:,:,17].mean()),
                mean_core_output=float(d["core_output"][rows].mean()))
        description["splits"][split]=dict(seed=seed,paired_blocks=blocks,normal_paths=n,normal_periods=h,
            market_periods=len(d["case"]),firm_periods=4*len(d["case"]),sha256=sha(file),
            max_ledger_error=float(d["max_ledger_error"]),by_case=case_stats)
        print(split,len(d["case"]),case_stats[NORMAL],flush=True)
    write_json(out/"dataset.json",description)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True,type=Path)
    generate(p.parse_args().output.resolve())
