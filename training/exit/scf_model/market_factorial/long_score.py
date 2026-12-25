"""Matched, sampled closed-book exams. Positive and negative classes receive equal weight."""
import numpy as np
import torch
from market_factorial.long_cases import BIDS,ORDINARY,RAW_NAMES,middle
from market_factorial.long_layout import PHASES

def sample_actions(actor,s,obs,mask,rng):
    mu,sd,logits=actor.parameters_at(s,obs)
    if s=="exit":
        prob=mu.sigmoid()
        return ((torch.rand(mu.shape,generator=rng)<prob)&mask).float(),prob
    base=s
    raw=mu+sd*torch.randn(mu.shape,generator=rng)
    pos=getattr(actor,"positive_"+base)
    a=torch.where(pos,raw.clamp_min(0),raw.clamp(0,1))*mask[:,:,:mu.shape[-1]]
    if logits is not None:
        start=0 if s=="core" else 2*actor.layout.copies
        for j in range(actor.layout.categories[s]):
            k=start+5*j;a[:,:,k+1:k+3]*=(a[:,:,k]>0)[:,:,None];a[:,:,k+4]*=a[:,:,k+3]>0
    return a,None


@torch.no_grad()
def predictions(actor,d):
    results={}
    for idx,s in enumerate(PHASES):
        rng=torch.Generator().manual_seed(2612025501+idx);data=[];prob=[]
        for start in range(0,len(d.case),160):
            sl=slice(start,start+160)
            a,p=sample_actions(actor,s,d.tensor(s,"obs",sl,"cpu"),d.tensor(s,"valid",sl,"cpu"),rng)
            data.append(a.numpy().swapaxes(0,1))
            if p is not None:prob.append(p.numpy().swapaxes(0,1))
        results[s]=np.concatenate(data)
        if prob:results["exit_probability"]=np.concatenate(prob)
    return results


def fraction(good,mask):
    den=int(mask.sum());num=int((good&mask).sum())
    return {"good":num,"n":den,"rate":num/den if den else None}


def score(actor,d):
    k=actor.layout.copies
    pred=predictions(actor,d);skills={};details={}
    single=d.case<len(ORDINARY)
    def arrays(s,cols):
        return (pred[s][:,:,cols],d.arr[s+"_target"][:,:,cols],d.arr[s+"_supervised"][:,:,cols])
    def pair(name,y,t,valid,hi,lo,ok_hi,ok_lo,rows=None):
        rows=single if rows is None else rows
        sel=valid & rows.reshape((len(rows),)+(1,)*(valid.ndim-1))
        scores=[fraction(ok_hi,sel&hi),fraction(ok_lo,sel&lo)]
        per=[]
        for i in range(valid.shape[1]):
            per.append([fraction(test[:,i],(sel&which)[:,i]) for test,which in ((ok_hi,hi),(ok_lo,lo))])
        skills[name]=dict(positive=scores[0],negative=scores[1],per_actor=per,
            balanced=float(np.mean([x["rate"] for x in scores if x["n"]])) if any(x["n"] for x in scores) else None)
    y,t,v=arrays("bank",list(range(4*k)))
    rows=d.rows(("授信有偿债缓冲","授信有短债压力","应收本期回款","应收隔期回款","有抵押且有近期现金","有抵押但短债无来源"))
    pair("银行授信",y,t,v,t>=.7,t<=.2,y>=.55,y<=.30,rows)
    details["bank_discretionary_refusal"]=fraction(y<=.12,(t<1e-7)&v&rows[:,None,None])
    y,t,v=arrays("exit",[0])
    pair("企业清算",y,t,v,t>.5,t<.5,y>.5,y<.5)
    normal=d.rows(("正常连续经营","策略偏离后复习"))
    z=d.arr["exit_valid"];details["healthy_exit_probability"]=float(pred["exit_probability"][z&normal[:,None,None]&(d.arr["exit_target"]<.5)].mean())
    y,t,v=arrays("finance",[0]);rows=d.rows(("企业有周转缺口","企业自有现金足","周转贷款利率低","周转贷款利率高","应收本期回款","应收隔期回款"))
    pair("周转提款",y,t,v,t>=.35,t<=.001,y>=.25,y<=.15,rows)
    y,t,v=arrays("core",list(range(0,10*k,5)))
    y=y.reshape(-1,k,2,k).sum(3);t=t.reshape(-1,k,2,k).sum(3);v=v.reshape(-1,k,2,k).any(3)
    rows=d.rows(("缺两种零件","已有配套库存","只缺A件","只缺B件","一家停业可替代","同品全部停业","缺B且无来源","有B库存可装配","核心现金充足","核心现金紧张"))
    pair("核心采购",y,t,v,t>=.25,t<1e-7,np.abs(y-t)<=np.maximum(.15,.35*t),y<=.10,rows)
    y,t,v=arrays("assembly",[0]);pair("核心装配",y,t,v,t>=.3,t<1e-7,np.abs(y-t)<=np.maximum(.12,.35*t),y<=.10,rows)
    y,t,v=arrays("intent",list(range(0,2*k,2)));pair("中游预接",y,t,v,t>=.85,t<1e-7,y>=.75,y<=.10)
    y,t,v=arrays("middle",list(range(2*k,7*k,5)));y=y.sum(2);t=t.sum(2);v=v.any(2)
    pair("中游采购",y,t,v,t>=.25,t<1e-7,np.abs(y-t)<=np.maximum(.15,.35*t),y<=.10,
         d.case<len(middle.LABELS))
    y,t,v=arrays("confirm",list(range(k)));pair("中游终确",y,t,v,t>=.95,(t>.05)&(t<.85),y>=.75,np.abs(y-t)<=.20)
    y,t,v=arrays("source",list(range(0,4*k,2)))
    rows=d.rows(tuple(RAW_NAMES));pair("原料接单",y,t,v,t>=.85,t<=.05,y>=.75,y<=.10,rows)
    for name in ("原料零价","原料四元","薄利现付","薄利长账期","库存可折价出售","同价需要新产","原料现金只够部分","赊销买方短债重"):
        sel=v & d.rows((name,))[:,None,None]
        details[name]=dict(teacher=float(t[sel].mean()),actor=float(y[sel].mean()),n=int(sel.sum()))
    details["free_or_loss_refusal"]=fraction(y<=.1,v&(t<=.05)&d.rows(("原料零价","新产明显亏损"))[:,None,None])
    details["four_yuan_accept"]=fraction(y>=.75,v&(t>=.85)&d.rows(("原料四元","新产可获毛利"))[:,None,None])
    y,t,v=arrays("operations",[1]);rr=d.rows(("近期销路好可备货","近期无销路少备货","库存已足暂停备货","库存薄且有销路"))
    pair("自主备货",y,t,v,t>.15,t<1e-7,y>.12,y<=.10,rr)
    y,t,v=arrays("dividends",[0]);rr=d.rows(("有现金盈余可分红","现金需留作加工"))
    pair("股东分红",y,t,v,t>=.5,t<=.05,y>=.4,y<=.15,rr)
    y1,t1,v1=arrays("source",list(range(1,4*k,2)));y2,t2,v2=arrays("intent",list(range(1,2*k,2)))
    comb=lambda a,b:np.concatenate((a.reshape(len(a),-1),b.reshape(len(b),-1)),1)[:,None,:]
    y,t,v=comb(y1,y2),comb(t1,t2),comb(v1,v2)
    rr=d.rows(("早兑折扣小","早兑折扣大"));pair("旧账早兑",y,t,v,t>.9,t<.1,y>.75,y<=.15,rr)
    bids={}
    for name in BIDS:
        s="core" if name.startswith("核心") else "middle"
        start=0 if s=="core" else 2*k
        cap=16. if s=="core" else 8.
        y,t,valid=arrays(s,list(range(start+1,actor.layout.width[s],5)))
        valid &= d.rows((name,))[:,None,None]
        good=(np.abs(y-t)*cap<=.125)
        if "提价" in name:
            good &= y*cap>=(5.91 if s=="core" else 2.075)
        bids[name]=fraction(good,valid)
    complete=all(v["positive"]["n"] and v["negative"]["n"] for v in skills.values())
    return dict(skills=skills,details=details,bids=bids,coverage=bool(complete),
                macro=float(np.mean([v["balanced"] or 0. for v in skills.values()])))
