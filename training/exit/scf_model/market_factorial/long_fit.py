"""Independent three-stage behavior cloning, development selection and paired initialization."""
import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train import sha,save_torch,write_json,stamp
from firm_exit.run import exclusive_worker
from market_factorial.long_cases import BIDS,ORDINARY,RAW_NAMES,middle
from market_factorial.long_dataset import generate
from market_factorial.long_layout import PHASES,config,stream
from market_factorial.long_market import Market
from market_factorial.long_pilot import runtime
from market_factorial.long_policy import Policy,models
from market_factorial.long_score import score


FOCUS={
    "bank":("授信有偿债缓冲","授信有短债压力","应收本期回款","应收隔期回款","有抵押且有近期现金","有抵押但短债无来源","银行剩余额度紧张"),
    "exit":("企业有净资产继续","无偿债来源退出"),
    "finance":("企业有周转缺口","企业自有现金足","周转贷款利率低","周转贷款利率高","应收本期回款","应收隔期回款"),
    "core":("缺两种零件","已有配套库存","只缺A件","只缺B件","一家停业可替代","同品全部停业","核心现金充足","核心现金紧张","现金充裕提前付旧账","资金紧保留采购款"),
    "assembly":("缺B且无来源","有B库存可装配","同品全部停业","缺两种零件","核心现金紧张"),
    "intent":("有毛利","低价亏损","只接C1","只接C2","早兑折扣小","早兑折扣大"),
    "middle":middle.LABELS,
    "confirm":("足量到货","只到部分","锁后宽裕","锁后现金紧","已有足量成品"),
    "source":tuple(sorted(RAW_NAMES))+("早兑折扣小","早兑折扣大"),
    "operations":("近期销路好可备货","近期无销路少备货","库存已足暂停备货","库存薄且有销路"),
    "dividends":("有现金盈余可分红","现金需留作加工"),
}


def stage_loss(actor,s,x,y,mask,term):
    mu,sd,logits=actor.parameters_at(s,x)
    if s=="exit":
        pos=mask&(y>.5);neg=mask&~pos
        epos=F.smooth_l1_loss(mu,torch.full_like(mu,4.5),reduction="none")
        eneg=F.smooth_l1_loss(mu,torch.full_like(mu,-9.8),reduction="none")
        return .60*(epos*pos).sum()/pos.sum().clamp_min(1)+.80*(eneg*neg).sum()/neg.sum().clamp_min(1)
    k=actor.layout.copies
    w=actor.layout.width[s];active=mask[:,:,:w]
    positive=getattr(actor,"positive_"+s)
    margin=2.1 if s=="source" else 1.65
    goal=torch.where(y<1e-8,-margin*sd.detach(),y)
    goal=torch.where((y>=1-1e-7)&~positive,1+1.35*sd.detach(),goal)
    def mse(cols):
        a=active[:,:,cols];err=(mu[:,:,cols]-goal[:,:,cols]).square()
        return (a*err).sum()/a.sum().clamp_min(1)
    if s=="bank":return mse(slice(0,4*k))+.3*mse(slice(4*k,None))
    if s=="source":return 1.8*mse(slice(0,None,2))+.4*mse(slice(1,None,2))
    if s=="intent":return 1.15*mse(slice(0,None,2))+.35*mse(slice(1,None,2))
    if logits is None:return mse(slice(None))
    start,n=(0,2*k) if s=="core" else (2*k,k)
    cols=[start+5*i for i in range(n)]
    loss=1.8*mse(cols)+.6*mse([j+i for j in cols for i in (1,2)])+.22*mse([j+i for j in cols for i in (3,4)])
    v=mask[:,:,w:];ce=-F.log_softmax(logits,-1).gather(-1,term.long().unsqueeze(-1)).squeeze(-1)
    return loss+.035*(ce*v).sum()/v.sum().clamp_min(1)



def dev_output(actor,cfg):
    m=Market(cfg,40)
    policy=Policy(actor)
    base=stream(930021,88,m.k)
    rng=np.random.default_rng(base)
    total=0.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(base+1)
        for t in range(128):
            _,_,flow=m.step(policy,rng.normal(24.,(4/3)**.5,m.n))
            if t>=64:
                total+=flow["produced"][:,m.layout.core].sum()
    return float(total/(64*m.n*m.present[m.layout.core].sum()))


def grade(actor,cfg,dev):
    cpu=copy.deepcopy(actor).cpu().eval()
    tests=score(cpu,dev)
    q=dev_output(cpu,cfg)
    raw=[tests["details"][key]["rate"] or 0 for key in ("free_or_loss_refusal","four_yuan_accept")]
    bids=[tests["bids"][key]["rate"] or 0 for key in BIDS]
    values=raw+[tests["macro"],q]+bids
    thresholds=[.9,.75,.75,.2]+[.75]*len(bids)
    ratios=np.divide(values,thresholds)
    passed=bool(tests["coverage"] and min(ratios)>=1.)
    return dict(passed=passed,dev_output_per_core=q,exam=tests,
                rank=[int(passed),float(np.minimum(ratios,1).mean()),float(min(ratios)),float(np.mean(raw+bids))])


def optimize(actor,opt,paper,rng,phase,steps,device,callback=None):
    stages=("intent","middle","confirm") if phase=="middle" else PHASES
    normal=np.flatnonzero(paper.rows(("正常连续经营","策略偏离后复习")))
    focus={s:np.flatnonzero(paper.rows(FOCUS[s])) for s in stages}
    picks={s:np.flatnonzero(paper.rows(BIDS[:2] if s=="core" else BIDS[2:])) for s in ("core","middle")}
    for step in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        shared=rng.integers(len(paper.case),size=24)
        for s in stages:
            rows=[shared]
            if normal.size:
                rows.append(rng.choice(normal,20))
            if focus[s].size:
                rows.append(rng.choice(focus[s],44))
            if len(rows)==1:
                rows.append(rng.integers(len(paper.case),size=32))
            nbase=sum(len(x) for x in rows)
            with_bids=s in picks and phase=="all"
            if with_bids:
                rows.append(rng.choice(picks[s],40))
            ix=np.concatenate(rows)
            x=paper.tensor(s,"obs",ix,device)
            y=paper.tensor(s,"target",ix,device)
            mask=paper.tensor(s,"supervised",ix,device)
            terms=paper.tensor(s,"term",ix,device) if s in actor.layout.categories else None
            loss=stage_loss(actor,s,x,y,mask,terms)
            if with_bids:
                cols=slice((0 if s=="core" else 2*actor.layout.copies)+1,actor.layout.width[s],5)
                mu=actor.parameters_at(s,x[:,nbase:])[0][:,:,cols]
                valid=mask[:,nbase:,cols]
                diff=(mu-y[:,nbase:,cols])*(16. if s=="core" else 8.)
                loss+=1.8*(F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction="none",beta=.15)*valid).sum()/valid.sum().clamp_min(1)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),4.,error_if_nonfinite=True)
        opt.step()
        if callback is not None and step%400==0 and callback(step):
            break


def fit(out,k,seed,device,development=False):
    out=runtime(out)
    folder=(development_root(out) if development else out/"warm")/f"n{k}_s{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    with exclusive_worker(folder/"worker.lock"):
        return _fit(folder,k,seed,device,development)


def development_root(out):
    import hashlib
    from market_factorial.long_run import signature
    version=hashlib.sha256(json.dumps(signature("warm"),sort_keys=True).encode()).hexdigest()[:12]
    return out/"development"/version


def _fit(folder,k,seed,device,development,study_cfg=None):
    from market_factorial.long_run import signature
    source=signature("warm")
    if (folder/"finished.json").is_file():
        recorded=json.loads((folder/"finished.json").read_text(encoding="utf8"))
        if recorded["sources"]!=source or recorded["weights"]!=sha(folder/"initial.pt"):
            raise ValueError(f"Warm-up provenance mismatch in {folder}")
        return recorded
    torch.set_num_threads(1)
    cfg=config(k) if study_cfg is None else study_cfg
    actor,critic=models(cfg,seed)
    actor.to(device)
    for name,param in actor.named_parameters():
        param.requires_grad_(not name.startswith("std_log."))
    rng=np.random.default_rng(stream(seed,13,k))
    opt=torch.optim.Adam([p for p in actor.parameters() if p.requires_grad],lr=.0012,foreach=True)
    phasefile=folder/"foundation.pt"
    if phasefile.exists():
        snap=torch.load(phasefile,map_location="cpu",weights_only=False)
        if snap["sources"]!=source:
            raise ValueError("Warm-up phases have different sources")
        actor.load_state_dict(snap["actor"])
        opt.load_state_dict(snap["optimizer"])
        rng.bit_generator.state=snap["rng"]
    else:
        for phase,steps in (("normal",360),("middle",780)):
            paper=generate(cfg,seed,phase)
            optimize(actor,opt,paper,rng,phase,steps,device)
            print(phase,k,seed,steps,flush=True)
            del paper
        save_torch(phasefile,dict(actor=actor.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,sources=source))
    partner=copy.deepcopy(actor).cpu().eval()
    paper=generate(cfg,seed,"all",actor=partner)
    dev=generate(cfg,seed,"all","dev",actor=partner)
    write_json(folder/"price_cases_dev.json",dev.bargains)
    write_json(folder/"data.json",dict(train_counts={n:len(ids) for n,ids in paper.rows_by_name.items()},
               train_seed=stream(seed,103,k),dev_seed=stream(730071,203,k),roles=4*k+1,source=source))
    best=None
    log=[]
    begin=time.monotonic()
    def check(step):
        nonlocal best
        scores=grade(actor,cfg,dev)
        item=dict(step=step,**scores)
        log.append(item)
        write_json(folder/"development_curve.json",log)
        if best is None or scores["rank"]>best["rank"]:
            best=item
            save_torch(folder/"initial.pt",dict(actor={n:p.detach().cpu() for n,p in actor.state_dict().items()},
                critic=critic.state_dict(),cfg=cfg,seed=seed,update=0,supervised_step=step))
        print(k,seed,step,"pass",item["passed"],"macro",round(scores["exam"]["macro"],3),
              "output",round(scores["dev_output_per_core"],3),"bids",
              [round(v["rate"] or 0,3) for v in scores["exam"]["bids"].values()],flush=True)
        return step>=2400 and best["passed"]
    optimize(actor,opt,paper,rng,"all",4000,device,check)
    saved=dict(copies=k,seed=seed,device=device,development=development,chosen_step=best["step"],
               gate=best["passed"],rank=best["rank"],exam=best["exam"],dev_output_per_core=best["dev_output_per_core"],
               weights=sha(folder/"initial.pt"),sources=source,finished=stamp(),all_stage_seconds=time.monotonic()-begin)
    write_json(folder/"finished.json",saved)
    return saved


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--copies",type=int,required=True,choices=(1,2,3))
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--development",action="store_true")
    a=p.parse_args()
    fit(a.output,a.copies,a.seed,a.device,a.development)
