"""Paired frozen endpoints, cash attribution and unilateral deviations on held-out paths."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train import sha,stamp,write_json
from firm_exit.run import exclusive_worker
from market import PRICE,Q,TERM,UPFRONT
from market_factorial.long_accounts import TradeReceipts,FIELDS,PART_BOUNDS,RAW_BOUNDS
from market_factorial.long_cases import BIDS
from market_factorial.long_dataset import generate
from market_factorial.long_layout import OPENINGS,OBJECTIVES,config,stream
from market_factorial.long_market import Market
from market_factorial.long_pilot import runtime
from market_factorial.long_policy import Policy,models
from market_factorial.long_run import trial,signature
from market_factorial.long_score import score
from market_factorial.long_teacher import Teacher,opening_view
from market_factorial.spot_eval import atomic_npz

PVS=("dividends","surplus","payout","ocf","paid_interest","ocf_after_interest","gain","draws","paid_principal",
     "inventory_sale","fixed_sale","bank_loss")
TEST_SEED=890377


def opening(cfg,name,n):
    if name not in OPENINGS:
        raise ValueError(name)
    m=Market(cfg,n)
    L,k=m.layout,m.k
    if name in ("half_cash","double_cash","core_cash","middle_cash"):
        if name=="core_cash":
            m.initial[:]=np.repeat([12.,4.,4.,4.],k)
        elif name=="middle_cash":
            m.initial[:]=np.repeat([6.,7.,7.,4.],k)
        else:
            m.initial*=.5 if name=="half_cash" else 2.
        m.cash[:]=m.initial
    elif name=="stock":
        m.stock[:,L.core,:]=.5
        m.stock[:,L.middle,0]=1.
        m.stock[:,L.source,0]=1.
        m.cash-=m.inventory_values()
        np.testing.assert_allclose(m.cash+m.inventory_values(),np.broadcast_to(m.initial,m.cash.shape))
    elif name=="operating12":
        prior=np.random.default_rng(stream(TEST_SEED,5,k))
        instructor=Teacher()
        for _ in range(12):
            m.step(instructor,prior.normal(24.,(4/3)**.5,n))
    return m


class Deviation(Policy):
    def __init__(self,actor,firm):
        super().__init__(actor)
        self.firm=firm
        self.changed=0

    def act(self,s,m,ids,obs,mask):
        a,t=super().act(s,m,ids,obs,mask)
        if self.firm is None:
            return a,t
        j,L,k=self.firm,m.layout,m.k
        if s=="bank" and j>=3*k:
            self.recovery=opening_view(m)["recovery"]
        if (s=="core" and j<k) or (s=="middle" and k<=j<3*k):
            row=j if s=="core" else j-k
            start=0 if s=="core" else 2*k
            cap=m.price_caps[0 if s=="core" else L.block]
            p=a[row,:,start+1::5]
            active=(a[row,:,start::5]>0)&(p>0)
            p[active]=np.maximum(0,p[active]-.25/cap)
            self.changed+=int(active.sum())
        if s=="source" and j>=3*k:
            row=j-3*k
            edges=np.flatnonzero(L.sell==j)
            off=m.offers[:,edges]
            pv=off[:,:,PRICE]*(off[:,:,UPFRONT]+(1-off[:,:,UPFRONT])*self.recovery[:,L.buy[edges]]*.98**off[:,:,TERM])
            reject=(m.stock[:,j,0,None]<=1e-8)&(pv<m.cost[j])&(off[:,:,Q]>0)
            wants=a[row,:,::2]
            self.changed+=int(np.sum(reject&(wants>0)))
            wants[reject]=0.
        return a,t


def assess(actor,cfg,name,n,h,firm=None,attribution=False):
    m=opening(cfg,name,n)
    L,k=m.layout,m.k
    policy=Deviation(actor,firm)
    # All paired arms consume the same ordered price innovations and action noise.
    rng=np.random.default_rng(stream(TEST_SEED,1))
    torch.manual_seed(stream(TEST_SEED,2,k))
    ledger=TradeReceipts(m) if attribution else None
    pv={key:np.zeros((n,L.firms)) for key in PVS}
    bank=np.zeros(n)
    losses=np.zeros((n,L.firms))
    bank_draws=np.zeros_like(losses)
    keyshape=(n,k)
    late=np.zeros(keyshape);last=np.zeros(keyshape);full=np.zeros(keyshape)
    active=np.zeros(n,int)
    vol=np.zeros((n,L.firms),bool);forced=np.zeros_like(vol)
    dates=np.where(m.trading,h+1,0)
    initial_trading=m.trading.copy()
    error=goods_error=0.
    for t in range(h):
        starting_stock=m.stock.copy()
        _,end,f=m.step(policy,rng.normal(m.cfg["price_mean"],m.cfg["price_variance"]**.5,n))
        if ledger is not None:
            ledger.record(m,f,starting_stock)
        product=f["produced"][:,L.core]
        full+=product
        if t>=h//2:
            late+=product
            active+=product.sum(1)>1e-6
        if t>=3*h//4:
            last+=product
        d=cfg["training"]["discount"]**t
        for key in PVS:
            pv[key]+=d*f[key]
        bank+=d*f["bank"]
        losses+=f["bank_loss"]
        bank_draws+=f["draws"]
        died=f["voluntary"]|f["forced"]
        vol|=f["voluntary"];forced|=f["forced"];dates[died]=t+1
        error=max(error,f["accounting_error"])
        # Inventory reconciliation includes units realized by new liquidation estates.
        delivered=f["delivered"]
        parts=delivered[:,:L.block].reshape(n,k,2,k)
        raw=delivered[:,L.block:].reshape(n,2*k,k)
        expected=starting_stock.copy()
        expected[:,L.core]+=parts.sum(3)-product[:,:,None]
        expected[:,L.middle,0]+=raw.sum(2)-f["produced"][:,L.middle]
        expected[:,L.middle,1]+=f["produced"][:,L.middle]-parts.sum(1).reshape(n,2*k)
        expected[:,L.source,0]+=f["produced"][:,L.source]-raw.sum(1)
        expected*=~died[:,:,None]
        goods_error=max(goods_error,float(np.abs(expected-m.stock).max()))
        if end[:,0].all():
            break
    np.testing.assert_allclose(pv["payout"],pv["dividends"]+pv["surplus"],rtol=1e-10,atol=1e-8)
    np.testing.assert_allclose(pv["ocf_after_interest"],pv["ocf"]-pv["paid_interest"],rtol=1e-10,atol=1e-8)
    if max(error,goods_error)>=1e-6:
        raise ArithmeticError((error,goods_error))
    records={**pv,"bank_pv":bank,"bank_loss_total":losses,"loan_drawn_total":bank_draws,
             "late":late/(h-h//2),"last_quarter":last/(h-3*h//4),"full":full/h,"positive_late":active,
             "sustained":active>=int(np.ceil((h-h//2)/2)),"voluntary":vol,"forced":forced,"exit_period":dates,
             "initial_trading":initial_trading,"final_trading":m.trading.copy()}
    if ledger is not None:
        records["trade_groups"]=ledger.bins
    stats=dict(paths=n,periods=h,copies=k,opening=name,late_total=float(records["late"].sum(1).mean()),
        late_per_core=float(records["late"].mean()),last_quarter_per_core=float(records["last_quarter"].mean()),
        sustained_paths=int(records["sustained"].sum()),exit_rate=float((~m.trading).mean()),
        max_ledger_residual=error,max_inventory_residual=goods_error,
        max_attribution_residual=ledger.max_residual if ledger is not None else None,
        target_changed=policy.changed,bank_pv=float(bank.mean()),bank_losses=float(losses.sum(1).mean()),
        firm_pvs={key:dict(zip(L.names,pv[key].mean(0).tolist())) for key in PVS})
    return records,stats


def initial_exam(out,k,seed,paper=None):
    folder=out/"warm"/f"n{k}_s{seed}"
    weight=folder/"initial.pt"
    manifest=json.loads((folder/"finished.json").read_text(encoding="utf8"))
    digest=sha(weight)
    if digest!=manifest["weights"]:
        raise ValueError("Initial exam checkpoint does not match the paired warm-up")
    spec=dict(weights=digest,source=signature("warm"),test_stream=stream(730071,303,k))
    path=folder/"heldout_exam.json"
    with exclusive_worker(folder/"exam.lock"):
        if path.is_file():
            saved=json.loads(path.read_text(encoding="utf8"))
            if saved["spec"]!=spec:
                raise ValueError("Initial exam signature changed")
            return saved["exam"]
        torch.set_num_threads(1)
        cfg=config(k)
        actor,_=models(cfg,seed)
        actor.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["actor"])
        if paper is None:
            paper=generate(cfg,seed,"all","test")
        result=score(actor.eval(),paper)
        write_json(path,dict(spec=spec,exam=result))
        return result


def evaluate(out,k,seed,objective,step,n,h,which=OPENINGS,probes=True):
    torch.set_num_threads(1)
    if h<4 or n<1:
        raise ValueError("Evaluation needs at least one path and four periods")
    run=trial(out,k,seed,objective)
    path=run/f"step_{step:04}.pt"
    official=step==5000 and n==192 and h==2048 and tuple(which)==OPENINGS and probes
    folder=run/("evaluation" if official else f"eval_step{step}_n{n}_h{h}")
    folder.mkdir(parents=True,exist_ok=True)
    spec=dict(weight=sha(path),paths=n,periods=h,step=step,openings=list(which),probes=probes,
              test_seed=TEST_SEED,sources=signature("eval"))
    with exclusive_worker(folder/"worker.lock"):
        if (folder/"spec.json").is_file():
            if json.loads((folder/"spec.json").read_text(encoding="utf8"))!=spec:
                raise ValueError("Frozen evaluation specification changed")
        else:
            write_json(folder/"spec.json",spec)
        if (folder/"finished.json").exists():
            final=json.loads((folder/"finished.json").read_text(encoding="utf8"))
            if all(sha(folder/file)==digest for file,digest in final["artifacts"].items()):
                return final
            raise ValueError("Previously evaluated files changed")
        weights=torch.load(path,map_location="cpu",weights_only=True)
        cfg=weights["cfg"]
        if cfg["objective"]!=objective or cfg["copies"]!=k or weights["seed"]!=seed or weights["update"]!=step:
            raise ValueError("Wrong frozen policy")
        def load_actor():
            a,_=models(cfg,seed)
            a.load_state_dict(weights["actor"])
            return a.eval()
        actor=load_actor()
        check,_=assess(actor,cfg,"base",min(8,n),min(16,h),attribution=True)
        again,_=assess(load_actor(),cfg,"base",min(8,n),min(16,h),attribution=True)
        for key in check:
            np.testing.assert_array_equal(check[key],again[key])
        paper=generate(cfg,seed,"all","test")
        write_json(folder/"exam.json",score(actor,paper))
        write_json(folder/"initial_exam.json",initial_exam(out,k,seed,paper))
        del paper
        artifacts=["exam.json","initial_exam.json"]
        def evaluate_one(tag,name,firm,attribution):
            file=folder/(tag+".npz")
            meta=folder/(tag+".json")
            if not (file.exists() and meta.exists() and json.loads(meta.read_text(encoding="utf8")).get("path_sha")==sha(file)):
                result,stats=assess(actor,cfg,name,n,h,firm,attribution)
                atomic_npz(file,**result)
                write_json(meta,dict(**stats,path_sha=sha(file)))
            artifacts.extend([file.name,meta.name])
            return file
        for name in which:
            evaluate_one(name,name,None,True)
        if probes:
            if "base" not in which:
                raise ValueError("Deviations require a baseline")
            effects={}
            with np.load(folder/"base.npz") as base:
                for i,name in enumerate(actor.layout.names):
                    file=evaluate_one("deviation_"+name,"base",i,False)
                    with np.load(file) as changed:
                        effects[name]={key:float((changed[key][:,i]-base[key][:,i]).mean()) for key in ("payout","ocf_after_interest")}
                        effects[name]["market_late_change"]=float((changed["late"]-base["late"]).sum(1).mean())
            write_json(folder/"deviations.json",effects)
            artifacts.append("deviations.json")
        write_json(folder/"trade_groups.json",dict(fields=FIELDS,parts_bounds=PART_BOUNDS,raw_bounds=RAW_BOUNDS,
            price_bins="right-closed",axes=["component_or_raw","price_bin","had_finished_stock","term_1_to_3"],
            final_row="unclassified receivables at handover",attribution="equal rank proportional by edge and maturity"))
        artifacts.append("trade_groups.json")
        final=dict(finished=stamp(),reload_exact=True,artifacts={name:sha(folder/name) for name in artifacts})
        write_json(folder/"finished.json",final)
        return final


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--copies",type=int,choices=(1,2,3),required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--objective",choices=OBJECTIVES,required=True)
    p.add_argument("--step",type=int,default=5000)
    p.add_argument("--paths",type=int,default=192)
    p.add_argument("--periods",type=int,default=2048)
    p.add_argument("--openings",nargs="+",choices=OPENINGS,default=OPENINGS)
    p.add_argument("--no-probes",action="store_true")
    p.add_argument("--initial-exam-only",action="store_true")
    a=p.parse_args()
    if a.initial_exam_only:
        exam=initial_exam(runtime(a.output),a.copies,a.seed)
        print(a.copies,a.seed,exam["macro"],flush=True)
    else:
        evaluate(runtime(a.output),a.copies,a.seed,a.objective,a.step,a.paths,a.periods,a.openings,not a.no_probes)
