"""Common-path final markets, delivery-cohort accounts, deviations and exit shocks."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
import torch
from chain_train import SEEDS, FOLD, config, market_digest
from market_factorial.long_layout import stream
from market_factorial.long_market import Market
from market_factorial.long_policy import models, Policy
from market_factorial.long_eval import Deviation
from receipts import Receipts
from train import sha, write_json

PATHS, HORIZON = 192, 2048
TEST_SEED=890377
ARMS=("three","two","exit","two2500")


def npz(path,**records):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**records)
    os.replace(tmp,path)


def load_policy(file,seed,fork=False):
    package=torch.load(file,map_location="cpu",weights_only=not fork)
    weights=package["trainer"]["weights"] if fork else package
    actor,_=models(config(3,"ocf_after_interest"),seed)
    actor.load_state_dict(weights["actor"]); actor.eval()
    return actor


def actor_digest(actor):
    h=hashlib.sha256()
    for name,v in sorted(actor.state_dict().items()):
        h.update(name.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def evaluation_sources():
    parent=Path(__file__).parent
    files=[Path(__file__),parent/"receipts.py",parent/"chain_train.py"]
    files.extend(sorted((parent/"scf_model").rglob("*.py")))
    return {str(p.relative_to(parent)):sha(p) for p in files}


def cfg_for(arm):
    cfg=config(3,"ocf_after_interest")
    if arm!="three":
        cfg["active_cores"]=2
    return cfg


def inventory_residual(m,stocks,f):
    k=m.k; L=m.layout
    p=f["delivered"][:,:L.block].reshape(m.n,k,2,k)
    raw=f["delivered"][:,L.block:].reshape(m.n,2*k,k)
    out=f["produced"]; expected=stocks.copy()
    expected[:,L.core]+=p.sum(3)-out[:,L.core,None]
    expected[:,L.middle,0]+=raw.sum(2)-out[:,L.middle]
    expected[:,L.middle,1]+=out[:,L.middle]-p.sum(1).reshape(m.n,2*k)
    expected[:,L.source,0]+=out[:,L.source]-raw.sum(1)
    died=f["voluntary"]|f["forced"]|f["external_exit"]
    expected*=~died[:,:,None]
    return float(np.max(np.abs(expected-m.stock)))


def simulate(m,policy,prices,groups,horizon,force=False,detail=True):
    """Groups label original delivery periods. Three extra periods settle the last invoices."""
    n=m.n;L=m.layout
    count=int(groups.max())+1
    quantities=np.zeros((count,n,m.k));positive=np.zeros((count,n),int)
    rewards=np.zeros((n,L.firms)); payout=np.zeros_like(rewards)
    exit_events=np.zeros((3,n,L.firms),bool)
    eligible=m.trading[:,2].copy()
    ledger=Receipts(m,count) if detail else None
    maxerr=maxstock=0.
    for day in range(horizon+(max(m.terms) if detail else 0)):
        if day==0 and force:
            m.schedule_core_exit()
        stocks=m.stock.copy() if detail else None
        _,done,flow=m.step(policy,prices[day])
        group=int(groups[day]) if day<horizon else -1
        if day<horizon:
            prod=flow["produced"][:,L.core]
            quantities[group]+=prod
            positive[group]+=prod.sum(1)>1e-6
            rewards+=.98**day*flow["ocf_after_interest"]
            payout+=.98**day*flow["payout"]
            for idx,key in enumerate(("voluntary","forced","external_exit")):
                exit_events[idx]|=flow[key]
        if detail:
            ledger.observe(m,flow,day,group)
            maxstock=max(maxstock,inventory_residual(m,stocks,flow))
        maxerr=max(maxerr,float(flow["accounting_error"]))
        if done[:,0].all():
            break
    if max(maxstock,maxerr)>=1e-6:
        raise ArithmeticError((maxstock,maxerr))
    records=dict(quantities=quantities,positive=positive,reward=rewards,payout=payout,exit_events=exit_events,
                 eligible=eligible,max_ledger=np.array(maxerr),max_inventory=np.array(maxstock))
    if ledger:
        records.update(receipts=ledger.totals,max_attribution=np.array(ledger.max_error),
                       pending_measured=np.array(ledger.verify_runoff()))
    return records


def final_market(out,actor,arm):
    target=out/(arm+".npz")
    prices=np.random.default_rng(stream(TEST_SEED,1)).normal(24.,(4/3)**.5,(HORIZON+3,PATHS))
    groups=(np.arange(HORIZON)>=HORIZON//2).astype(int)
    cfg=cfg_for(arm)
    if not target.exists():
        torch.manual_seed(stream(TEST_SEED,2,3))
        records=simulate(Market(cfg,PATHS),Policy(actor),prices,groups,HORIZON)
        npz(target,**records)
    if arm=="two2500":
        return
    with np.load(target) as f:
        original=f["reward"]
    native=Market(cfg,PATHS)
    for firm in np.flatnonzero(native.present):
        dest=out/f"deviation_{arm}_{native.layout.names[firm]}.npz"
        if dest.exists():
            continue
        torch.manual_seed(stream(TEST_SEED,2,3))
        policy=Deviation(actor,int(firm))
        rec=simulate(Market(cfg,PATHS),policy,prices,groups,HORIZON,detail=False)
        gain=rec["reward"][:,firm]-original[:,firm]
        if policy.changed==0:
            np.testing.assert_allclose(gain,0,atol=1e-9)
        npz(dest,gain=gain,trigger_count=np.array(policy.changed),late_total=rec["quantities"][-1].sum(1)/1024)


def immediate(out,actor):
    if (out/"shock.npz").exists():
        return
    prices=np.random.default_rng(stream(TEST_SEED,401)).normal(24.,(4/3)**.5,(16+128+3,PATHS))
    torch.manual_seed(stream(TEST_SEED,402,3))
    m=Market(cfg_for("three"),PATHS)
    for day in range(16):
        m.step(Policy(actor),prices[day])
    snap=torch.get_rng_state()
    prices=prices[16:]
    data={}
    for label,force in (("control",False),("shock",True)):
        clone=copy.deepcopy(m)
        if market_digest(clone)!=market_digest(m):
            raise AssertionError("Event ledgers are not paired")
        torch.set_rng_state(snap.clone())
        rec=simulate(clone,Policy(actor),prices,np.arange(128),128,force)
        for name,v in rec.items():
            data[label+"_"+name]=v
    np.testing.assert_array_equal(data["control_eligible"],data["shock_eligible"])
    np.testing.assert_array_equal(data["shock_eligible"],data["shock_exit_events"][2,:,2])
    npz(out/"shock.npz",**data)


def evaluate(work,seed):
    torch.set_num_threads(1)
    out=work/"evaluation"/str(seed);out.mkdir(parents=True,exist_ok=True)
    weights={arm:work/("two" if arm=="two2500" else arm)/str(seed)/
             ("step_2500.pt" if arm=="two2500" else "step_5000.pt") for arm in ARMS}
    fork=work/"stem"/str(seed)/"fork_2500.pt"
    code=evaluation_sources()
    inputs=dict(weights={arm:sha(f) for arm,f in weights.items()},fork=sha(fork),paths=PATHS,horizon=HORIZON,
                code=code)
    meta=out/"inputs.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf8"))!=inputs:
        raise ValueError("Evaluation inputs changed; use a fresh evaluation folder")
    write_json(meta,inputs)
    cache=work/"reference_eval"/str(seed)
    if (cache/"verified.json").exists():
        info=json.loads((cache/"verified.json").read_text(encoding="utf8"))
        matched=(info["sources"]==code and info["control"]==actor_digest(load_policy(weights["three"],seed))
                 and info["before_exit"]==actor_digest(load_policy(fork,seed,True)))
        if matched:
            for name,digest in info["files"].items():
                if sha(cache/name)!=digest:
                    raise ValueError("Historical evaluation cache changed")
                shutil.copyfile(cache/name,out/name)
    for arm,file in weights.items():
        final_market(out,load_policy(file,seed),arm)
        print(seed,arm,"evaluated",flush=True)
    immediate(out,load_policy(fork,seed,True))
    write_json(out/"finished.json",dict(seed=seed,inputs=inputs,files={p.name:sha(p) for p in out.glob("*.npz")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    evaluate(a.work.resolve(),a.seed)
