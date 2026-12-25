"""Train a single paired arm, with atomic weights, exact continuation and provenance."""
import argparse
import json
import time
from pathlib import Path
import torch
from firm_exit.run import exclusive_worker
from train import sha,stamp,save_torch,write_json
from market_factorial.long_layout import ROOT,CHECKPOINTS,OBJECTIVES,config
from market_factorial.long_pilot import runtime
from market_factorial.long_policy import Trainer


def signature(part):
    common=("long_layout","long_market","long_observation","long_policy")
    modules={
        "warm":common+("long_teacher","long_cases","long_bargain","long_dataset","long_fit","long_score"),
        "train":common+("long_run",),
        "eval":common+("long_eval","long_accounts","long_teacher","long_cases","long_bargain","long_dataset","long_score")}
    files=[ROOT/"market_factorial"/(name+".py") for name in modules[part]]
    files.extend([ROOT/"config_middle_cost_1p8.json",ROOT/"market.py",ROOT/"market_factorial/economy.py",
                  ROOT/"market_factorial/model.py",ROOT/"market_factorial/learning.py",ROOT/"firm_exit/learner.py"])
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def trial(out,k,seed,objective):
    return Path(out)/"runs"/f"n{k}_s{seed}_{objective}"


def train(out,k,seed,objective,target=5000,device="cuda",resume=False):
    from market_factorial.long_fit import dev_output
    out=runtime(out)
    if target<=0:
        raise ValueError("Updates must be positive")
    warm=out/"warm"/f"n{k}_s{seed}"
    init=warm/"initial.pt"
    manifest=json.loads((warm/"finished.json").read_text(encoding="utf8"))
    digest=sha(init)
    if digest!=manifest["weights"] or manifest["sources"]!=signature("warm"):
        raise ValueError("Initialization provenance mismatch")
    run=trial(out,k,seed,objective)
    run.mkdir(parents=True,exist_ok=True)
    cfg=config(k,objective)
    spec=dict(copies=k,seed=seed,objective=objective,target=target,device=device,initial_sha256=digest,
              cfg=cfg,sources=signature("train"),warm_gate=manifest["gate"])
    with exclusive_worker(run/"worker.lock"):
        launch=run/"launch.json"
        if launch.exists():
            recorded=json.loads(launch.read_text(encoding="utf8"))
            if recorded["experiment"]!=spec:
                raise ValueError("Requested configuration differs from existing launch")
            if (run/"finished.json").exists():
                final=json.loads((run/"finished.json").read_text(encoding="utf8"))
                if not all(sha(run/name)==hash_ for name,hash_ in final["weights"].items()):
                    raise ValueError("Archived weights changed")
                return final
            if not resume:
                raise FileExistsError("Use --resume for the existing launch")
        else:
            write_json(launch,dict(experiment=spec,started=stamp()))
        initial=torch.load(init,map_location="cpu",weights_only=True)
        if initial["seed"]!=seed or initial["cfg"]["copies"]!=k:
            raise ValueError("Paired seed or layout mismatch")
        trainer=Trainer(cfg,seed,device,initial)
        curve=[]
        development={}
        checkpoints=sorted({0,target,*[i for i in CHECKPOINTS if i<=target]})
        recovery=run/"recovery.pt"
        if resume and recovery.exists():
            snap=torch.load(recovery,map_location="cpu",weights_only=False)
            if snap["spec"]!=spec:
                raise ValueError("Invalid recovery metadata")
            trainer.restore(snap["trainer"])
            curve,development=snap["curve"],snap["dev"]
        def evaluate(step):
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=="cuda" else []):
                development[str(step)]=dev_output(trainer.roll_actor,cfg)
        if trainer.updates==0:
            save_torch(run/"step_0000.pt",trainer.weights())
            evaluate(0)
        t0=time.monotonic()
        start=trainer.updates
        for step in range(start+1,target+1):
            curve.append(trainer.update())
            if step in checkpoints:
                save_torch(run/f"step_{step:04}.pt",trainer.weights())
                evaluate(step)
            if step%50==0 or step==target:
                save_torch(recovery,dict(spec=spec,trainer=trainer.checkpoint(),curve=curve,dev=development))
            if step==start+1 or step%25==0 or step==target:
                write_json(run/"status.json",dict(step=step,target=target,when=stamp(),sec_per_update=
                    (time.monotonic()-t0)/(step-start),output_per_core=sum(v["q"] for v in curve[-25:])/min(step,25)/k))
        write_json(run/"curve.json",curve)
        write_json(run/"development.json",development)
        final=dict(**spec,finished=stamp(),updates=target,market_periods=target*cfg["training"]["parallel_markets"]*
                   cfg["training"]["rollout_periods"],weights={f"step_{i:04}.pt":sha(run/f"step_{i:04}.pt") for i in checkpoints},
                   max_ledger_residual=max(v["ledger_error"] for v in curve),max_equity_residual=max(v["equity_error"] for v in curve))
        write_json(run/"finished.json",final)
        return final


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--copies",type=int,required=True,choices=(1,2,3))
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--objective",required=True,choices=OBJECTIVES)
    p.add_argument("--updates",type=int,default=5000)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    train(a.output,a.copies,a.seed,a.objective,a.updates,a.device,a.resume)
