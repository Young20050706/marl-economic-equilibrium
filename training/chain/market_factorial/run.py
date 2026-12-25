"""A fixed-budget cell with atomic deliverables and an independently resumable ledger."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from firm_exit.run import exclusive_worker
from market_factorial.economy import ROOT,OUT,CELLS,setup
from market_factorial.learning import Trainer,INIT
from train import save_torch,sha,stamp,write_json

STEPS=(0,50,500,1000)
TRAIN_FILES=("economy","model","learning","clone","audit","run")


def sources():
    return {k:sha(ROOT/f"market_factorial/{k}.py") for k in TRAIN_FILES}


def execute(cell,seed,device,resume):
    cfg=setup(cell)
    check=json.loads((OUT/"audit.json").read_text(encoding="utf8"))
    signature=sources()
    if check["common_init"]!=sha(INIT) or any(signature[k]!=v for k,v in check["sources"].items()):
        raise ValueError("Run the audit on this version first")
    folder=OUT/f"{cell}_{seed}";folder.mkdir(exist_ok=True)
    with exclusive_worker(folder/"worker.lock"):
        launch=folder/"launch.json"; final=folder/"finished.json"
        if final.is_file():
            end=json.loads(final.read_text(encoding="utf8"))
            if end["sources"]!=signature or end["common_init"]!=sha(INIT):raise ValueError("Run provenance changed")
            if not all(sha(folder/f"step_{int(i):04}.pt")==v for i,v in end["weights"].items()):
                raise ValueError("Archived weight mismatch")
            return
        if launch.exists() and not resume:raise FileExistsError(f"Unfinished run {folder}; pass --resume")
        if not launch.exists() and resume:raise FileNotFoundError(launch)
        runtime=Path(tempfile.mkdtemp(prefix=f"scf-factorial-{cell}-{seed}-"))
        if any("onedrive" in str(p).lower() for p in runtime.parts):raise ValueError("Use off-OneDrive TMP/TEMP")
        durable=folder/"recovery.pt"
        if resume:
            meta=json.loads(launch.read_text(encoding="utf8"))
            if meta["sources"]!=signature or meta["common_init"]!=sha(INIT) or meta["device"]!=device:raise ValueError("Resume mismatch")
        else:
            meta=dict(cell=cell,seed=seed,device=device,cfg=cfg,sources=signature,common_init=sha(INIT),
                      started=stamp(),target=1000,rollout=32,markets=96,threads=1)
        previous=Path(meta.get("runtime",str(runtime)))/"resume.pt"
        trainer=Trainer(cfg,seed,device);curve=[]
        if resume:
            choices=[x for x in (previous,durable) if x.is_file()]
            if choices:
                bundle=torch.load(max(choices,key=lambda p:p.stat().st_mtime),map_location="cpu",weights_only=False)
                trainer.restore(bundle["state"]);curve=bundle["curve"]
        meta["runtime"]=str(runtime)
        write_json(launch,meta)
        if trainer.updates==0:save_torch(folder/"step_0000.pt",trainer.weights())
        started=time.monotonic()
        for step in range(trainer.updates+1,1001):
            curve.append(trainer.update())
            if step in STEPS:save_torch(folder/f"step_{step:04}.pt",trainer.weights())
            if step%50==0:
                snap=dict(state=trainer.checkpoint(),curve=curve)
                save_torch(runtime/"resume.pt",snap)
                if step in (50,250,500,750):save_torch(durable,snap)
            if step==1 or step%25==0:
                s=dict(cell=cell,seed=seed,update=step,target=1000,when=stamp(),
                       elapsed=round(time.monotonic()-started,2),
                       training_output=sum(z["q"] for z in curve[-25:])/len(curve[-25:]))
                write_json(runtime/"status.json",s)
                if step==1 or step%100==0:print(json.dumps(s),flush=True)
        write_json(folder/"curve.json",curve)
        write_json(final,dict(cell=cell,seed=seed,updates=1000,market_periods=1000*32*96,finished=stamp(),
                        weights={str(k):sha(folder/f"step_{k:04}.pt") for k in STEPS},
                        max_ledger_error=max(x["ledger_error"] for x in curve),max_equity_error=max(x["equity_error"] for x in curve),
                        sources=signature,common_init=sha(INIT)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell",choices=list(CELLS),required=True);parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu");parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    execute(a.cell,a.seed,a.device,a.resume)
