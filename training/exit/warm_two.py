"""Generate and fit each two-core curriculum from a new seeded initialization."""
import argparse
from pathlib import Path
from chain_train import config, SEEDS
from firm_exit.run import exclusive_worker
from market_factorial.long_fit import _fit
from train import write_json


def warm(root,seed,device):
    if any("onedrive" in p.lower() for p in root.resolve().parts):
        raise ValueError("Use an unsynchronized runtime")
    folder=root/"warm_two"/f"n3_s{seed}"
    folder.mkdir(exist_ok=True,parents=True)
    cfg=config(3,"ocf_after_interest")
    cfg["active_cores"]=2
    effective=seed+10000
    with exclusive_worker(folder/"worker.lock"):
        row=_fit(folder,3,effective,device,False,study_cfg=cfg)
        write_json(folder/"experiment.json",dict(pair_seed=seed,curriculum_seed=effective,
                   active_cores=2,live_edges=30,bank_cap=48,weights=row["weights"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",required=True,type=Path)
    p.add_argument("--seed",required=True,type=int,choices=SEEDS)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    a=p.parse_args()
    warm(a.work,a.seed,a.device)
