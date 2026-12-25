"""Evaluation routines for the price sweep and reference replication."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
import traceback

from .common import (ALGORITHMS,VARIANTS,SEEDS,PROTOCOL,Pricing,normal_root,exclusive,read,sha,write_json)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def evaluate_label(folder,label,algorithm,variant,identity,eval_id):
    import numpy as np
    from .evaluation import GridPolicy,Frozen,assess_static,assess_repeated
    discrete=algorithm in ("qlearning","dyna"); ext="npz" if discrete else "pt"
    weights=folder/f"{label}.{ext}";result=folder/f"{label}_evaluation.json";paths=folder/f"{label}_paths.npz"
    key=sha(weights)
    if result.exists():
        r=read(result)
        if r["weight_sha256"]==key and r["evaluation_id"]==eval_id and (variant=="static" or (paths.is_file() and sha(paths)==r["paths_sha256"])):
            return
    if discrete:
        with np.load(weights) as z:
            if z["identity"].item()!=identity:raise ValueError("Table strategy identity mismatch")
            policy=GridPolicy(z["policy"]);start=int(z["initial_for_cycle"]);periods=int(z["step"]);stable=z["stable"].tolist()
            diagnostics=dict(unchanged_periods=z["age"].tolist())
    else:
        import torch
        w=torch.load(weights,map_location="cpu",weights_only=True)
        if w["identity"]!=identity:raise ValueError("Actor strategy identity mismatch")
        policy=Frozen(w["actor"]);start=None;periods=w["update"]*3072;stable=w["stable"]
        diagnostics=dict(quantile_drift=w["drift"])
    game=Pricing()
    data=assess_static(policy,game) if variant=="static" else assess_repeated(policy,game,start,paths)
    if variant=="repeated":data["paths_sha256"]=sha(paths)
    write_json(result,dict(weight_sha256=key,evaluation_id=eval_id,periods=periods,
                    stable_firms=stable,stable=all(stable),stability=diagnostics,**data))


def do_original(root,first,stop,training):
    from .tabular import train_table,original_statistics
    game=Pricing(True)
    for seed in range(first,stop):
        folder=root/"original"/str(seed);record=folder/"finished.json"
        with exclusive(folder/"worker.lock"):
            if record.exists():
                old=read(record)
                if old["identity"]==f"{training}/original/repeated/{seed}" and sha(folder/"final.npz")==old["weight_sha256"]:
                    continue
                raise ValueError(f"Unexpected reference session {seed}")
            meta=train_table(folder,"original","repeated",seed,training,original=True)
            stat=original_statistics(folder,game)
            write_json(record,dict(seed=seed,weight_sha256=sha(folder/"final.npz"),**meta,**stat))
    return stop-first
