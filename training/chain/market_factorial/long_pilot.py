"""Measure 50 complete PPO updates per active layout on the installed backend."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
import torch
from train import write_json, stamp
from market_factorial.long_audit import ledger_audit, resume_audit
from market_factorial.long_layout import config, ROOT
from market_factorial.long_policy import Trainer, models


def runtime(path):
    root = Path(path).resolve()
    if any("onedrive" in p.lower() for p in root.parts):
        raise ValueError("Set output to a local work directory outside OneDrive")
    root.mkdir(parents=True,exist_ok=True)
    entry=getattr(sys.modules.get("__main__"),"__spec__",None)
    if entry and entry.name.startswith("market_factorial.long_"):
        os.chdir(root)
    return root


def run(k, device, output, updates=50):
    torch.set_num_threads(1)
    cfg = config(k)
    a,c = models(cfg,100)
    trainer = Trainer(cfg,100,device,dict(actor=a.state_dict(),critic=c.state_dict()))
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rss = 0
    errors = []
    for _ in range(updates):
        row = trainer.update()
        errors.append(row["ledger_error"])
        rss = max(rss,psutil.Process().memory_info().rss)
        if trainer.updates%10==0:
            print(f"layout={k} update={trainer.updates}/{updates}",flush=True)
    elapsed = time.perf_counter()-start
    obj = dict(copies=k,updates=updates,seconds=elapsed,seconds_per_update=elapsed/updates,
               rss_bytes=rss,gpu_reserved_bytes=torch.cuda.max_memory_reserved() if device=="cuda" else 0,
               max_ledger_error=max(errors),finished=stamp())
    write_json(output/f"layout_{k}.json",obj)
    return obj


def cli():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--copies",type=int,choices=(1,2,3))
    p.add_argument("--updates",type=int,default=50)
    a=p.parse_args()
    out=runtime(a.output)
    if a.copies:
        run(a.copies,a.device,out,a.updates)
        return
    torch.set_num_threads(1)
    verification = dict(ledger=ledger_audit(),resume=[resume_audit(d) for d in dict.fromkeys(("cpu",a.device))])
    write_json(out/"audit.json",verification)
    start=time.monotonic()
    def child(k):
        cmd=[sys.executable,"-B","-u","-m","market_factorial.long_pilot","--output",str(out),
             "--device",a.device,"--copies",str(k),"--updates",str(a.updates)]
        with (out/f"layout_{k}.log").open("w",encoding="utf8") as log:
            env=os.environ.copy()
            env["PYTHONPATH"]=os.pathsep.join(filter(None,(str(ROOT),env.get("PYTHONPATH"))))
            subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        return json.loads((out/f"layout_{k}.json").read_text(encoding="utf8"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(child,(1,2,3)))
    elapsed=time.monotonic()-start
    gpu_total=torch.cuda.get_device_properties(0).total_memory if a.device=="cuda" else 1<<60
    largest=max(x["gpu_reserved_bytes"] for x in results)
    free_ram=psutil.virtual_memory().available
    slots=max(1,min(3,int(.70*gpu_total/max(1,largest+600*2**20)),
                    int(.75*free_ram/max(x["rss_bytes"] for x in results))))
    estimate=sum(x["seconds_per_update"]*12*5000 for x in results)/slots
    write_json(out/"throughput.json",dict(rows=results,concurrent_wall_seconds=elapsed,slots=slots,
               estimated_ppo_hours=estimate/3600,device=a.device,gpu_total=gpu_total,free_ram=free_ram,
               updates=a.updates,created=stamp()))


if __name__=="__main__":
    cli()
