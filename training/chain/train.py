"""Run one independent seed, keep live files outside OneDrive, publish reloadable weights."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np
import torch
from training import Learner, set_seed
from validate import run as validate_market

HERE = Path(__file__).resolve().parent
CN = timezone(timedelta(hours=8))


def stamp():
    return datetime.now(CN).isoformat(timespec="seconds")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(temp,path)


def save_torch(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,path)


def emit(event, **kw):
    print(json.dumps(dict(time=stamp(),event=event,**kw),ensure_ascii=True,allow_nan=False),flush=True)


def role_changes(initial, actors):
    change = np.zeros(5)
    for name, current in actors.named_parameters():
        diff = (current.detach().cpu()-initial[name]).double().square()
        by_role = diff.transpose(0,1) if name in ("mean_base","log_std") else diff
        change += by_role.reshape(5,-1).sum(1).numpy()
    return np.sqrt(change).tolist()


class TimeLimit(Exception):
    pass


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",type=Path,default=HERE/"config.json")
    ap.add_argument("--seed",type=int)
    ap.add_argument("--device",choices=["cpu","cuda"])
    ap.add_argument("--updates",type=int,help="Fixed update budget, e.g. to match another seed.")
    ap.add_argument("--minutes",type=float,help="Wall budget including compilation and calibration.")
    ap.add_argument("--hard-stop",help="Explicit ISO timestamp with offset for a later authorized rerun.")
    ap.add_argument("--runtime",type=Path,help="Live files directory, outside the project and OneDrive.")
    ap.add_argument("--output",type=Path,help="Seed-specific durable results directory.")
    ap.add_argument("--resume",action="store_true",help="Continue the latest complete live checkpoint.")
    ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8"))
    p=cfg["training"]
    seed=p["seed"] if args.seed is None else args.seed
    device=args.device or p["device"]
    p["seed"],p["device"]=seed,device
    minutes=args.minutes if args.minutes is not None else p["target_minutes"]
    p["target_minutes"]=minutes
    if args.hard_stop:
        hard=datetime.fromisoformat(args.hard_stop)
        if hard.tzinfo is None: raise ValueError("Use an explicit time zone on --hard-stop")
        p["hard_stop"]=hard.isoformat()
        p["finalize_time"]=(hard-timedelta(minutes=5)).isoformat()
    hard=datetime.fromisoformat(p["hard_stop"]).timestamp()
    finalize=datetime.fromisoformat(p["finalize_time"]).timestamp()
    if time.time()>=finalize: raise SystemExit("Finalization time has already been reached.")
    out=(args.output or HERE/"results"/f"seed_{seed}").resolve()
    work=(args.runtime or Path(tempfile.gettempdir())/"scf_market_20261127"/f"seed_{seed}").resolve()
    if any("onedrive" in part.lower() for part in work.parts) or work.is_relative_to(HERE):
        raise ValueError("Live files require a directory outside OneDrive.")
    if (out/"weights.pt").exists(): raise FileExistsError(f"Published run already exists at {out}")
    if (work/"resume.pt").exists() and not args.resume:
        raise FileExistsError(f"Use a new runtime path or --resume for {work}")
    work.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    checks=validate_market(cfg)
    set_seed(seed,args.threads)
    worker=Learner(cfg,device,seed)
    initial={k:v.detach().cpu().clone() for k,v in worker.actors.state_dict().items()}
    init_hashes={f:sha(HERE/f) for f in ("config.json","market.py","features.py","policies.py","training.py","train.py","validate.py")}
    try:
        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],
                                    text=True,timeout=5).strip()
    except (OSError,subprocess.SubprocessError):
        gpu=None
    versions=dict(python=platform.python_version(),python_executable=sys.executable,numpy=np.__version__,
                  torch=str(torch.__version__),torch_cuda=torch.version.cuda,compute_device=device,
                  detected_gpu=gpu,system=platform.platform(),logical_cpus=os.cpu_count(),threads=args.threads)
    curve=work/"updates.csv"
    checkpoint=work/"resume.pt"
    start=time.time()
    target=args.updates
    if args.resume:
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if saved["seed"]!=seed or saved["source_hashes"]!=init_hashes or saved["config"]!=cfg:
            raise ValueError("Checkpoint seed, code, or effective configuration differs")
        worker.restore(saved["state"])
        start=saved["start"]
        target=saved["target"]
        # Roll back CSV rows newer than the atomic checkpoint, for exact retries.
        with curve.open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        with curve.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(x for x in rows if int(x["update"])<=worker.update_count)
    stop_at=min(finalize,start+minutes*60)
    timer=threading.Timer(max(0,hard-time.time()),lambda: os._exit(124))
    timer.daemon=True
    timer.start()
    def guard():
        if time.time()>=finalize: raise TimeLimit()
    emit("start",seed=seed,device=device,runtime=str(work),output=str(out),
         samples_per_update=p["parallel_markets"]*p["rollout_periods"],hard_stop=p["hard_stop"],audit=checks)
    times=[]
    last_save=last_print=time.time()
    last_snapshot=None
    reason="fixed_update_budget"
    metric=None
    # Stop on update boundaries for the session budget; the separate clock guard
    # protects the user's global cutoff even if an update is unexpectedly slow.
    try:
        with curve.open("a",newline="",encoding="utf-8") as f:
            writer=None
            while target is None or worker.update_count<target:
                prediction=np.median(times[-20:]) if times else 0
                if time.time()+max(1,prediction*1.8)>=stop_at:
                    reason="wall_budget" if stop_at<finalize else "finalization_clock"
                    break
                t=time.perf_counter()
                metric=worker.update(guard)
                dt=time.perf_counter()-t
                times.append(dt)
                metric.update(seconds=dt,elapsed_seconds=time.time()-start)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=metric.keys())
                    if f.tell()==0: writer.writeheader()
                writer.writerow(metric)
                if target is None and len(times)>=p["pilot_updates"]:
                    probe=float(np.median(times[1:]))
                    target=worker.update_count+max(0,int((stop_at-time.time()-2)/probe))
                    emit("calibrated",target_updates=target,median_seconds=probe,periods_per_second=p["parallel_markets"]*p["rollout_periods"]/probe)
                now=time.time()
                if worker.update_count==1 or now-last_print>=60:
                    f.flush()
                    emit("progress",**metric)
                    write_json(work/"progress.json",dict(seed=seed,target=target,**metric))
                    last_print=now
                if worker.update_count==p["pilot_updates"] or now-last_save>=60*p["checkpoint_minutes"]:
                    f.flush()
                    save_torch(checkpoint,dict(seed=seed,config=cfg,source_hashes=init_hashes,
                              state=worker.resume_state(),start=start,target=target))
                    last_save=now
                    last_snapshot=worker.update_count
    except TimeLimit:
        reason="finalization_clock"
        # Never publish a partially optimized update. Restore the last full checkpoint.
        if checkpoint.exists():
            saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
            worker.restore(saved["state"])
        else:
            raise RuntimeError("Deadline preceded the first complete checkpoint")
    if not worker.update_count: raise RuntimeError("No update completed before cutoff")
    finished=time.time()
    changes=role_changes(initial,worker.actors)
    summary=dict(seed=seed,started=datetime.fromtimestamp(start,CN).isoformat(timespec="seconds"),
                 ended=datetime.fromtimestamp(finished,CN).isoformat(timespec="seconds"),
                 seconds=finished-start,target_updates=target,updates=worker.update_count,
                 market_periods=worker.periods,stop_reason=reason,parameter_l2_by_role=changes,
                 source_sha256=init_hashes,software=versions,accounting_checks=checks,
                 last_runtime_checkpoint_update=last_snapshot)
    save_torch(work/"weights.pt",dict(config=cfg,initial_actors=initial,
               actors={k:v.detach().cpu() for k,v in worker.actors.state_dict().items()},
               critic={k:v.detach().cpu() for k,v in worker.critic.state_dict().items()},
               seed=seed,updates=worker.update_count))
    tmp=out/"weights.pt.tmp"
    shutil.copyfile(work/"weights.pt",tmp)
    os.replace(tmp,out/"weights.pt")
    summary["weights_sha256"]=sha(out/"weights.pt")
    write_json(out/"run.json",summary)
    write_json(out/"config_used.json",cfg)
    with curve.open(encoding="utf-8",newline="") as f:
        rows=[row for row in csv.DictReader(f) if int(row["update"])<=worker.update_count]
    if rows:
        stride=max(1,len(rows)//80)
        selected=[r for i,r in enumerate(rows) if i%stride==0 or i==len(rows)-1]
        with (out/"learning_curve.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader();writer.writerows(selected)
    timer.cancel()
    emit("complete",**{k:summary[k] for k in ("seed","updates","market_periods","seconds","stop_reason","weights_sha256")})


if __name__=="__main__": main()
