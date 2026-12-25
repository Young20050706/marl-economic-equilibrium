"""Train a public-statement individual-exit market and publish reloadable checkpoints."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from firm_exit.economy import ARMS
from firm_exit.learner import CLONE, ROOT, Trainer, config
from train import save_torch, sha, stamp, write_json

OUT = ROOT / "results/firm_exit_1p8"
TRAIN_SOURCES = ("firm_exit/economy.py","firm_exit/learner.py","firm_exit/run.py",
                 "market.py","policies.py","features.py","training.py","operating_cashflow/disclosure_model.py",
                 "initial_state_study/full_from_50/observations.py")


@contextmanager
def exclusive_worker(path):
    with path.open("a+b") as handle:
        if handle.tell()==0:
            handle.write(b"1")
            handle.flush()
        handle.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def run(output, arm, seed, target, resume):
    output.mkdir(parents=True,exist_ok=True)
    cfg = config(arm,seed)
    verification = json.loads((OUT/"audit.json").read_text(encoding="utf8"))
    sources = {s:sha(ROOT/s) for s in TRAIN_SOURCES}
    if any(verification["checked_sources"][s] != v for s,v in sources.items() if s!="firm_exit/run.py"):
        raise ValueError("The accounting or training implementation differs from its audit")
    checkpoints = sorted({s for s in (50,500,target) if s<=target})
    with exclusive_worker(output/"worker.lock"):
        launch_path = output/"launch.json"
        if launch_path.exists():
            launch = json.loads(launch_path.read_text(encoding="utf8"))
            if not resume:
                raise FileExistsError(f"Existing run: {output}")
            if (launch["target"]!=target or launch["sources"]!=sources or launch["config"]!=cfg or
                    launch["clone_sha256"]!=sha(CLONE)):
                raise ValueError("The requested run differs from its archived launch")
            runtime = Path(launch["runtime"])
        else:
            if resume:
                raise FileNotFoundError("No launch manifest to resume")
            runtime = Path(tempfile.mkdtemp(prefix=f"scf-individual-{arm}-{seed}-")).resolve()
            if any("onedrive" in part.lower() for part in runtime.parts):
                raise ValueError("Frequent checkpoints must be outside OneDrive")
            launch = dict(config=cfg,seed=seed,arm=arm,target=target,started=stamp(),runtime=str(runtime),
                          sources=sources,clone_sha256=sha(CLONE),checkpoints=checkpoints,threads=1)
            write_json(launch_path,launch)
        trainer = Trainer(cfg)
        trace = []
        if resume:
            saved = torch.load(runtime/"resume.pt",map_location="cpu",weights_only=False)
            trainer.restore(saved["trainer"])
            trace = saved["trace"]
        start = time.monotonic()
        for i in range(trainer.updates+1,target+1):
            trace.append(trainer.update())
            if i in checkpoints:
                save_torch(output/f"step_{i:04}.pt",trainer.weights())
            if i%100==0 or i in checkpoints or i==1:
                save_torch(runtime/"resume.pt",dict(trainer=trainer.snapshot(),trace=trace))
                status = dict(arm=arm,seed=seed,update=i,target=target,mean_output_last_25=
                              sum(x["output"] for x in trace[-25:])/len(trace[-25:]),
                              voluntary_last_25=sum(x["voluntary"] for x in trace[-25:]),
                              time=stamp(),elapsed_seconds=round(time.monotonic()-start,1))
                write_json(runtime/"status.json",status)
                print(json.dumps(status),flush=True)
        write_json(output/"training_curve.json",trace)
        write_json(output/"finished.json",dict(finished=stamp(),updates=target,
                   market_periods=target*cfg["training"]["parallel_markets"]*cfg["training"]["rollout_periods"],
                   maximum_accounting_error=max(x["accounting_error"] for x in trace),
                   weights={str(s):sha(output/f"step_{s:04}.pt") for s in checkpoints}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=ARMS,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--updates",type=int,default=1000)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.updates<=0:
        parser.error("updates must be positive")
    run(args.output or OUT/f"{args.arm}_{args.seed}",args.arm,args.seed,args.updates,args.resume)
