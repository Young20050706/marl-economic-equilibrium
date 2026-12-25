"""Run selected tasks with bounded concurrency. Completed tasks validate their outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import psutil

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(101, 107))


def worker(root, stage, seed, device, history=None):
    logs = root / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8", MPLCONFIGDIR=str(root/"plot_cache"))
    if stage in ("stem","two","three","exit"):
        script = "chain_train.py"
        options = ["--arm",stage,"--device",device]
    elif stage == "warm":
        script = "warm_two.py"
        options = ["--device",device]
    else:
        script = "chain_evaluate.py"
        options = ["--historical",str(history)] if stage=="reference" else []
    cmd = [sys.executable,"-B","-u",str(HERE/script),"--work",str(root),"--seed",str(seed),*options]
    with (logs/f"{stage}_{seed}.log").open("ab") as log:
        log.write((time.strftime("%Y-%m-%d %H:%M:%S")+" "+str(cmd)+"\n").encode("utf8"))
        log.flush()
        subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,
                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    print(stage,seed,"finished",flush=True)


def finish_study(root,seeds,slots,device):
    """Schedule downstream work as each pretraining or midpoint becomes available."""
    plan=[(stage,seed) for seed in seeds for stage in ("three","exit","two","eval")]
    def complete(stage,seed):
        if stage=="eval":
            return (root/"evaluation"/str(seed)/"finished.json").is_file()
        return (root/stage/str(seed)/"finished.json").is_file()
    def ready(stage,seed):
        if stage=="two":
            return (root/"warm_two"/f"n3_s{seed}"/"experiment.json").is_file()
        if stage=="eval":
            return all(complete(key,seed) for key in ("two","three","exit"))
        return complete("stem",seed)
    def active_workers():
        keys=set()
        for proc in psutil.process_iter(["cmdline"]):
            try:
                arguments=proc.info["cmdline"] or []
                if str(root) not in arguments or "--seed" not in arguments:
                    continue
                seed=int(arguments[arguments.index("--seed")+1])
                if any(x.endswith("warm_two.py") for x in arguments):
                    keys.add(("warm",seed))
                elif "--arm" in arguments and any(x.endswith("chain_train.py") for x in arguments):
                    keys.add((arguments[arguments.index("--arm")+1],seed))
            except (psutil.AccessDenied,psutil.NoSuchProcess,ValueError,IndexError):
                continue
        return keys
    with ThreadPoolExecutor(max_workers=slots+2) as pool:
        running={}
        while True:
            for job,future in list(running.items()):
                if future.done():
                    future.result()
                    del running[job]
            remaining=[job for job in plan if job not in running and not complete(*job)]
            if not remaining and not running:
                break
            occupied=active_workers()
            gpu=len(occupied|{job for job in running if job[0]!="eval"})
            evaluations=sum(job[0]=="eval" for job in running)
            for job in remaining:
                stage,seed=job
                if job in occupied or not ready(*job):
                    continue
                if stage=="eval":
                    if evaluations>=2:
                        continue
                    evaluations+=1
                elif gpu>=slots:
                    continue
                else:
                    gpu+=1
                if psutil.virtual_memory().available<5*2**30:
                    break
                print("starting",stage,seed,flush=True)
                running[job]=pool.submit(worker,root,stage,seed,device)
            time.sleep(15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=Path(tempfile.gettempdir())/"scf_c_exit")
    parser.add_argument("--stage",choices=("stem","warm","three","two","exit","eval","post","all"),default="all")
    parser.add_argument("--history",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument("--slots",type=int,default=3)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args = parser.parse_args()
    if args.stage=="reference" and args.history is None:
        parser.error("--history is required for precomputing the historical control")
    root = args.work.resolve()
    if any("onedrive" in p.lower() for p in root.parts):
        raise ValueError("Use a runtime outside OneDrive")
    root.mkdir(parents=True,exist_ok=True)
    stages = ("stem","warm") if args.stage=="all" else () if args.stage=="post" else (args.stage,)
    for stage in stages:
        with ThreadPoolExecutor(max_workers=args.slots) as pool:
            futures = [pool.submit(worker,root,stage,seed,args.device,args.history) for seed in args.seeds]
            for future in as_completed(futures):
                future.result()
    if args.stage in ("all","post"):
        finish_study(root,args.seeds,args.slots,args.device)
        print("Finished. See evaluation folder under", root)


if __name__ == "__main__":
    main()
