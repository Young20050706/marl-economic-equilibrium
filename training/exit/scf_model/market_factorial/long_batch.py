"""Run the preregistered curriculum, paired training jobs and held-out evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from train import stamp,write_json
from firm_exit.run import exclusive_worker
from market_factorial.long_layout import ROOT,OBJECTIVES,SEEDS
from market_factorial.long_pilot import runtime
from market_factorial.long_run import signature,trial


def wait_dispatch(lease):
    """Let a second batch reuse the result after the current invocation exits."""
    if os.name!="nt":
        import fcntl
        fcntl.flock(lease,fcntl.LOCK_EX)
        return

    import msvcrt
    if lease.tell()==0:
        lease.write(b"1")
        lease.flush()
    while True:
        lease.seek(0)
        try:
            msvcrt.locking(lease.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as error:
            if error.errno not in (errno.EACCES,errno.EAGAIN):
                raise
            time.sleep(2)
        else:
            return


def call(out,tag,module,*options,attempts=2):
    logs=out/"logs"
    logs.mkdir(exist_ok=True)
    env=os.environ.copy()
    env["PYTHONPATH"]=os.pathsep.join(filter(None,(str(ROOT),env.get("PYTHONPATH"))))
    env.update(PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    with (logs/(tag+".dispatch.lock")).open("a+b") as lease:
        wait_dispatch(lease)
        with (logs/(tag+".log")).open("ab") as handle:
            for attempt in range(attempts):
                cmd=[sys.executable,"-B","-u","-m","market_factorial."+module,"--output",str(out),*map(str,options)]
                handle.write((stamp()+" "+str(cmd)+"\n").encode("utf8"))
                handle.flush()
                p=subprocess.run(cmd,cwd=out,env=env,stdout=handle,stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                if p.returncode==0:
                    return
                if attempt+1<attempts:
                    time.sleep(3)
    raise RuntimeError(f"{tag} exited {p.returncode}, log {logs/(tag+'.log')}")


def develop(out,device):
    from market_factorial.long_fit import development_root
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=[pool.submit(call,out,f"development_n{k}","long_fit","--copies",k,"--seed",100,
                             "--device",device,"--development",attempts=1) for k in (1,2,3)]
        for f in as_completed(results):
            f.result()
    records=[json.loads((development_root(out)/f"n{k}_s100"/"finished.json").read_text(encoding="utf8")) for k in (1,2,3)]
    obj=dict(locked=all(r["gate"] for r in records),sources=signature("warm"),created=stamp(),
             results=[{k:v for k,v in r.items() if k in ("copies","gate","chosen_step","dev_output_per_core","weights")} for r in records])
    write_json(out/"protocol.json",obj)
    if not obj["locked"]:
        raise ValueError("Development gate failed. See closed-book scores before launching formal seeds.")


def locked_curriculum(out):
    protocol=json.loads((out/"protocol.json").read_text(encoding="utf8"))
    if not protocol["locked"] or protocol["sources"]!=signature("warm"):
        raise ValueError("The graded development curriculum has not been locked for this source version")


def prepare_seeds(out,device,seeds,slots):
    locked_curriculum(out)
    with ThreadPoolExecutor(max_workers=slots) as workers:
        futures=[workers.submit(call,out,f"warm_n{k}_{seed}","long_fit","--copies",k,"--seed",seed,
                                "--device",device) for seed in seeds for k in (3,2,1)
                 if not (out/"warm"/f"n{k}_s{seed}"/"finished.json").exists()]
        for f in as_completed(futures):
            f.result()


def examine(out,seeds):
    from market_factorial.long_dataset import generate
    from market_factorial.long_eval import initial_exam
    from market_factorial.long_layout import config
    import torch
    torch.set_num_threads(1)
    for k in (1,2,3):
        paper=generate(config(k),0,"all","test")
        for seed in seeds:
            result=initial_exam(out,k,seed,paper)
            print(k,seed,result["macro"],flush=True)


def single_arm(out,k,seed,objective,device):
    """Fill a measured spare slot with an already registered treatment."""
    locked_curriculum(out)
    tag=f"n{k}_{seed}_{objective}"
    write_json(out/("schedule_"+tag+".json"),dict(copies=k,seed=seed,objective=objective,device=device,started=stamp()))
    call(out,f"warm_n{k}_{seed}","long_fit","--copies",k,"--seed",seed,"--device",device)
    call(out,"train_"+tag,"long_run","--copies",k,"--seed",seed,"--objective",objective,"--updates",5000,
         "--device",device,"--resume")
    call(out,"eval_"+tag,"long_eval","--copies",k,"--seed",seed,"--objective",objective)


def matrix(out,device,slots,eval_slots,seeds=SEEDS,finalize=True):
    locked_curriculum(out)
    evaluations=[]
    arm_order=OBJECTIVES if finalize else tuple(reversed(OBJECTIVES))
    write_json(out/("matrix_schedule.json" if finalize else "assist_schedule.json"),
               dict(started=stamp(),training_slots=slots,evaluation_slots=eval_slots,
                    seeds=list(seeds),objectives=list(arm_order),device=device))
    def pair(k,seed,eval_pool):
        call(out,f"warm_n{k}_{seed}","long_fit","--copies",k,"--seed",seed,"--device",device)
        for objective in arm_order:
            tag=f"n{k}_{seed}_{objective}"
            call(out,"train_"+tag,"long_run","--copies",k,"--seed",seed,"--objective",objective,
                 "--updates",5000,"--device",device,"--resume")
            evaluations.append(eval_pool.submit(call,out,"eval_"+tag,"long_eval","--copies",k,"--seed",seed,
                                               "--objective",objective))
    failures=[]
    with ThreadPoolExecutor(max_workers=eval_slots) as eval_pool, ThreadPoolExecutor(max_workers=slots) as train_pool:
        futures={train_pool.submit(pair,k,seed,eval_pool):(k,seed) for seed in seeds for k in (3,2,1)}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failures.append(str(error))
                write_json(out/"failed_jobs.json",dict(when=stamp(),errors=failures))
        for future in as_completed(evaluations):
            try:
                future.result()
            except Exception as error:
                failures.append(str(error))
    if failures:
        write_json(out/"failed_jobs.json",dict(when=stamp(),errors=failures))
        raise RuntimeError(failures)
    if finalize:
        print("Finished. Raw evaluation files:", out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--phase",choices=("develop","warm","initial-exams","matrix","assist","arm","all"),default="all")
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS)
    p.add_argument("--copies",choices=(1,2,3),type=int)
    p.add_argument("--objective",choices=OBJECTIVES)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--slots",type=int)
    p.add_argument("--eval-slots",type=int,default=2)
    a=p.parse_args()
    out=runtime(a.output)
    if a.phase in ("warm","assist") and not a.seeds:
        p.error("--seeds is required for a separate seed batch")
    if a.phase=="arm" and (not a.seeds or len(a.seeds)!=1 or not a.copies or not a.objective):
        p.error("A single arm needs --copies, one --seeds value and --objective")
    lock=("batch.lock" if a.phase not in ("warm","assist","initial-exams") else a.phase+"_"+"_".join(map(str,a.seeds or SEEDS))+".lock")
    if a.phase=="arm":
        lock=f"arm_n{a.copies}_{a.seeds[0]}_{a.objective}.lock"
    with exclusive_worker(out/lock):
        if a.phase in ("develop","all"):
            develop(out,a.device)
        if a.phase in ("matrix","all"):
            slots=a.slots or json.loads((out/"pilot/throughput.json").read_text(encoding="utf8"))["slots"]
            matrix(out,a.device,slots,a.eval_slots)
        elif a.phase=="warm":
            prepare_seeds(out,a.device,a.seeds,a.slots or 2)
        elif a.phase=="initial-exams":
            examine(out,a.seeds or SEEDS)
        elif a.phase=="assist":
            matrix(out,a.device,a.slots or 2,a.eval_slots,a.seeds,False)
        elif a.phase=="arm":
            single_arm(out,a.copies,a.seeds[0],a.objective,a.device)
