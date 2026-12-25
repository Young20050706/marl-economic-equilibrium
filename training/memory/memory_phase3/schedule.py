"""Atomic per-model GPU training with paired seeds; all scratch stays outside the project."""
from .engine import *
from credit_phase2.train import lock,low
import psutil,traceback,gc
def load_net(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k][-1:] for k in z.files if k.startswith('w')}
def modelpath(j):
    return folder(j[:6])/('model.npz' if len(j)==6 else f'br_{j[6]}_{j[7]}.npz')
def work(stage,task,cap):
    groups0=list(groups(stage))
    if task=='response':
        times=1 if stage=='dev' else 3
        groups0=[[(*j,i,r) for j in g for r in range(times)] for g in groups0 for i in (0,1)]
    for g in groups0:
        for offset in range(0,len(g),cap):
            yield g[offset:offset+cap]
def train(stage,task,cap):
    tag=stage+'-'+task
    update=500 if stage=='dev' and task=='response' else 2500
    parts=list(work(stage,task,cap))
    total=sum(map(len,parts))
    completed=sum(modelpath(j).is_file() for p in parts for j in p)
    start=time.perf_counter()
    def status(phase,**kw):
        log(tag,phase=phase,done=completed,total=total,elapsed=round(time.perf_counter()-start,2),free_ram=round(psutil.virtual_memory().available/2**30,2),**kw)
    status('start',cap=cap,updates=update)
    try:
        for part in parts:
            if all(modelpath(j).exists() for j in part):continue
            opp=None
            if task=='response':
                store={}
                for j in part:
                    if j[:6] not in store:store[j[:6]]=load_net(modelpath(j[:6]))
                opp=[store[j[:6]] for j in part]
            def note(t,sec):
                if t in [20,update] or t%1000==0:
                    status('training',job=part[0],size=len(part),update=t,steps=update,seconds=round(sec,3),free_gpu=round(torch.cuda.mem_get_info()[0]/2**30,2))
            results=run(part,update,opp,report=note)
            for j,r in zip(part,results):
                path=modelpath(j)
                if path.is_file():continue
                path.parent.mkdir(exist_ok=True,parents=True)
                tmp=path.with_suffix('.tmp')
                with tmp.open('wb') as f:np.savez(f,**r)
                os.replace(tmp,path);completed+=1
            del results
            gc.collect();torch.cuda.empty_cache()
            status('saved',job=part[-1])
        assert completed==total
        status('complete')
    except Exception as ex:
        status('error',error=repr(ex));raise
if __name__=='__main__':
    stage=sys.argv[1];low()
    assert stage in ('test','dev')
    register()
    assert read(ROOT/'unit.json')['phase']=='passed'
    with lock('gpu'):
        freeze_sources('training',['__init__.py','design.py','engine.py','schedule.py'])
        for t,n in [('primary',int(sys.argv[2])),('response',int(sys.argv[3]))]:
            train(stage,t,n)
