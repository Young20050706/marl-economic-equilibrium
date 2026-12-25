"""Resumable job scheduler. A final policy is atomic and self describing."""
from .game import *
import psutil,sys,argparse,contextlib
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import msvcrt

@contextlib.contextmanager
def lock(name):
    with (ROOT/(name+'.lock')).open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def heartbeat(key,**kw):
    r=dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),pid=os.getpid(),freeGiB=round(psutil.virtual_memory().available/2**30,2),**kw)
    dump(ROOT/(key+'.json'),r)
    with (ROOT/(key+'.log')).open('a',encoding='utf8') as f:f.write(json.dumps(r)+'\n')
    print(r,flush=True)
def batches(methods,stage):
    seen=set()
    for a in methods:
        for v in MODES:
            if stage=='dev':
                for j in jobs(a,v):yield j
            else:
                choice=read(ROOT/'selection.json')[a+'-'+v]
                for name in ['open','closed']:
                    for c in sorted(set(choice['roles'].values())):
                        for s in seeds(a,v,True):
                            if name=='closed':c=configs(a,v).index((*configs(a,v)[c][:2],1.))
                            job=(name,a,v,c,s)
                            if job not in seen:
                                seen.add(job);yield job
def table_task(job):
    from .table import train
    x=train(job)
    save(folder(job)/'model.npz',**x)
    return job
def low():
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
def do_train(group,stage,slots):
    low()
    key=group+'-'+stage
    methods=ALG[:2] if group=='table' else ALG[2:]
    alljobs=list(batches(methods,stage))
    todo=[j for j in alljobs if not (folder(j)/'model.npz').exists()]
    n=len(alljobs)-len(todo)
    start=time.monotonic()
    def log(msg,**kw):heartbeat(key,total=len(alljobs),complete=n,runtime=round(time.monotonic()-start,2),phase=msg,**kw)
    log('start',slots=slots)
    try:
        if group=='table':
            with ProcessPoolExecutor(slots,initializer=low) as pool:
                for i,j in enumerate(pool.map(table_task,todo,chunksize=3)):
                    n+=1
                    if i%60==0:log('training',last=j)
        else:
            from .neural import runbatch,torch
            for sig,block in groupby(todo,key=lambda j:j[:3]):
                pool=list(block)
                for lo in range(0,len(pool),slots):
                    js=pool[lo:lo+slots]
                    def report(t):
                        log('training',batch=len(js),job=js[0],updates=t,freeVRAM=round(torch.cuda.mem_get_info()[0]/2**30,2))
                    data=runbatch(js,progress=report)
                    for j,r in zip(js,data):
                        save(folder(j)/'model.npz',**r);n+=1
                    del data
                    torch.cuda.empty_cache()
        assert n==len(alljobs)
        log('complete')
    except Exception as e:
        log('error',error=repr(e));raise
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['table','neural']);p.add_argument('stage',choices=['dev','test'])
    p.add_argument('slots',type=int);a=p.parse_args()
    with lock(a.group+'-'+a.stage):
        files={k:sha(Path(__file__).parent/k) for k in ['game.py','__init__.py','table.py','neural.py','train.py']}
        file=ROOT/('source-'+a.group+'.json')
        if file.exists():assert files==read(file)
        else:dump(file,files)
        do_train(a.group,a.stage,a.slots)
