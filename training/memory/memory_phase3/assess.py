"""Bounded CPU pipeline: write only when each record is complete."""
from .memory import *
from credit_phase2.train import lock,low
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import deque
import psutil
def task(j):
    path=folder(j);start=time.monotonic()
    z=read_model(path/'model.npz')
    assert list(z['job'])==list(map(str,j)) and int(z['periods'])==3072*2500
    r,h=main_eval(j,z)
    paths=dict(first8=h[0,-512:-504],first64=h[:4,-512:-448],final8=h[:,-8:],
               path_price=h[:,-512:,:2].mean(1)*.7+1.4,path_profit=payoff(h[:,-512:])[0].mean(1))
    if j[1]=='credit':
        paths['codes']=(2*h[:,-512:,2]+h[:,-512:,3]).astype(np.int8)
    save(path/'sample.npz',**paths)
    r.update(job=j,model_sha=sha(path/'model.npz'),paths_sha=sha(path/'sample.npz'),seconds=time.monotonic()-start)
    dump(path/'market.json',r)
    return r['seconds']
def drive(stage,name,workers,fn):
    tag=stage+'-'+name;low()
    ordered=jobs(stage);total=len(ordered)
    todo=deque(j for j in ordered if not (folder(j)/(name+'.json')).is_file())
    n=total-len(todo);active={};start=time.monotonic();times=[]
    control=ROOT/(stage+('-primary' if name=='market' else '-response')+'.json')
    def status(phase,**kw):
        log(tag,phase=phase,done=n,total=total,elapsed=round(time.monotonic()-start,2),free_ram=round(psutil.virtual_memory().available/2**30,2),**kw)
    def ready(j):
        d=folder(j)
        if name=='market':return (d/'model.npz').is_file()
        return (d/('br_1_0.npz' if stage=='dev' else 'br_1_2.npz')).is_file() and (d/'market.json').is_file()
    status('start',workers=workers)
    try:
        with ProcessPoolExecutor(workers,initializer=low) as pool:
            last=0.
            while todo or active:
                while todo and len(active)<workers*3 and ready(todo[0]):
                    j=todo.popleft();active[pool.submit(fn,j)]=j
                if not active:
                    if control.exists():
                        ctrl=read(control)
                        if ctrl['phase']=='error':raise RuntimeError(str(ctrl))
                        if ctrl['phase']=='complete' and (name=='market' or read(ROOT/(stage+'-market.json'))['phase']=='complete') and not ready(todo[0]):raise RuntimeError('Missing input '+str(todo[0]))
                    time.sleep(4);continue
                done,_=wait(active,return_when=FIRST_COMPLETED)
                for f in done:
                    j=active.pop(f)
                    try:elapsed=f.result()
                    except Exception:
                        for other in active:other.cancel()
                        status('failed',job=j);raise
                    n+=1;times.append(elapsed)
                    if time.monotonic()-last>=30:
                        status('evaluating',job=j,seconds=round(elapsed,3),mean=round(float(np.mean(times[-50:])),3));last=time.monotonic()
        assert n==total
        status('complete')
    except Exception as ex:status('error',error=repr(ex));raise
if __name__=='__main__':
    stage=sys.argv[1];n=int(sys.argv[2])
    with lock('market'):
        freeze_sources('market',['paths.py','memory.py','assess.py'])
        drive(stage,'market',n,task)
