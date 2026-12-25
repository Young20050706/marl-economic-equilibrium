from .game import *
from . import table
import psutil,sys
from concurrent.futures import ProcessPoolExecutor
def run(arg):
    job,periods=arg
    t=time.perf_counter()
    x=table.train(job,periods)
    t0=time.perf_counter()
    p,d,pay=matrix(job[0]!='closed')
    if job[2]=='repeated':
        for i in range(2):
            vals=[]
            for m in range(3):
                u,w,act=table.dynamic(x['policy'],pay,i,m)
                assert np.min(w-u)>-1e-9
                vals.append(w)
            assert np.all(vals[2]+1e-9>=np.maximum(*vals[:2]))
    return [time.perf_counter()-t,t0-t,psutil.virtual_memory().available/2**30]
if __name__=='__main__':
    n=int(sys.argv[1])
    for a in ALG[:2]:
        for v in MODES:
            job=jobs(a,v)[0]
            print('smoke',job,run((job,10000)))
    with ProcessPoolExecutor(n) as pool:
        list(pool.map(run,[(jobs('dyna','repeated')[0],10000)]*n))
        for a,v in [('qlearning','static'),('dyna','static'),('dyna','repeated')]:
            t=time.perf_counter()
            times=list(pool.map(run,[(j,BUDGET) for j in jobs(a,v)[:n*2]]))
            elapsed=time.perf_counter()-t
            print(n,a,v,'jobs/s',round(2*n/elapsed,3),'min free GiB',min(t[-1] for t in times),'mean',np.mean(times,0))
