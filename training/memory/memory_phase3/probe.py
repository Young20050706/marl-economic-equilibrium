from .engine import *
import psutil
def bench(n,steps):
    register()
    for a,k in [('reinforce',8),('mappo',8),('mappo',0),('reinforce',0)]:
        base=[('dev','credit',a,k,i%len(grid('credit',a)),13101+i%4) for i in range(n)]
        def test(js,op=None):
            torch.cuda.reset_peak_memory_stats()
            tt=time.perf_counter();times=[]
            def note(u,secs):
                times.append((u,secs))
                if u in [20,steps]:print('response' if op else 'primary',a,k,len(js),u,round(secs,3),'s, peak / free GB',round(torch.cuda.max_memory_allocated()/1e9,2),round(torch.cuda.mem_get_info()[0]/1e9,2),'ram',round(psutil.virtual_memory().available/1e9,2))
            data=run(js,steps,op,report=note)
            print(round(time.perf_counter()-tt,3),'all seconds',round((times[-1][1]-times[0][1])/(steps-20)*2500/len(js),3),'s/job-2500',data[0]['curve'][-1])
            torch.cuda.empty_cache();return data
        actual=test(base)
        if a=='mappo':test([(*j,0,0) for j in base],actual)
if __name__=='__main__':bench(int(sys.argv[1]),int(sys.argv[2]))
