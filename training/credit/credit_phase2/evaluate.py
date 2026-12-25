"""Evaluate every fixed-budget terminal strategy, lock the ranking before test seeds."""
from .game import *
from .train import batches,lock,low,heartbeat
from . import policy,replay
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import argparse

@lru_cache(None)
def theory_rows():return read(ROOT/'theory.json')
def task(j):
    stage,a,v,c,seed=j;d=folder(j);path=d/'model.npz'
    t=time.perf_counter()
    with np.load(path,allow_pickle=False) as st:z=dict(st)
    assert int(z['periods'])==BUDGET and list(z['job'])==list(map(str,j))
    tab=a in ALG[:2];credit=stage!='closed'
    theory=theory_rows()['open' if credit else 'closed']['grid' if tab else 'continuous']
    if v=='static':
        r=policy.static(z,tab,credit,theory)
    else:
        r,arr=(replay.tabular if tab else replay.continuous)(z,credit)
        assert all(np.isfinite(x).all() for x in arr.values())
        save(d/'paths.npz',**arr);r['paths_sha']=sha(d/'paths.npz')
        assert len(r['responses'])==(6 if credit else 4)
        assert len(r['shocks'])==(8 if credit else 4)
    assert abs(r['one']+r['both']+r['neither']-1)<1.e-8
    r.update(job=j,params=configs(a,v)[c],source=sha(path),periods=BUDGET,delta=(r['profit']-theory['pi_n'])/(theory['pi_m']-theory['pi_n']),
        seconds=time.perf_counter()-t)
    dump(d/'result.json',r)
    return j,r['seconds']
def scan(group,stage,slots):
    low()
    methods=ALG[:2] if group=='table' else ALG[2:]
    ordered=list(batches(methods,stage))
    # Expensive cases first when available.
    ordered.sort(key=lambda j:(j[2]=='static',j[0]=='closed'))
    key='eval-'+group+'-'+stage;start=time.monotonic()
    n=0;times=[]
    def log(msg,**kw):heartbeat(key,total=len(ordered),complete=n,runtime=round(time.monotonic()-start,2),phase=msg,**kw)
    log('start',slots=slots)
    try:
        todo=[j for j in ordered if not (folder(j)/'result.json').exists()]
        n=len(ordered)-len(todo)
        from concurrent.futures import wait,FIRST_COMPLETED
        with ProcessPoolExecutor(slots,initializer=low) as pool:
            last=0;active={}
            while todo or active:
                if todo and len(active)<2*slots:
                    missing=[]
                    for idx,j in enumerate(todo):
                        if (folder(j)/'model.npz').exists():
                            active[pool.submit(task,j)]=j
                            if len(active)>=slots*3:
                                missing.extend(todo[idx+1:]);break
                        else:missing.append(j)
                    todo=missing
                if active:
                    done,_=wait(active,return_when=FIRST_COMPLETED)
                    for f in done:
                        j=active.pop(f)
                        try:job,sec=f.result()
                        except Exception as e:
                            log('error',job=j,error=repr(e))
                            for q in active:q.cancel()
                            raise
                        n+=1;times.append(sec)
                        if time.monotonic()-last>15.:
                            log('evaluating',last=job,last_time=round(sec,3),avg_time=round(float(np.mean(times[-50:])),3));last=time.monotonic()
                else:
                    control=ROOT/(group+'-'+stage+'.json')
                    if control.exists() and read(control)['phase'] in ('error','complete') and todo:
                        raise RuntimeError('A required model is unavailable '+str(todo[:1]))
                    time.sleep(5)
        assert n==len(ordered)
        log('complete')
    except Exception as e:
        log('error',error=repr(e));raise

def rank():
    result={}
    for a in ALG:
        for v in MODES:
            rows=[]
            for c,cfg in enumerate(configs(a,v)):
                res=[read(folder(j)/'result.json') for j in jobs(a,v,'dev',[c])]
                assert all(q['params']==list(cfg) for q in res)
                score=[-sum(r['stable'] for r in res),float(np.mean([r['gain'] for r in res]))]
                if v=='static':score.insert(0,-sum(r['passed'] for r in res))
                rows.append(dict(c=c,params=cfg,score=score))
            base,former=refs(a,v)
            order=sorted(rows,key=lambda x:(x['score'],x['c']!=base,x['c']))
            restricted=next(x for x in order if x['c']<oldsize(a,v))
            roles=dict(original=base,previous=former,restricted=restricted['c'],expanded=order[0]['c'])
            result[a+'-'+v]=dict(roles=roles,ranking=order)
            print(a,v,roles,order[0])
    path=ROOT/'selection.json'
    if path.exists():
        assert read(path)==json.loads(json.dumps(result))
    else:dump(path,result)
    print('test tasks',len(list(batches(ALG,'test'))))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['table','neural','rank'])
    p.add_argument('stage',nargs='?',default='dev');p.add_argument('slots',type=int,nargs='?',default=10);a=p.parse_args()
    if a.group=='rank':rank()
    else:
        with lock('eval-'+a.group+'-'+a.stage):
            files={k:sha(Path(__file__).parent/k) for k in ['response.py','policy.py','replay.py','evaluate.py']}
            file=ROOT/('evaluation-'+a.group+'.json')
            if file.exists():assert files==read(file)
            else:dump(file,files)
            scan(a.group,a.stage,a.slots)
