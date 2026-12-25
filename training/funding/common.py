"""Independent terminal ledger. Run from a dedicated work folder outside OneDrive."""
from pathlib import Path
import os,sys,hashlib,json,time,tempfile,csv,io,traceback,datetime,contextlib
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('EXPERIMENT_RUN',HERE.parent/'runs')).resolve()
assert 'onedrive' not in str(ROOT).lower() and 'onedrive' not in str(HERE).lower()
for v in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
for k,v in [('NUMBA_CACHE_DIR','numba'),('MPLCONFIGDIR','mpl'),('CUDA_CACHE_PATH','cuda'),('TEMP','tmp'),('TMP','tmp'),('TORCH_HOME','torch')]:
    folder=ROOT/'cache'/v
    folder.mkdir(parents=True,exist_ok=True)
    os.environ[k]=str(folder)
tempfile.tempdir=str(ROOT/'cache/tmp')
os.environ.update(MEMORY_RUN=str(ROOT),CREDIT_RUN=str(ROOT),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
import numpy as np
from concurrent.futures import ThreadPoolExecutor
def digest(x):return hashlib.sha256(x).hexdigest()
def sha(file):return digest(Path(file).read_bytes())
def hash_files(items):return digest('\n'.join(f'{x} {sha(HERE/x)}' for x in items).encode())
def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def js(val):
    return json.dumps(val,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),separators=(',',':'))
def writebytes(p,buf):
    p.parent.mkdir(parents=True,exist_ok=True)
    f=p.with_suffix(f'.{os.getpid()}.tmp')
    f.write_bytes(buf)
    os.replace(f,p)
def dump(p,data):writebytes(p,js(data).encode())
def load(p):return json.loads(p.read_bytes())
def readrows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvsave(path,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader();w.writerows(rows)
    writebytes(path,buf.getvalue().encode('utf-8-sig'))
def note(tag,**k):
    row=js(dict(at=stamp(),pid=os.getpid(),**k))
    (ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'logs'/(tag+'.jsonl')).open('a',encoding='utf8') as f:f.write(row+'\n')
    print(row,flush=True)
def rootof(j):
    return ROOT/'models'/j[0]/j[1]/j[5]/j[4]
def saved(j,version,check=True):
    path=rootof(j);meta=path/'ok.json'
    if not meta.exists():return False
    try:
        m=load(meta)
        assert m['hash_code']==version and m['job']==list(j) and m['periods']==7680000
        assert (path/'model.npz').stat().st_size==m['bytes']
        if check:assert sha(path/'model.npz')==m['sha256']
        return True
    except Exception:return False
def savetask(pair):
    j,z,ver,seconds=pair
    d=rootof(j)
    assert int(z['periods'])==7680000 and str(z['job'][4])==j[4]
    assert z['curve'].shape[0]==101 and z['w0'].shape[0]==34
    z.update(code_sha256=ver,job_json=js(j),updates=2500)
    buf=io.BytesIO()
    np.savez(buf,**z);data=buf.getvalue()
    h=digest(data)
    old=d/'ok.json'
    if old.exists():
        os.replace(old,d/('old_'+str(time.time_ns())+'.json'))
        if (d/'model.npz').exists():os.replace(d/'model.npz',d/('old_'+str(time.time_ns())+'.npz'))
    writebytes(d/'model.npz',data)
    dump(d/'ok.json',dict(job=j,hash_code=ver,config_hash=digest(js(j).encode()),periods=7680000,updates=2500,bytes=len(data),sha256=h,at=stamp(),seconds_batch=seconds))
def readtask(j,version):
    d=rootof(j)
    r=load(d/'ok.json');buf=(d/'model.npz').read_bytes()
    assert r['job']==list(j) and r['hash_code']==version and r['sha256']==digest(buf)
    with np.load(io.BytesIO(buf),allow_pickle=False) as f:z=dict(f)
    assert str(z['code_sha256'])==version and json.loads(str(z['job_json']))==list(j) and str(z['job'][4])==j[4] and int(z['periods'])==7680000 and int(z['updates'])==2500
    assert z['curve'].shape[0]==101 and all(np.isfinite(v).all() for k,v in z.items() if k.startswith('w') or k=='curve')
    return z,r
def training(tag,jobs,ver,run,batchkey,batchsize,skipcheck=False):
    import torch,gc
    from itertools import groupby
    assert len(set(j[4] for j in jobs))==len(jobs)
    t=time.monotonic()
    with ThreadPoolExecutor(4) as io_pool:
        good=list(io_pool.map(lambda j:saved(j,ver,not skipcheck),jobs))
        left=[j for j,ok in zip(jobs,good) if not ok];finished=sum(good);total=len(jobs)
        note(tag,phase='start',code=ver,total=total,done=finished,left=len(left))
        pending=[]
        for key,g in groupby(sorted(left,key=batchkey),key=batchkey):
            group=list(g);width=batchsize(key)
            while group:
                chunk=group[:width];tm=time.monotonic()
                def report(step,*args):
                    if step in [20,1000,2000] or step%500==0 and len(jobs)<600:
                        note(tag,phase='train',done=finished,total=total,job=chunk[0][4],size=len(chunk),update=int(step),batch_s=round(time.monotonic()-tm,2),free_GiB=round(torch.cuda.mem_get_info()[0]/2**30,2))
                try:
                    vals=run(chunk,2500,report)
                    assert len(vals)==len(chunk)
                except torch.cuda.OutOfMemoryError:
                    note(tag,phase='oom',key=key,width=width)
                    if len(chunk)==1:raise
                    width=max(1,len(chunk)//2);gc.collect();torch.cuda.empty_cache();continue
                except Exception:
                    note(tag,phase='error',jobs=[j[4] for j in chunk],error=traceback.format_exc());raise
                for f in pending:f.result()
                finished+=len(pending)
                dur=time.monotonic()-tm
                pending=[io_pool.submit(savetask,(j,z,ver,dur)) for j,z in zip(chunk,vals)]
                note(tag,phase='trained',done=finished+len(chunk),saved=finished,total=total,job=chunk[0][4],size=len(chunk),batch_s=round(dur,3),wall_s=round(time.monotonic()-t,2))
                group=group[len(chunk):]
        for f in pending:f.result()
        finished+=len(pending)
    assert finished==total
    note(tag,phase='complete',done=finished,total=total,wall_s=round(time.monotonic()-t,2))
def evaluated(j,code,ev):
    try:
        path=rootof(j)
        meta=load(path/'ok.json');r=load(path/'metrics.json')
        return meta['hash_code']==code and r['model_sha']==meta['sha256'] and r['eval_sha']==ev and r['id']==j[4]
    except Exception:return False
def evaltask(j,code,ev,fn,verify=False):
    path=rootof(j);t=time.monotonic()
    z,r=readtask(j,code)
    a=fn(j,z);b=dict(id=j[4],model_sha=r['sha256'],eval_sha=ev,data=a)
    if verify:
        old=load(path/'metrics.json')
        def equal(x,y):
            if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
            if isinstance(x,list):return len(x)==len(y) and all(equal(xx,yy) for xx,yy in zip(x,y))
            if type(x) is float:return abs(x-y)<1e-9
            return x==y
        assert equal(json.loads(js(b)),{k:old[k] for k in b}),j
    else:
        b['seconds']=time.monotonic()-t
        dump(path/'metrics.json',b)
    return (j[4],round(time.monotonic()-t,3))
def evaluation(tag,jobs,nworker,version,ev,worker,watch=False):
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
    t=time.monotonic();done=0;bad=[];total=len(jobs);lastlog=0
    assert len({j[4] for j in jobs})==total
    note(tag,phase='start',total=total,workers=nworker,eval_sha=ev)
    with ProcessPoolExecutor(nworker) as pool:
        jobs=list(jobs);pending={};snooze=0
        while jobs or pending:
            while jobs and len(pending)<max(32,nworker*3):
                j=jobs[0]
                if not saved(j,version,False):
                    if not watch:raise FileNotFoundError(j[4])
                    if time.monotonic()-snooze>10:
                        jobs.sort(key=lambda j:not (rootof(j)/'ok.json').exists())
                        snooze=time.monotonic()
                        if jobs[0]!=j:continue
                    break
                jobs.pop(0)
                if evaluated(j,version,ev):
                    done+=1;continue
                pending[pool.submit(worker,j)]=j
            if not pending:
                if jobs:time.sleep(4)
                continue
            for f in wait(pending,return_when=FIRST_COMPLETED)[0]:
                j=pending.pop(f)
                try:key,sec=f.result()
                except Exception:
                    note(tag,phase='error',id=j[4],error=traceback.format_exc());bad.append(j[4])
                    if len(bad)>5:raise
                    continue
                done+=1
                if done in (1,total) or done%min(100,max(4,total//25))==0 or time.monotonic()-lastlog>30:
                    note(tag,phase='evaluated',total=total,done=done,id=key,last_s=sec,wall_s=round(time.monotonic()-t,2))
                    lastlog=time.monotonic()
    note(tag,phase='complete',total=total,done=done,errors=bad,wall_s=round(time.monotonic()-t,2))
    assert done==total and not bad
