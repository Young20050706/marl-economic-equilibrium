"""Matched-seed Phase 1 hyperparameter sweep. Run with python -B sweep.py.
Only the copied baseline modules are imported. No writes outside --work.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os, time, sys, argparse, json, math, platform, datetime, hashlib
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from aer_phase1.common import (BUDGET, Pricing, sha, read, write_json, exclusive, normal_root,
                                 write_npz, PRICE_TOL, WINDOW, BATCH)
import numpy as np

ROOT=Path(__file__).resolve().parent
TABLE=('qlearning','dyna')
NEURAL=('reinforce','mappo')
METHODS=TABLE+NEURAL
VARS=('static','repeated')
# Both markets keep the published configuration of this project as a comparator.
def reference(a,v):
    if a in TABLE:return (.25,.0001) if v=='static' else (.15,.000004)
    return (.00015,.24)

def axes(a,v):
    if a in TABLE:
        if v=='static':return ([.025,.05,.075,.10,.15,.25],[.00001,.000025,.00005,.0001,.0002])
        return ([.05,.1,.15,.2,.25],[.000002,.000003,.000004,.000006,.00001])
    if a=='reinforce':return ([.00015,.0005,.001,.002,.004],[.01,.04,.12,.24])
    return ([.000075,.00015,.0003,.0006],[.06,.12,.24])

def configs(a,v):
    x,y=axes(a,v)
    return [(r,s) for r in x for s in y]
def base(a,v):return configs(a,v).index(reference(a,v))
def seeds(a,v,stage):
    if stage=='dev':
        first=3101
        count=(64 if v=='static' else 16) if a in TABLE else 4
    else:
        first=9101
        count=(128 if v=='static' else 32) if a in TABLE else 12
    return range(first,first+count)

def protocol():
    import importlib.metadata as im
    files=[ROOT/'sweep.py']+sorted((ROOT/'aer_phase1').glob('*.py'))
    groups={}
    for a in METHODS:
        for v in VARS:
            assert len(set(configs(a,v)))==len(configs(a,v))
            groups[a+'-'+v]=dict(x='alpha' if a in TABLE else 'actor_lr',
                y='beta' if a in TABLE else 'initial_std',grid=configs(a,v),baseline=base(a,v),
                seeds={k:list(seeds(a,v,k)) for k in ['dev','test']})
    return dict(protocol='aer-phase1-sweep-1',training_periods=BUDGET,market=Pricing().description(),
        select_static='Maximize paired stability + correctness pass count, then stability count, then minimize mean worse-firm BR gap, then max abs price error (seed average).',
        select_repeated='Maximize stable pair count, then minimize seed average of nonnegative worse-firm BR gain per period. Price and profit level are never selection objectives.',
        ties='Prefer baseline if exactly tied, then grid order. Test uses the selected cell and original settings only.',
        seeds='Shared within each task. Disjoint development and confirmation. All runs retained.',
        checkpoint='Final fixed-budget frozen policy. No training extension.',groups=groups,
        dyna_plans=5,networks='Unmodified training step, 3072 periods/update, 2500 updates. Only actor learning rate and initial normalized std change.',
        files={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        python=platform.python_version(),versions={k:im.version(k) for k in ('torch','numpy','scipy','numba')})

def folder(work,job):
    stage,a,v,c,s=job
    return work/stage/a/v/('%02d'%c)/str(s)

def neural_run(d,key,a,v,s,x,y):
    import torch
    from aer_phase1.neural import NeuralTrainer, PARAMS, price_drift
    torch.set_num_threads(1)
    PARAMS.update(actor_lr=x,start_std=y)
    tr=NeuralTrainer(a,v,s)
    for i in range(1,BUDGET//BATCH+1):
        row=tr.step()
        if i==1 or i%25==0:
            drift=price_drift(tr.tail)
            tr.curve.append(row+drift+tr.tail[-1].mean(0).flatten().tolist())
        if i%500==0:
            write_json(d/'status.json',dict(step=i*BATCH,drift=drift))
    assert len(tr.tail)==34 and tr.update*BATCH==BUDGET
    tr.freeze(d,'primary',key,drift)

def table_run(d,key,a,v,s,x,y):
    from aer_phase1 import tabular
    game=Pricing();st=tabular.initialize(game,v,s)
    p=5 if a=='dyna' else 0
    args=tuple(st[name] for name in ('q','greedy','rng','control','rewards','successors','visited','nvisited'))
    sums=tabular.kernel(*args,game.pay,game.grid,x,y,0. if v=='static' else .95,p,BUDGET,False)
    assert st['control'][0]==BUDGET
    tabular.freeze(d,'primary',key,st,[[BUDGET,*list(sums/BUDGET)]])

def measure(d,key,version,a,v):
    from aer_phase1.runner import evaluate_label
    evaluate_label(d,'primary',a,v,key,version)
    e=read(d/'primary_evaluation.json')
    assert e['periods']==BUDGET
    common=dict(stable=e['stable'],periods=e['periods'],weight_sha=e['weight_sha256'])
    if v=='static':
        f=e['firms']
        return dict(**common,correct=e['passed'],both=e['stable'] and e['passed'],
            price=float(np.mean([r['mean_price'] for r in f])),
            profit=float(np.mean([r['profit'] for r in f])),
            err=max(r['abs_error'] for r in f),gain=max(r['br_gain'] for r in f),
            avg_gain=float(np.mean([r['br_gain'] for r in f])),
            floor=float(np.mean([r.get('at_floor',float(r['mean_price']==1.4)) for r in f])),
            loss=float(np.mean([r['br_gain']/(r['profit']+r['br_gain']) for r in f])))
    resp=e['responses'];cuts=e['impulse']
    n=sum(r['eligible'] for r in cuts)
    def impulse(name):
        return sum((r[name] or 0.)*r['eligible'] for r in cuts)/n if n else None
    return dict(**common,price=float(np.mean(e['mean_price'])),profit=float(np.mean(e['mean_profit'])),
        gain=max(0.,max(r['gain'] for r in resp)),avg_gain=float(np.mean([r['gain'] for r in resp])),
        cuts=n,lose=impulse('unprofitable_rate'),cut_total=impulse('normalized_pv_gain')/.05 if n else None,
        cut_today=impulse('first_period_gain'),recovery=impulse('recovery_rate'),
        rival=sum((r['time_series'][1]['rival'] or 0.)*r['eligible'] for r in cuts)/n if n else None,
        mesh=max(abs(r.get('mesh_delta',0.)) for r in resp),path_sha=e['paths_sha256'],
        cycle_nash=all(r['on_cycle_nash'] for r in resp) if a in TABLE else None)

def initialize():
    import psutil
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:os.nice(5)

def task(work,job,version):
    start=time.monotonic()
    stage,a,v,c,s=job
    d=folder(work,job); d.mkdir(exist_ok=True,parents=True)
    key=f'{version}/{stage}/{a}/{v}/{c}/{s}'
    x,y=configs(a,v)[c]
    if not (d/('primary.npz' if a in TABLE else 'primary.pt')).exists():
        (table_run if a in TABLE else neural_run)(d,key,a,v,s,x,y)
    r=measure(d,key,version,a,v)
    game=Pricing()
    obj=dict(id=key,stage=stage,algo=a,variant=v,c=c,seed=s,x=x,y=y,baseline=c==base(a,v),
             delta=(r['profit']-game.pi_n)/(game.pi_m-game.pi_n),elapsed=time.monotonic()-start,**r)
    write_json(d/'result.json',obj)
    return list(job)+[round(obj['elapsed'],2)]

def rank(work,a,v,version):
    ranks=[]
    for c in range(len(configs(a,v))):
        rows=[]
        for s in seeds(a,v,'dev'):
            d=folder(work,('dev',a,v,c,s))
            row=read(d/'result.json')
            assert row['id']==f'{version}/dev/{a}/{v}/{c}/{s}'
            rows.append(row)
        score=[-sum(r['stable'] for r in rows),float(np.mean([r['gain'] for r in rows]))]
        if v=='static':
            score.insert(0,-sum(r['both'] for r in rows))
            score.append(float(np.mean([r['err'] for r in rows])))
        ranks.append(dict(c=c,score=score,params=configs(a,v)[c]))
    ranks.sort(key=lambda r:(r['score'],r['c']!=base(a,v),r['c']))
    return dict(algo=a,variant=v,winner=ranks[0]['c'],baseline=base(a,v),ranking=ranks,version=version)

def run(args):
    work=normal_root(args.work)
    for key,sub in [('TMP','tmp'),('TEMP','tmp'),('NUMBA_CACHE_DIR','numba'),('MPLCONFIGDIR','mpl')]:
        path=work/'cache'/sub;path.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(path)
    import tempfile
    tempfile.tempdir=str(work/'cache'/'tmp')
    config=protocol()
    version=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    name=args.group
    with exclusive(work/'config.lock'):
        if (work/'protocol.json').exists():
            if read(work/'protocol.json')!=json.loads(json.dumps(config)):
                raise ValueError('Protocol or source changed; select a new work directory.')
        else:write_json(work/'protocol.json',config)
    def record(phase,**kw):
        obj=dict(when=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
            pid=os.getpid(),group=name,phase=phase,slots=args.slots,**kw)
        write_json(work/(name+'-status.json'),obj)
        print(json.dumps(obj),flush=True)
    def pending(j):
        f=folder(work,j)/'result.json'
        if not f.is_file():return True
        assert read(f)['id']==version+'/'+'/'.join(map(str,j))
        return False
    def submit_jobs(pool,jobs,stage):
        total=len(jobs)
        jobs=[j for j in jobs if pending(j)]
        n=total-len(jobs); record(stage,completed=n,total=total)
        fs={pool.submit(task,work,j,version):j for j in jobs}
        last=0
        with (work/(name+'.jsonl')).open('a',encoding='utf8') as log:
            for f in as_completed(fs):
                try: mark=f.result()
                except Exception as ex:
                    record('error',job=fs[f],error=repr(ex),completed=n,total=total)
                    for future in fs:future.cancel()
                    raise
                n+=1
                log.write(json.dumps([time.time()]+mark)+'\n');log.flush()
                if time.time()-last>10 or n==total:
                    record(stage,completed=n,total=total,last=mark)
                    last=time.time()
    with exclusive(work/(name+'.lock')),ProcessPoolExecutor(args.slots,initializer=initialize) as pool:
        aa=TABLE if name=='table' else NEURAL
        for stage in ('dev','test'):
            todo=[]
            for a in aa:
                for v in VARS:
                    if stage=='dev':cells=range(len(configs(a,v)))
                    else:
                        picked=rank(work,a,v,version)
                        write_json(work/(a+'-'+v+'-choice.json'),picked)
                        cells=sorted({base(a,v),picked['winner']})
                    for c in cells:
                        for s in seeds(a,v,stage):todo.append((stage,a,v,c,s))
            # Interleave configurations and keep evaluation independent of completion order.
            import random
            random.Random(72012).shuffle(todo)
            submit_jobs(pool,todo,stage)
        record('complete')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--group',choices=('neural','table'),required=True)
    ap.add_argument('--work',type=Path,default=ROOT/'results')
    ap.add_argument('--slots',type=int,default=6,choices=range(1,17))
    run(ap.parse_args())
