"""Audited trial membership, matched bootstrap, memory and market outcomes."""
from .design import *
import csv,itertools,gzip,statistics,collections,functools,threading
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import binomtest
from credit_phase2.paper import wilson
from .pipeline import select
PUB=ROOT/'publication'
PUB.mkdir(exist_ok=True)
ROLES=('fixed','tuned')
def csv_out(name,rows):
    assert rows,name
    with (PUB/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
def avg(rows,k):
    x=[float(r[k]) for r in rows if r.get(k) is not None]
    return math.fsum(x)/len(x) if x else None
def props(job):
    stage,m,a,k,c,s=job
    return dict(stage=stage,market=m,algorithm=a,memory=NAMES[k],cell=c,seed=s)
def read_trial(j,verify=True):
    d=folder(j);q=read(d/'market.json');h=read(d/'deviation.json')
    assert q['job']==h['job']==list(j)
    assert 0<=q['sales']<=1.+1e-12
    if j[1]=='credit':
        assert abs(q['one']+q['neither']+q['both']-1)<1.e-10
        assert abs(q['fixed']+q['rotate']+q['always_none']+q['always_both']+q['periodic']+q['irregular']-1)<1.e-10
    assert len(q['history'])==len(LAGS)*(4 if j[1]=='credit' else 2)
    if j[3]==0:assert len(q['truncation'])==7
    else:
        for row in q['history']:
            if row['lag']>j[3] and row['n']:
                assert row['price']==0 and row['credit']==0
    if verify:
        assert q['model_sha']==sha(d/'model.npz') and q['paths_sha']==sha(d/'sample.npz')
        assert h['gains_sha']==sha(d/'gains.npz')
        with np.load(d/'gains.npz') as z:
            for b,v in enumerate(h['responses']):
                assert v['side']==b and len(v['hashes'])==(1 if j[0]=='dev' else 3)
                assert len(z[f'gain{b}'])==512 and abs(v['raw']-z[f'gain{b}'].mean())<1.e-12
                if j[0]=='test':assert v['best']==int(np.argmax(v['selection']))
                for i,digest in enumerate(v['hashes']):assert digest==sha(d/f'br_{b}_{i}.npz')
        assert abs(h['gain']-max(0.,*(v['raw'] for v in h['responses'])))<1.e-12
    return q,h

def average_impulses(q):
    merged={}
    for op in dict.fromkeys(x['operation'] for x in q['impulses']):
        r=[x for x in q['impulses'] if x['operation']==op and x['n']]
        n=sum(x['n'] for x in r)
        out={'n':n,'eligible':n/1024}
        if n:
            for k in ['spot','pv','loss','recovery','wait_capped','rival','rival_d','trace','dtrace','income']:
                out[k]=sum(np.asarray(x[k])*x['n'] for x in r)/n
        merged[op]=out
    return merged
def flat(q,h):
    z={k:v for k,v in q.items() if k not in ['job','history','truncation','impulses','cycles']}
    z.update(gain=h['gain'],gain_raw=max(r['raw'] for r in h['responses']),se_max=max(r['se'] for r in h['responses']),
             dp=h.get('dp'),mesh=h.get('mesh'),gains_sha=h.get('gains_sha'),response_seconds=h['seconds'])
    for op,r in average_impulses(q).items():
        for k,val in r.items():
            if k not in ('trace','dtrace','income'):z[op+'_'+k]=float(val)
    # An implementable baseline: pick the deviating side at random before the
    # rollout, undercut once if eligible, then return to its original rule.
    # Include unchanged paths at zero and convert to the per-period scale.
    z['cut_feasible']=(1-G)*sum(v['n']*v.get('pv',0.) for v in q['impulses'] if v['operation']=='cut')/1024
    return z
@functools.lru_cache(None)
def draws(n):
    return np.random.default_rng(2026121200+n).integers(0,n,(10000,n))
def mean_ci(y,binary=False):
    a=np.asarray(y,dtype=np.float64);n=len(a)
    if n==0:return dict(n=0,mean=None,lo=None,hi=None)
    assert np.isfinite(a).all()
    lo,hi=wilson(int(a.sum()),n) if binary else np.quantile(a[draws(n)].mean(1),[.025,.975])
    return dict(n=n,mean=float(a.mean()),lo=float(lo),hi=float(hi))
def as_stats(rows,k):
    return mean_ci([row[k] for row in rows if row.get(k) is not None],k in ('stable','reached_pass','shocked_pass'))
def summary_for(lookup,selection):
    gridrows=[];aggregates=[];long=[];cont=[];effects=[];membership=[];lags=[];trunc=[];trace=[]
    holdcols=['price','price_sd','price_diff','profit','profit_diff','sales','delayed','delta','stable','gain','gain_raw','se_max',
        'dp','mesh','reached_pass','shocked_pass','reached_price','reached_credit','shocked_price','shocked_credit','cut_feasible',
        'one','neither','both','fixed','rotate','periodic','pair2','pair4','uneven','irregular','switch','always_none','always_both','credit1','credit2']
    holdcols+=[op+'_'+metric for op in ['cut','open','close','joint'] for metric in ['eligible','spot','pv','loss','recovery','wait_capped','rival','rival_d']]
    cells={}
    for m,a,k in SCENES:
        name=key(m,a,k)
        for c,(lr,sig,mult) in enumerate(grid(m,a)):
            records=[lookup['dev',m,a,k,c,s]['flat'] for s in seeds('dev')]
            info=dict(market=m,algorithm=a,memory=NAMES[k],cell=c,lr=lr,sd=sig,mult=mult,n=len(records),
                fixed=int(c==fixed(m,a)),selected=int(c==selection[name]['winner']))
            gridrows.append(dict(**info,**{x:avg(records,x) for x in holdcols if x!='fixed'},fixed_fraction=avg(records,'fixed')))
        for role in ROLES:
            c=fixed(m,a) if role=='fixed' else selection[name]['winner']
            ids=dict(market=m,algorithm=a,memory=NAMES[k],role=role,cell=c)
            trial=[lookup['test',m,a,k,c,s] for s in seeds('test')]
            obs=[r['flat'] for r in trial];cells[m,a,k,role]=obs
            for s in seeds('test'):membership.append(dict(**ids,seed=s))
            row=dict(**ids,n=len(obs))
            for x in holdcols:
                stat=as_stats(obs,x)
                if stat['n']:long.append(dict(**ids,metric=x,**stat))
                row[x]=stat['mean']
            aggregates.append(row)
            hist=collections.defaultdict(list);reset=collections.defaultdict(list)
            for r in trial:
                for y in r['history']:hist[y['shock'],y['source'],y['lag']].append(y)
                for y in r['truncation']:reset[y['lag']].append(y)
            for (shock,source,lag),samples in hist.items():
                for metric in ('price','credit','signed_p','signed_d'):
                    if m=='price' and metric in ('credit','signed_d'):continue
                    cstat=as_stats(samples,metric)
                    lags.append(dict(**ids,shock=shock,source=source,lag=lag,metric=metric,valid=sum(e['n'] for e in samples),**cstat))
            for lag,samples in reset.items():
                for metric in ('price','credit','signed_p','spot','pv'):
                    if m=='price' and metric=='credit':continue
                    trunc.append(dict(**ids,lag=lag,metric=metric,**as_stats(samples,metric)))
            for op in trial[0]['shock']:
                pool=[item['shock'][op] for item in trial if item['shock'][op]['n']]
                for metric in ['trace','dtrace','income']:
                    if not pool or not len(pool[0][metric]):continue
                    v=np.stack([x[metric] for x in pool])
                    for day,y in enumerate(v.T):trace.append(dict(**ids,operation=op,measure=metric,t=day+1,**mean_ci(y)))
    for m,a,role in itertools.product(MKT,ALG,ROLES):
        for metric in holdcols:
            family=[]
            for u,v in [(2,1),(4,1),(8,1),(0,1),(0,8)]:
                dif=[float(x[metric])-float(y[metric]) for x,y in zip(cells[m,a,u,role],cells[m,a,v,role]) if x.get(metric) is not None and y.get(metric) is not None]
                if not dif:continue
                ng=sum(e<0 for e in dif);pos=sum(e>0 for e in dif)
                ps=binomtest(pos,ng+pos).pvalue if ng+pos else 1.
                family.append(dict(market=m,algorithm=a,role=role,metric=metric,comparison=NAMES[u]+'-'+NAMES[v],**mean_ci(dif),positive=pos,negative=ng,sign_p=ps))
            high=0.
            for i,r in enumerate(sorted(family,key=lambda r:r['sign_p'])):
                high=max(high,min(1.,r['sign_p']*(len(family)-i)));r['holm_sign_p']=high
            cont.extend(family)
    for m,a,k in SCENES:
        for metric in holdcols:
            diff=[float(x[metric])-float(y[metric]) for x,y in zip(cells[m,a,k,'tuned'],cells[m,a,k,'fixed']) if x.get(metric) is not None and y.get(metric) is not None]
            if diff:effects.append(dict(market=m,algorithm=a,memory=NAMES[k],metric=metric,**mean_ci(diff)))
    return dict(grid=gridrows,holdout=aggregates,intervals=long,paired=cont,tuning=effects,membership=membership,
                memory_effects=lags,truncations=trunc,shock_paths=trace)
def compile_results():
    selection=select();t0=time.perf_counter()
    alljobs=jobs('dev')+jobs('test',selection)
    assert len(alljobs)==len(set(alljobs))
    lookup={};trials=[];influences=[];rewards=[];resets=[];deviations=[];cycles=[]
    with ThreadPoolExecutor(6) as pool, gzip.open(PUB/'records.jsonl.gz','wt',encoding='utf8',compresslevel=5) as f:
        for i,(q,h) in enumerate(pool.map(read_trial,alljobs)):
            j=alljobs[i];assert j==tuple(q['job']);ids=props(j)
            f.write(json.dumps([q,h],allow_nan=False,separators=(',',':'))+'\n')
            base=flat(q,h);st,m,a,k,c,s=j;x,y,mult=grid(m,a)[c]
            trials.append(dict(**ids,lr=x,sd=y,mult=mult,**base))
            for r in q['history']:influences.append(dict(**ids,**r))
            for r in q.get('truncation',[]):resets.append(dict(**ids,**r))
            for r in q['impulses']:rewards.append(dict(**ids,**{n:v for n,v in r.items() if n not in ['trace','dtrace','income']}))
            for b in h['responses']:
                deviations.append(dict(**ids,**{n:v for n,v in b.items() if n not in ('hashes','selection','solve')},
                    **{f'hash{ii}':v for ii,v in enumerate(b['hashes'])},**{f'valid{ii}':v for ii,v in enumerate(b['selection'])}))
            if 'cycles' in q:cycles.append(dict(**ids,**{'length'+str(pos):n for pos,n in enumerate(q['cycles']) if pos>=2}))
            lookup[j]=dict(flat=base,history=q['history'],truncation=q.get('truncation',[]),shock=average_impulses(q))
            if i%500==0:print('Verified',i,round(time.perf_counter()-t0,1),flush=True)
    extra=summary_for(lookup,selection)
    for name,rows in dict(**extra,seeds=trials,history_seeds=influences,impulses=rewards,truncation_seeds=resets,responses=deviations,cycles=cycles).items():
        csv_out(name,rows)
    dump(PUB/'summary.json',{k:v for k,v in extra.items() if k!='shock_paths'})
    dev=2560;test=len(alljobs)-dev
    receipt=dict(dev=dev,test=test,models=len(alljobs),responses_dev=2*dev,responses_test=6*test,
        market_periods=len(alljobs)*7680000,response_periods=(dev*2*500+test*6*2500)*3072,
        models_checked=len(alljobs)+dev*2+test*6,zero_placebo=True,grids=len(extra['grid']),groups=len(extra['holdout']),
        seconds=time.perf_counter()-t0)
    assert receipt['grids']==640 and receipt['groups']==40
    dump(PUB/'verified.json',receipt);print(receipt)
if __name__=='__main__':compile_results()
