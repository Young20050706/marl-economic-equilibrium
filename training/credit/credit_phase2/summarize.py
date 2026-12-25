"""Strict record verification, matched-seed inference and reusable statistics."""
import csv,io,gzip,os,sys,hashlib,json,collections,itertools,time,zipfile,platform,importlib.metadata as im
from concurrent.futures import ThreadPoolExecutor
from .game import *
from .train import batches
from .paper import boot,wilson,AN
from . import evaluate
PUB=ROOT/'publication'
PUB.mkdir(exist_ok=True)
ROLES=['original','previous','restricted','expanded']
COMMON=['stable','price','profit','sales','one','both','neither','gain','delta','price_gain','credit_gain','joint_gain','credit_rate','delayed']
STATIC=['near','passed','pure','mixed','pure_pass','error','role_error','a_is_credit','b_is_credit']
REPEAT=['fixed','rotate','othercycle','switch','conditional_switch','run_length','mesh','sim_se','forecast_gap','worst','any_response','predicted']
def save_csv(name,rows):
    assert rows
    with (PUB/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
def average(data,key):
    sample=[x[key] for x in data if x.get(key) is not None]
    return float(np.mean(sample)) if sample else None
def bymode(rec,mode):
    return [r for r in rec['responses'] if r['mode']==mode]
def flat(rec):
    stage,a,v,c,s=rec['job'];x,y,m=rec['params']
    fields=dict(stage=stage,algorithm=a,market=v,cell=c,seed=s,lr=x,exploration=y,multiplier=m,periods=rec['periods'],
                core=int(c<oldsize(a,v)),model_sha=rec['source'],replay_sha=rec.get('paths_sha'),seconds=rec['seconds'])
    r={**fields,**{k:rec[k] for k in COMMON+STATIC+REPEAT if k in rec}}
    r['credit_rate']=float(np.mean([q['credit'] for q in rec['firms']]))
    if v=='static':
        r.update(price_gain=max(f['price_gain'] for f in rec['firms']),credit_gain=max(f['credit_gain'] for f in rec['firms']) if stage!='closed' else None,
                 joint_gain=r['gain'],delayed=sum(f['delayed'] for f in rec['firms']),pure_pass=int(rec['pure'] and rec['passed']),
                 a_is_credit=int(rec['pure'] and rec['role']==1),b_is_credit=int(rec['pure'] and rec['role']==0 and stage!='closed'))
    else:
        for name in ('price','credit','joint'):
            vals=bymode(rec,name)
            r[name+'_gain']=max(0.,max(x['gain'] for x in vals)) if vals else None
        joint=bymode(rec,'joint')
        durations=[f['duration'] for f in rec['firms'] if f['duration'] is not None]
        r.update(run_length=float(np.mean(durations)) if durations else None,
            mesh=max(abs(h['mesh']) for h in rec['responses']),sim_se=max(h.get('se',0.) for h in joint),
            forecast_gap=max(abs(h.get('predicted',h['gain'])-h['replay' if 'replay' in h else 'gain']) for h in joint),
            worst=max(h['worst'] for h in joint),any_response=int(r['gain']>.01*evaluate.theory_rows()['open' if stage!='closed' else 'closed']['grid' if a in ALG[:2] else 'continuous']['pi_n']),
            predicted=max(0.,max(h.get('predicted',h['gain']) for h in joint)))
        for name in replay_shocks(rec):
            r.update({name+'_'+k:v for k,v in shock(rec,name).items()})
    return r
def replay_shocks(rec):return list(dict.fromkeys(row['kind'] for row in rec['shocks']))
def shock(rec,name):
    block=[q for q in rec['shocks'] if q['kind']==name]
    total=sum(q['n'] for q in block)
    r=dict(active=total/sum(q['attempts'] for q in block),n=total)
    for k in ['spot','pv','loss','back','rival_p','rival_d']:
        r[k]=sum(q[k]*q['n'] for q in block if q['n'])/total if total else None
    return r

def get_checked(j):
    d=folder(j);rec=read(d/'result.json')
    assert rec['job']==list(j) and rec['periods']==BUDGET and rec['params']==list(configs(j[1],j[2])[j[3]])
    assert sha(d/'model.npz')==rec['source']
    if j[2]=='repeated':
        assert sha(d/'paths.npz')==rec['paths_sha']
        assert abs(rec['one']+rec['both']+rec['neither']-1)<1e-8
        assert all(h['residual']<.0000021 for h in rec['responses'])
        assert len(rec['shocks'])==(4 if j[0]=='closed' else 8)
        assert all(0<=h['n']<=512 for h in rec['shocks'])
        if j[1] in ALG[:2]:
            assert min(h['gain'] for h in rec['responses'])>=-1.e-9
    if j[0]=='closed':assert rec['both']==rec['one']==0 and rec['sales']<=.8+1e-9
    assert 0<=rec['sales']<=1 and abs(rec['profit']-average(rec['firms'],'profit'))<1e-9
    return rec

def config_for(a,v,role,stage,selection):
    idx=selection[a+'-'+v]['roles'][role]
    if stage=='closed':idx=configs(a,v).index((*configs(a,v)[idx][:2],1.))
    return idx
def stats(s,keys):
    return {k:average(s,k) for k in keys}
def intervalstat(seq,tag):
    mu=float(np.mean(seq))
    lo,hi=boot(seq,tag)
    return dict(n=len(seq),mean=mu,lo=lo,hi=hi)
def pair(data,baseline,tag,keys):
    assert set(data)==set(baseline)
    out={}
    for k in keys:
        xs=[float(data[s][k])-float(baseline[s][k]) for s in sorted(data) if data[s].get(k) is not None and baseline[s].get(k) is not None]
        if xs:
            out[k]=dict(**intervalstat(xs,tag+k),positive=sum(x>0 for x in xs),negative=sum(x<0 for x in xs))
    return out
def grid_stats(lookup):
    rows=[]
    for a,v in itertools.product(ALG,MODES):
        for c,(x,y,m) in enumerate(configs(a,v)):
            vals=[lookup[j] for j in jobs(a,v,'dev',[c])]
            row=dict(algorithm=a,market=v,cell=c,lr=x,exploration=y,multiplier=m,core=int(c<oldsize(a,v)),n=len(vals))
            rows.append(dict(**row,**stats(vals,COMMON+(STATIC if v=='static' else REPEAT))))
    return rows
def summarize():
    start=time.time()
    selection=read(ROOT/'selection.json')
    evaluate.rank()
    ordered=list(batches(ALG,'dev'))+list(batches(ALG,'test'))
    assert len(set(ordered))==len(ordered) and len(ordered)<=10208
    assert all(set(seeds(a,v)).isdisjoint(seeds(a,v,True)) for a in ALG for v in MODES)
    lookup={};firms=[];imp=[];br=[];curves=[];triallog=[]
    with gzip.open(PUB/'records.jsonl.gz','wt',encoding='utf8',compresslevel=5) as f,ThreadPoolExecutor(7) as pool:
        for i,rec in enumerate(pool.map(get_checked,ordered)):
            j=tuple(rec['job'])
            row=flat(rec);lookup[j]=row
            f.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
            key={k:row[k] for k in ('stage','algorithm','market','cell','seed')}
            for b,firm in enumerate(rec['firms']):firms.append(dict(**key,firm=b+1,**firm))
            if j[2]=='repeated':
                for h in rec['responses']:br.append(dict(**key,**h))
                for h in rec['shocks']:
                    imp.append(dict(**key,**{k:v for k,v in h.items() if k not in ('path','gain_path')}))
                    if h['n']>0 and j[0]!='dev':
                        for t,(ab,gain) in enumerate(zip(h['path'],h['gain_path'])):
                            curves.append(dict(**key,firm=h['i']+1,kind=h['kind'],t=t+1,n=h['n'],p1=ab[0],p2=ab[1],d1=ab[2],d2=ab[3],gain=gain))
            if i%1500==0:print('Verified',i,round(time.time()-start,1),flush=True)
    grid=grid_stats(lookup)
    assert len(grid)==346 and sum(g['n'] for g in grid)==7264
    summaries=[];pairs=[];intervals=[];membership=[]
    for a,v in itertools.product(ALG,MODES):
        cache={}
        for role,st in itertools.product(ROLES,['open','closed']):
            c=config_for(a,v,role,st,selection)
            recs={s:lookup[st,a,v,c,s] for s in seeds(a,v,True)}
            cache[role,st]=recs
            ids=dict(algorithm=a,market=v,role=role,stage=st,cell=c)
            for s in recs:membership.append(dict(**ids,seed=s))
            raw=list(recs.values())
            keys=COMMON+(STATIC if v=='static' else REPEAT+[kind+'_'+k for kind in ['cut','open','close','joint'] for k in ['active','spot','pv','loss','back','rival_p','rival_d']])
            point=stats(raw,keys)
            summaries.append(dict(**ids,n=len(raw),**point))
            for k in keys:
                seq=[r[k] for r in raw if r.get(k) is not None]
                if not seq:continue
                if k in ['stable','near','pure','passed','pure_pass','mixed','a_is_credit','b_is_credit','any_response']:
                    lo,hi=wilson(sum(seq),len(seq))
                    stat=dict(n=len(seq),mean=point[k],lo=lo,hi=hi,method='Wilson')
                else:
                    stat=dict(**intervalstat(seq,str((a,v,c,st,k))),method='seed_bootstrap')
                intervals.append(dict(**ids,metric=k,**stat))
        for role,st in itertools.product(ROLES,['open','closed']):
            comparisons=[('credit_minus_control',role,'closed')] if st=='open' else []
            if role=='expanded' and st=='open':comparisons.extend([('expanded_minus_'+ref,ref,'open') for ref in ROLES[:-1]])
            for name,r0,s0 in comparisons:
                d=pair(cache[role,st],cache[r0,s0],str((a,v,role,name)),keys)
                for k,info in d.items():pairs.append(dict(algorithm=a,market=v,role=role,contrast=name,metric=k,**info))
    for name,t in [('grid',grid),('seeds',list(lookup.values())),('firms',firms),('responses',br),('shocks',imp),('impulse_paths',curves),('holdout',summaries),('membership',membership),('paired',pairs),('intervals',intervals)]:
        save_csv(name,t)
    dump(PUB/'summary.json',dict(grid=grid,holdout=summaries,paired=pairs,intervals=intervals))
    count=collections.Counter(j[0] for j in ordered)
    assert count['dev']==7264
    receipt=dict(checked=len(lookup),counts=count,real_periods=len(lookup)*BUDGET,dev_periods=7264*BUDGET,
                 planning_per_firm=sum(5*BUDGET for j in ordered if j[1]=='dyna'),files_with_replays=len([j for j in lookup if j[2]=='repeated']),
                 seconds=time.time()-start,max_tabular_replay_error=max(r['residual'] for r in br if r['algorithm'] in ALG[:2]),
                 max_neural_grid_difference=max(abs(r['mesh']) for r in br if r['algorithm'] in ALG[2:]),
                 python=platform.python_version(),versions={k:im.version(k) for k in ['scipy','numpy','numba','torch','psutil']})
    dump(PUB/'verified.json',receipt)
    print(receipt)
if __name__=='__main__':summarize()
