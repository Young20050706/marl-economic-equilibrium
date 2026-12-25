"""Build the seed-level evidence, weight index, independent-seed intervals and grouped tables."""
from common import *
import argparse
MEM=(HERE/'mem_plan.py').is_file()
if MEM:
    from mem_eval import jobs,VER,EV
else:
    from econ_eval import jobs,VER,EV,markets,anchors,theory
import pandas as pd
from functools import lru_cache
from scipy.stats import binomtest
from itertools import islice
PUB=HERE.parent/'publication'
def emit(filename,df):
    df.to_csv(PUB/(filename+'.csv'),index=False,encoding='utf-8-sig',float_format='%.14g')
def pull(j):
    path=rootof(j)
    z,meta=readtask(j,VER)
    m=load(path/'metrics.json')
    assert m['model_sha']==meta['sha256'] and m['eval_sha']==EV and m['id']==j[4]
    assert digest(js(j).encode())==meta['config_hash']
    assert z['w0'].shape[0]==34 and str(z['job'][4])==j[4] and len(z['curve'])==101
    base=dict(job_id=j[4],phase=j[0],algorithm=j[1],seed=j[-1],periods=meta['periods'],updates=meta['updates'])
    if MEM:
        base.update(model='K8' if j[3] else 'LSTM',config=j[5],b=j[6],H=j[7],T=j[8],cell=28)
        assert len(m['data']['history'])==18
        if not j[3]:assert z['w2'].shape[-2:]==(j[7],4*j[7])
    else:
        base.update(mode=j[2],cell=j[3],**markets()[j[5]])
        if j[2]=='static':assert m['data']['pure_mask']==int(theory()[0][j[5]]['pure_mask'])
    v=m['data'];row={**base,**{k:u for k,u in v.items() if not isinstance(u,(dict,list))}}
    idx=dict(**base,path=str(path/'model.npz'),sha256=meta['sha256'],bytes=meta['bytes'],code=VER,config_hash=meta['config_hash'],eval_sha=EV,saved_at=meta['at'],batch_seconds=meta['seconds_batch'],evaluation_seconds=m['seconds'])
    sides=[]
    for x in v.get('cut_sides',[]):
        sides.append({**base,**{k:y for k,y in x.items() if not isinstance(y,(dict,list))}})
    if sides:
        assert len(sides)==2 and v['n']==sum(x['n'] for x in sides) and v['attempts']==1024
        if v['n']:assert abs(v['all_pv']-v['cut_pv']*v['cut_rate'])<1e-10
    hs=[{**base,**x} for x in v.get('history',[])]
    return row,idx,sides,hs,z['curve']
@lru_cache(None)
def boot_ids(n):
    return np.random.default_rng(12222026+n).integers(n,size=(10000,n))
def estimates(v):
    v=np.array(v,dtype=float)
    v=v[np.isfinite(v)];n=len(v)
    if not n:return dict(n=0,mean=np.nan,lo=np.nan,hi=np.nan,sd=np.nan)
    lo,hi=np.quantile(v[boot_ids(n)].mean(1),[.025,.975]) if n>1 else (np.nan,np.nan)
    return dict(n=n,mean=float(v.mean()),lo=lo,hi=hi,sd=float(v.std(ddof=1)) if n>1 else np.nan)
def summarize(frame,keys,metrics,interval=True):
    buffer=[]
    for k,g in frame.groupby(keys,sort=False,dropna=False):
        if not isinstance(k,tuple):k=(k,)
        one=dict(zip(keys,k));one['seeds']=len(g)
        for name in metrics:
            if name not in g:continue
            vals=np.array(g[name].tolist(),dtype=float)
            if not np.isfinite(vals).any():continue
            if interval:
                q=estimates(vals);one[name]=q['mean']
                for suffix in ('lo','hi','n','sd'):one[name+'_'+suffix]=q[suffix]
            else:one[name]=float(np.nanmean(vals))
        buffer.append(one)
    return pd.DataFrame(buffer)
def paired(frame,cases,metrics,identity):
    rows=[];detail=[]
    for key,group in frame.groupby(identity,dropna=False,sort=False) if identity else [((),frame)]:
        if not isinstance(key,tuple):key=(key,)
        for name,sel1,sel0 in cases(group):
            x=sel1.set_index('seed');y=sel0.set_index('seed')
            assert len(x)==len(y)==12 and set(x.index)==set(y.index) and x.index.is_unique
            z=pd.DataFrame(index=x.index)
            for metric in metrics:
                if metric not in x:continue
                v=x[metric].astype(float)-y[metric].astype(float)
                if not v.notna().any():continue
                z[metric]=v
                q=estimates(v);up=int((v>0).sum());down=int((v<0).sum());n=up+down
                rows.append({**dict(zip(identity,key)),**dict(contrast=name,metric=metric,**q,up=up,down=down,tie=q['n']-n,sign_p=binomtest(up,n).pvalue if n else 1.)})
            for seed,v in z.iterrows():detail.append({**dict(zip(identity,key)),**dict(contrast=name,seed=seed),**v.to_dict()})
    return pd.DataFrame(rows),pd.DataFrame(detail)
def memory_tables(df,history,preview):
    cols=['price','profit','delta','sales','delayed','one','neither','both','profit_diff','price_diff','fixed','rotate','switch','stable','cut_rate','cut_spot','cut_pv','cut_equiv','cut_rival','cut_loss','all_spot','all_pv','all_equiv','price0','price1','profit0','profit1','credit1','credit2']
    hcols=['price','credit','signed_p','signed_d']
    keys=['phase','model','config','b','H','T']
    group=summarize(df,keys,cols)
    group['cut_n']=df.groupby(keys,sort=False).n.sum().to_numpy()
    group['attempts']=group['seeds']*1024
    emit('summary',group)
    hkeys=keys+['shock','lag']
    h=summarize(history,hkeys,hcols)
    h['valid_total']=history.groupby(hkeys,sort=False).n.sum().to_numpy()
    emit('history_summary',h)
    grid=group[group.phase=='screen'].sort_values(['delta','b','H','T'],ascending=[False,True,True,True])
    emit('grid',grid)
    if preview:return
    assert len(grid)==60 and (grid.seeds==4).all()
    assert len(history)==18*len(df)
    winner=load(ROOT/'winner.json')
    assert list(grid.iloc[0][['b','H','T']])==[winner['best'][k] for k in ('b','H','T')]
    dump(PUB/'winner.json',winner)
    def cases(g):
        k8=g[g.model=='K8'];base=g[g.config=='LSTM_b1_h32_t32']
        for b in [0,2,3,4]:
            yield f'b{b}-b1',g[g.config==f'LSTM_b{b}_h32_t32'],base
        for b in range(5):
            yield f'K8-b{b}',k8,g[g.config==f'LSTM_b{b}_h32_t32']
        if (g.phase=='winner').any():
            w=g[g.phase=='winner']
            yield 'winner-b1',w,base
            yield 'K8-winner',k8,w
    for suffix,f,metrics,ids in [('',df,cols,[]),('_history',history,hcols,['shock','lag'])]:
        x,y=paired(f[f.phase!='screen'],cases,metrics,ids)
        emit('paired'+suffix,x);emit('paired'+suffix+'_seeds',y)
    orig=pd.read_csv(HERE.parent/'reference/publication/holdout.csv')
    orig=orig[(orig.market=='credit')&(orig.algorithm=='mappo')&(orig.role=='fixed')&orig.memory.isin(['K8','LSTM'])]
    assert len(orig)==2
    emit('legacy_holdout',orig)
def econ_tables(df,preview):
    x=df[df.phase!='repeat'].copy()
    cols=['pA','pB','p_avg','one','both','neither','a_only','b_only','price','profit','sales','cash_paid','cash_access','credit_access','cash','credit','price0A','price1A','price0B','price1B','profitA','profitB','gainA','gainB','gain','sym_err','pure','mixed','match','miss','multiple','stable','dist','pure_dist','sym_dist','sym_match','abs_bias']
    x['p_avg']=(x.pA+x.pB)/2;x['abs_bias']=(x.pA-x.pB).abs()
    x['miss']=np.where(x.label=='unavailable',np.nan,(x.label=='miss').astype(float));x['multiple']=np.where(x.label=='unavailable',np.nan,(x.label=='multiple').astype(float))
    x['pure']=np.where(x['pure_mask']==0,np.nan,x.pure.astype(float))
    x['mixed']=np.where((x.sym_prob>0)&(x.sym_prob<1),x.mixed.astype(float),np.nan)
    keys=['market_id','algorithm','phase']
    anchors0=x[x.phase=='holdout'];y=x[x.phase=='screen']
    vals=[k for k in cols if k in x]
    means=y.groupby(keys,sort=False)[vals].mean(numeric_only=False).reset_index()
    meta=pd.read_csv(HERE/'inputs/markets.csv').merge(pd.read_csv(HERE/'inputs/theory_by_market.csv'),on='market_id',validate='1:1')
    merged=means.merge(meta,on='market_id',validate='m:1');merged['seeds']=4
    emit('grid',merged)
    if preview:return
    assert len(merged)==6934 and len(anchors0)==384 and (y.groupby(keys).size()==4).all()
    assert len(y[y.label=='unavailable'])==72
    holds=summarize(anchors0,keys,cols)
    emit('holdout',holds.merge(meta,on='market_id',validate='m:1'))
    def cases(g):
        yield 'MAPPO-REINFORCE',g[g.algorithm=='mappo'],g[g.algorithm=='reinforce']
    comp,det=paired(anchors0,cases,cols,['market_id'])
    emit('paired',comp);emit('paired_seeds',det)
    rep=df[df.phase=='repeat'].copy()
    assert len(rep)==192
    rep['p_avg']=(rep.pA+rep.pB)/2
    rcols=['pA','pB','p_avg','one','both','neither','a_only','b_only','price','profit','sales','cash_paid','cash_access','credit_access','fixed','rotate','switch','cut_rate','cut_spot','cut_pv','cut_equiv','cut_loss','cut_rival_p','all_spot','all_pv','all_equiv']
    repsum=summarize(rep,keys,rcols)
    repsum['cut_n']=rep.groupby(keys,sort=False).n.sum().to_numpy()
    emit('repeat',repsum.merge(meta,on='market_id',validate='m:1'))
    stats=[]
    for a,sub in y.groupby('algorithm'):
        for k,idx in [('all',np.ones(len(sub),bool)),('term',sub.family.str.contains('term')),('fee',sub.family.str.contains('fee')),('funding',sub.family=='funding'),('pure_possible',sub.pure_mask>0),('no_pure_sym',(sub.pure_mask==0)&sub.sym_prob.notna()),('both_pure_mixed',(sub.pure_mask>0)&(sub.sym_prob>0)&(sub.sym_prob<1)),('pure_role_unique',sub.pure_mask.isin([2,4]))]:
            v=sub[idx]
            stats.append(dict(algorithm=a,subset=k,markets=v.market_id.nunique(),runs=len(v),denominator=v.match.count(),any_match=v.match.sum(),pure_match=v.pure.sum(),mixed_match=v.mixed.sum(),pure_possible=v.pure.count(),mixed_possible=v.mixed.count(),multiple=v.multiple.sum(),miss=v.miss.sum(),unavailable=(v.label=='unavailable').sum(),mean_gain=v.gain.mean(),mean_stable=v.stable.mean(),median_gain=v.gain.median()))
    emit('match_counts',pd.DataFrame(stats))
    bb=[]
    for (a,t),g in merged[merged.family.str.contains('term')].groupby(['algorithm','term']):
        g=g.sort_values('share')
        def span(q):
            v=g.loc[q,'share_milli'].to_numpy()
            if not len(v):return np.nan,np.nan,0,0
            return v[0]/10,v[-1]/10,len(v),1+int((np.diff(v)>1).sum())
        for name,q in [('pure_role_possible',(g.pure_mask.astype(int)&6)>0),('no_pure',g.pure_mask==0),('both_possible',g.pure_mask==8),('one_ge50',g.one>=.5),('any_ge50',g.neither<=.5),('both_ge50',g.both>=.5)]:
            lo,hi,n,segments=span(q);bb.append(dict(algorithm=a,term=t,category=name,min_pp=lo,max_pp=hi,cells=n,segments=segments))
    emit('boundaries',pd.DataFrame(bb))
def build(phase,workers):
    global PUB
    jj=jobs(phase);preview=phase!='all'
    if preview:PUB=HERE.parent/('preview_'+phase)
    PUB.mkdir(exist_ok=True)
    assert len(jj)==len({j[4] for j in jj})
    assert preview or len(jj) in ((312,324) if MEM else (28312,))
    rows=[];index=[];sides=[];history=[];curves=[];t=time.monotonic()
    if not MEM:theory()
    with ThreadPoolExecutor(workers) as pool:
        for offset in range(0,len(jj),512):
            for r,i,s,h,c in pool.map(pull,jj[offset:offset+512]):
                rows.append(r);index.append(i);sides.extend(s);history.extend(h);curves.append(c)
            if not offset%4096:print('rehash',len(rows),round(time.monotonic()-t,1),flush=True)
    df=pd.DataFrame(rows);idx=pd.DataFrame(index)
    assert df.job_id.is_unique and idx.path.is_unique and idx.sha256.is_unique and (df.updates==2500).all()
    for c in df.columns:
        if df[c].dropna().map(type).isin([bool,np.bool_]).all() and df[c].notna().any():df[c]=df[c].astype(float)
    for c in ('share','fee_yuan','pv_A','pv_B','term','share_milli','fee_1e4','anchor'):
        if c in df:df[c]=pd.to_numeric(df[c])
    emit('seeds',df);emit('weights',idx)
    if sides:emit('cuts_by_firm',pd.DataFrame(sides))
    cc=np.stack(curves)
    assert cc.shape==(len(jj),101,6)
    np.savez_compressed(PUB/'training_curves.npz',curve=cc,updates=np.r_[1,np.arange(25,2501,25)],job_id=df.job_id.to_numpy(dtype='U64'))
    if MEM:
        hist=pd.DataFrame(history);emit('history_seeds',hist);memory_tables(df,hist,preview)
    else:econ_tables(df,preview)
    status=dict(date=stamp(),count=len(df),phases=df.phase.value_counts().to_dict(),steps=int(df.periods.sum()),versions=[VER,EV],bytes=int(idx.bytes.sum()),weights_checked=len(index),checked_seconds=round(time.monotonic()-t,2))
    dump(PUB/'verified.json',status);print(status,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',default='all',nargs='?');ap.add_argument('--workers',default=4,type=int)
    args=ap.parse_args();build(args.phase,args.workers)
