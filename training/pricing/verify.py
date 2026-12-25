"""Independent checks on results of the fixed-budget sweep.
No training is started. All values are recomputed from stored policies or path arrays.
"""
from pathlib import Path
import json,sys,math,hashlib,argparse,os,time
from collections import Counter
from sweep import (TABLE, METHODS, VARS, BUDGET, PRICE_TOL, WINDOW, BATCH, read, sha, write_json,
                   configs, seeds, folder, base, rank, protocol, ROOT)
import numpy as np

def same(a,b,tol=2e-10):
    if np.shape(a)!=np.shape(b) or not np.allclose(a,b,atol=tol,rtol=0):
        raise ValueError((a,b,tol))

def reward_table(cal):
    prices=np.array(cal['prices'])
    u=np.exp((cal['quality']-prices)/cal['mu'])
    payoff=((prices-cal['cost'])*u)[:,None]/(u[:,None]+u[None,:]+1)
    return prices,payoff

def values(g,pi,disc):
    # Independent of the original 225-state policy-iteration code.
    # For a given observed state the opponent's deterministic action determines
    # the entire optimization problem, leaving only 15 values per firm.
    states=np.arange(225)
    V=np.zeros(225);W=np.zeros(15)
    a,b=g
    suc=15*a+b
    per=pi[a,b]
    # Explicitly evaluate the baseline via repeated doubling of a deterministic path.
    V=per.copy()
    beta=disc
    for _ in range(11):
        V=V+beta*V[suc];suc=suc[suc];beta*=beta
    for k in range(550):
        t=(pi+disc*W[b].reshape(15,15)).max(axis=0)
        if np.max(np.abs(W-t))<5e-13:break
        W=t
    else:raise ArithmeticError('iteration did not converge')
    assert np.min(t[b]-V)>-5e-10
    return (1-disc)*(t[b]-V)

def verify_row(w,j,version,cal,check_files):
    stage,a,v,c,s=j
    d=folder(w,j)
    r=read(d/'result.json')
    assert r['id']==version+'/'+'/'.join(map(str,j))
    assert [r[k] for k in ('stage','algo','variant','c','seed')]==list(j)
    assert (r['x'],r['y'])==configs(a,v)[c]
    assert r['baseline']==(c==base(a,v))
    assert r['periods']==BUDGET
    for val in r.values():
        if isinstance(val,float):assert math.isfinite(val)
    assert 1.4-1e-10<=r['price']<=2.1+1e-10
    assert r['gain']>=-1e-10
    assert r['delta']<1.00001
    ref=cal['competitive_profit'];mx=cal['joint_profit_per_firm']
    same(r['delta'],(r['profit']-ref)/(mx-ref))
    if not check_files:return r
    e=read(d/'primary_evaluation.json')
    assert e['evaluation_id']==version and e['periods']==BUDGET
    assert r['stable']==all(e['stable_firms'])==e['stable']
    pat=d/('primary.npz' if a in TABLE else 'primary.pt')
    assert r['weight_sha']==e['weight_sha256']==sha(pat)
    grid,pi=reward_table(cal)
    if a in TABLE:
        with np.load(pat,allow_pickle=False) as z:
            assert z['identity'].item()==r['id'] and int(z['step'])==BUDGET
            g=z['policy']
            assert np.array_equal(z['q'].argmax(2),g)
            assert bool(np.all(z['age']>=WINDOW))==r['stable']
    else:
        import torch
        snap=torch.load(pat,map_location='cpu',weights_only=True)
        assert snap['identity']==r['id'] and snap['update']*BATCH==BUDGET
        q=snap['quantiles'].numpy()
        assert q.shape[0]==34
        assert bool(np.max(np.ptp(q,axis=0))<=PRICE_TOL)==r['stable']
        for t in snap['actor'].values():assert np.all(np.isfinite(t.numpy()))
    if v=='static':
        assert r['correct']==all(f['abs_error']<=.01 and f['br_gain']<=.01*ref for f in e['firms'])
        assert r['both']==(r['correct'] and r['stable'])
        same(r['err'],max(f['abs_error'] for f in e['firms']))
        if a in TABLE:
            acts=g[:,0];pay=pi[acts,acts[::-1]];best=pi[:,acts[::-1]].max(0)
            same(r['profit'],pay.mean());same(r['price'],grid[acts].mean())
            same(r['gain'],(best-pay).max());same(r['err'],abs(grid[acts]-1.5).max())
            same(r['loss'],np.mean((best-pay)/best))
        else:
            # Check against a separate quadrature (96 nodes) and scalar minimization.
            from scipy.optimize import minimize_scalar
            from scipy.special import ndtr
            from aer_phase1.evaluation import Frozen
            loc,sd=Frozen(snap['actor']).parameters(np.full((1,2),.5));loc=loc[0]
            roots,weights=np.polynomial.legendre.leggauss(96)
            def nodes(m,s):
                l=max(-m/s,-10.);h=min((1-m)/s,10.)
                z=l+(h-l)*(roots+1)/2
                w=np.r_[ndtr(-m/s),weights*(h-l)*np.exp(-z*z/2)/(2*np.sqrt(2*np.pi)),ndtr((m-1)/s)]
                return np.r_[1.4,1.4+.7*(m+z*s),2.1],w
            for i in (0,1):
                p1,w1=nodes(loc[i],sd[i]);p2,w2=nodes(loc[1-i],sd[1-i])
                def profit(px):
                    u=np.exp((cal['quality']-px)/cal['mu'])
                    return (px-1)*u/(1+u+np.exp((cal['quality']-p2)/cal['mu']))
                reward=w1@profit(p1[:,None])@w2
                alt=-minimize_scalar(lambda p:-profit(p)@w2,bounds=(1.4,2.1),method='bounded',
                                     options={'xatol':1.e-13}).fun
                same(e['firms'][i]['mean_price'],p1@w1)
                same(e['firms'][i]['profit'],reward,1e-9)
                same(e['firms'][i]['br_gain'],alt-reward,1e-9)
        return r
    assert e['measured_periods']==512 and e['burn']==256 and e['probe_periods']==256
    paths=d/'primary_paths.npz'
    assert r['path_sha']==sha(paths)==e['paths_sha256']
    with np.load(paths,allow_pickle=False) as z:
        pr=z['prices'];pf=z['profits']
        assert pr.shape==pf.shape==(512,2)
        same(r['price'],pr.mean());same(r['profit'],pf.mean())
        ix=np.rint(z['start']*14).astype(int)
        gains=[];cuts=[];spot=[];recover=[]
        for firm in (0,1):
            n=firm+1
            if a in TABLE:
                actions=g if firm==0 else g[::-1,:].reshape(2,15,15).transpose(0,2,1).reshape(2,225)
                idx=15*ix[:,firm]+ix[:,1-firm]
                sol=values(actions,pi,cal['discount'])
                saved=z[f'all_states_{n}']
                if firm==1:saved=saved.reshape(15,15).T.ravel()
                same(sol,saved)
                same(sol[idx],z[f'deviation_{n}'],2e-6)
                gains.append(sol[idx].mean())
            else:
                gains.append(z[f'deviation_{n}_65'].mean())
                same(e['responses'][firm]['mesh_delta'],gains[-1]-z[f'deviation_{n}_33'].mean())
            ok=z[f'cut_{n}_active']
            cuts.extend(z[f'cut_{n}_gain'][ok].tolist())
            spot.extend(z[f'cut_{n}_spot_gain'][ok].tolist())
            recover.extend((z[f'cut_{n}_recovered'][ok]>0).tolist())
        same(r['gain'],max(0.,max(gains)))
        same(r['avg_gain'],np.mean(gains))
        assert r['cuts']==len(cuts)
        if cuts:
            same(r['lose'],np.mean(np.array(cuts)<-1e-12));same(r['cut_total'],np.mean(cuts)/.05)
            same(r['cut_today'],np.mean(spot));same(r['recovery'],np.mean(recover))
        else:assert r['lose'] is None and r['cut_total'] is None
    return r

def collect(work,check_files=False,partial=False,scope=METHODS):
    cfg=read(work/'protocol.json')
    assert json.loads(json.dumps(protocol()))==cfg
    version=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    out=[];choices={}
    for a in scope:
        for v in VARS:
            pickfile=work/(a+'-'+v+'-choice.json')
            if pickfile.exists():
                picked=read(pickfile)
                assert json.loads(json.dumps(rank(work,a,v,version)))==picked
                choices[a,v]=picked['winner']
            elif not partial:raise FileNotFoundError(pickfile)
            for stage in ('dev','test'):
                if stage=='test' and (a,v) not in choices:continue
                cells=range(len(configs(a,v))) if stage=='dev' else sorted({base(a,v),choices[a,v]})
                for c in cells:
                    for s in seeds(a,v,stage):
                        job=(stage,a,v,c,s)
                        if partial and not (folder(work,job)/'result.json').exists():continue
                        try:r=verify_row(work,job,version,cfg['market'],check_files)
                        except Exception:
                            print('Failed:',job,flush=True);raise
                        out.append(r)
    return out,choices

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    ap.add_argument('--work',type=Path,default=ROOT/'results')
    ap.add_argument('--group',choices=['neural','table','both'],default='both')
    args=ap.parse_args()
    scope=METHODS if args.group=='both' else [a for a in METHODS if (a in TABLE)==(args.group=='table')]
    t=time.time()
    out,choice=collect(args.work,True,args.partial,scope)
    obj=dict(n=len(out),seconds=time.time()-t,by_stage=dict(Counter(r['stage'] for r in out)),
             by_algo=dict(Counter(r['algo'] for r in out)),verified='all available' if args.partial else 'complete',
             sha256=sha(args.work/'protocol.json'),max_mesh=max([r.get('mesh',0.) for r in out]+[0.]))
    if not args.partial and args.group=='both':write_json(args.work/'verified.json',obj)
    print(obj)
