"""Frozen continuous policies. Integrate over each clipped Gaussian conditional on the credit choice."""
from econ_plan import *
from credit_phase2.policy import Frozen,quad,price_mae
from scipy.optimize import minimize_scalar
from collections import defaultdict
@lru_cache(None)
def theory():
    r={z['market_id']:z for z in readrows(HERE/'inputs/theory_by_market.csv')}
    pure=defaultdict(list)
    for v in readrows(HERE/'inputs/profile_checks.csv'):
        assert (max(float(v[k]) for k in ('switch_gain_A','switch_gain_B'))<=1.e-10)==bool(int(v['is_pure_NE']))
        if int(v['is_pure_NE']):pure[v['market_id']].append((int(v['open_A']),int(v['open_B']),float(v['price_A']),float(v['price_B'])))
    assert all(sum(1<<(a+2*b) for a,b,*_ in pure[i])==int(x['pure_mask']) for i,x in r.items())
    assert len([i for i,x in r.items() if not pure[i] and x['sym_prob']==''])==9
    return r,pure
def revenue(p,d,a,f,v):
    u=np.exp((2.1-p)/.26);w=u*d
    c=(1-a)*u/(1+u.sum(-1,keepdims=True));z=a*w/(1+w.sum(-1,keepdims=True))
    return (p-1)*c+(v*p-1)*z-f*d,c,z
def parts(p,d,q,e,a,f,v):
    x=np.exp((2.1-p)/.26);y=np.exp((2.1-q)/.26)
    c=(1-a)*x/(1+x+y);z=a*d*x/(1+d*x+e*y)
    return (p-1)*c+(v*p-1)*z-f*d,c,z
def static(j,z):
    mid=j[5];a,f=j[6:8];v=j[8:10]
    ref,solutions=theory();th=ref[mid]
    pol=Frozen(z);mu,sd,prob=pol.params(None)
    prob=prob[:,0]
    distributions=[]
    for i in range(2):
        px,w=quad(mu[i,0],sd[i,0,:,None],80)
        weights=w*np.array([1-prob[i],prob[i]])[:,None]
        distributions.append((px.ravel(),np.repeat([0,1],px.shape[1]),weights.ravel(),(px*w).sum(1)))
    left,right=distributions
    r=dict(pA=prob[0],pB=prob[1],one=prob[0]+prob[1]-2*prob[0]*prob[1],both=prob.prod(),neither=(1-prob).prod(),
           a_only=prob[0]*(1-prob[1]),b_only=(1-prob[0])*prob[1])
    for i,name in enumerate('AB'):
        p,d,w,prices=distributions[i];q,e,t,_=distributions[1-i]
        u,c,l=parts(p[:,None],d[:,None],q,e,a,f,v[i])
        profit=w@u@t
        def best(action):
            def val(x):
                return parts(x,action,q,e,a,f,v[i])[0]@t
            opt=minimize_scalar(lambda x:-val(x),bounds=(1.4,2.1),method='bounded',options={'xatol':1e-12})
            assert opt.success
            grid=np.linspace(1.4,2.1,141)
            vals=val(grid[:,None])
            assert -opt.fun+1e-9>=vals.max(),(opt,mid)
            return max([(-opt.fun,opt.x),(vals[0],1.4),(vals[-1],2.1)])
        opts=[best(h) for h in (0,1)]
        which=int(opts[1][0]>opts[0][0]);val,bp=opts[which]
        assert val-profit>=-1e-8
        for key,value in dict(price=p@w,price0=prices[0],price1=prices[1],sd0=sd[i,0,0],sd1=sd[i,0,1],
                              profit=profit,cash=w@c@t,credit=w@l@t,cash_amount=(w*p)@c@t,sales=w@(c+l)@t,
                              gain=max(val-profit,0),best_credit=which,best_price=bp).items():r[key+name]=value
    for field in ('price','profit'):r[field]=(r[field+'A']+r[field+'B'])/2
    for field in ('cash','credit','cash_amount','sales'):r[field]=r[field+'A']+r[field+'B']
    r.update(cash_paid=r['cash_amount']/r['cash'],cash_access=r['cash']/(1-a),credit_access=r['credit']/a,gain=max(r['gainA'],r['gainB']))
    bd,pd=pol.stability()
    r.update(stable=bool(max(bd.max(),pd.max())<=.01),prob_drift=bd.max(),quote_drift=pd.max())
    def pe(i,h,px):return price_mae(mu[i,0,h],sd[i,0,h],px)
    def dist(x,y):return max(x/.05,y/.01)
    errors=[]
    for b0,b1,x,y in solutions[mid]:
        u=max(abs(prob[0]-b0),abs(prob[1]-b1))
        w=max(pe(0,b0,x),pe(1,b1,y))
        errors.append((dist(u,w),u,w,['neither','A','B','both'][b0+2*b1]))
    pure=False;mixed=False;ng=None
    if errors:
        ng,perr,qerr,branch=min(errors)
        pure=ng<=1+1e-8
        r.update(pure_dist=ng,pure_prob_err=perr,pure_quote_err=qerr,closest_pure=branch)
    if th['sym_prob']!='':
        b=float(th['sym_prob'])
        prob_err=abs(prob-b)
        qerr=max(pe(i,h,float(th[key])) for i in range(2) for h,key in enumerate(('sym_close_price','sym_open_price')) if (h==1 and b>0) or (h==0 and b<1))
        dv=dist(max(prob_err),qerr)
        r.update(sym_prob=b,sym_dist=dv,sym_err=prob_err.mean(),sym_maxerr=max(prob_err),sym_quote_err=qerr,sym_match=dv<=1+1e-8)
        if 0<b<1:
            mixed=bool(r['sym_match'])
            ng=min(ng,dv) if ng is not None else dv
    label=('unavailable' if ng is None else 'multiple' if pure and mixed else 'pure' if pure else 'mixed' if mixed else 'miss')
    r.update(pure_mask=int(th['pure_mask']),pure=pure,mixed=mixed,reference=ng is not None,dist=ng,match=None if ng is None else bool(pure or mixed),label=label,matched_pure=branch if pure else None)
    assert abs(r['one']+r['both']+r['neither']-1)<1e-9 and 0<r['cash_access']<1 and 0<=r['credit_access']<=1+1e-9
    return r
def repeat(j,z):
    from credit_phase2.replay import starts,innovations,roll,summarize,shock_summary
    pol=Frozen(z);a,f=j[6:8];v=np.array(j[8:10])
    s=starts();s[:,:2]=1.4+.7*s[:,:2];s[:,2:]=s[:,2:]<.5
    eps=innovations()
    hist=roll(pol,s,eps[:768])[256:]
    p=hist[:,:,:2];d=hist[:,:,2:];g,c,k=revenue(p,d,a,f,v)
    r=summarize(p,d,g,c+k,k,{})
    r.update(cash=c.sum(2).mean(),credit=k.sum(2).mean(),cash_amount=(c*p).sum(2).mean(),cash_paid=(c*p).sum()/c.sum(),cash_access=c.sum(2).mean()/(1-a),credit_access=k.sum(2).mean()/a)
    for i,name in enumerate('AB'):
        r['p'+name]=d[:,:,i].mean()
        for key,val in r['firms'][i].items():
            if key!='credit':r[key+name]=val
    s=hist[-1];eps=eps[768:]
    base=roll(pol,s,eps)
    g0=revenue(base[:,:,:2],base[:,:,2:],a,f,v)[0]
    results=[]
    for i in (0,1):
        first=base[0].copy()
        y=s[:,1-i];e=s[:,3-i];h=first[:,2+i]
        lo=np.full(len(y),1.4);hi=np.full(len(y),2.1)
        for _ in range(42):
            x=(lo+hi)*.5
            u=np.exp((2.1-x)/.26);w=np.exp((2.1-y)/.26)
            ca=u/(1+u+w);cr=h*u/(1+h*u+e*w)
            slope=(1-a)*ca*(1-(x-1)*(1-ca)/.26)+a*cr*(v[i]-(v[i]*x-1)*(1-cr)/.26)
            lo=np.where(slope>0,x,lo);hi=np.where(slope>0,hi,x)
        first[:,i]=np.minimum(first[:,i],.5*(lo+hi))
        active=first[:,i]<base[0,:,i]-1.e-10
        alt=roll(pol,s,eps,first=first)
        gi=revenue(alt[:,:,:2],alt[:,:,2:],a,f,v)[0][:,:,i]-g0[:,:,i]
        results.append(shock_summary(i,'cut',active,base,alt,gi,{}))
    n=sum(x['n'] for x in results)
    r.update(attempts=1024,n=n,cut_rate=n/1024,cut_sides=results)
    for key in ('spot','pv','loss','rival_p'):
        v0=sum(x['n']*x.get(key,0.) for x in results)
        r['cut_'+key]=v0/n if n else None;r['all_'+key]=v0/1024
    r['cut_equiv']=r['cut_pv']*.05 if n else None;r['all_equiv']=r['all_pv']*.05
    return r
def metric(j,z):
    return static(j,z) if j[2]=='static' else repeat(j,z)
VER=code()
EV=hash_files(['econ_eval.py','credit_phase2/policy.py','credit_phase2/replay.py','inputs/profile_checks.csv','inputs/theory_by_market.csv'])
def worker(j):return evaltask(j,VER,EV,metric)
def verify(j):return evaltask(j,VER,EV,metric,True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('phase');ap.add_argument('--watch',action='store_true');ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args()
    if args.phase=='verify':
        from concurrent.futures import ProcessPoolExecutor
        subset=[j for j in jobs('all') if j[5] in ('T01_S200','T01_S220','A090_B098','A098_B090','F0400','A100_B100','T06_S600') and j[-1]%100==1]
        with ProcessPoolExecutor(args.workers) as pool:print(list(pool.map(verify,subset)))
    else:
        evaluation('eval_'+args.phase,sorted(jobs(args.phase),key=group),args.workers,VER,EV,worker,args.watch)
