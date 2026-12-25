"""Fixed-seed public starts, common random numbers, market paths and shocks."""
from .policy import *
from . import table,response
from numba import njit
PATHS=512
PROBE=256
NAMES=['price','credit','joint']
SHOCK=['cut','open','close','joint']
def starts():
    rng=np.random.default_rng(762301)
    u=rng.random((PATHS,4))
    return u
def innovations():
    rng=np.random.default_rng(762302)
    return np.stack([rng.standard_normal((1024,PATHS,2)),rng.random((1024,PATHS,2))],axis=-1)

@njit(cache=True)
def history(policy,s,n,periods):
    hist=np.empty((periods,len(s)),np.int32)
    for j in range(len(s)):
        z=s[j]
        for t in range(periods):
            z=policy[0,z]*n+policy[1,z]
            hist[t,j]=z
    return hist
@njit(cache=True)
def table_returns(policy,s,pay,i,dev):
    values=np.zeros(len(s))
    n=len(pay)
    for j in range(len(s)):
        z=s[j];w=1.
        for _ in range(256):
            x,y=dev[z],policy[1-i,z]
            values[j]+=w*pay[x,y]
            z=x*n+y if i==0 else y*n+x
            w*=G
    return values*(1-G)

@njit(cache=True)
def classify(code):
    # 0 neither, 1 firm 2 only, 2 firm 1 only, 3 both
    m,n=code.shape;out=np.zeros((n,10))
    for j in range(n):
        freq=np.zeros(4);changes=0;opp=0
        runs=np.zeros(2);counts=np.zeros(2);on=np.zeros(2)
        for t in range(m):
            d=code[t,j];freq[d]+=1.
            for i in range(2):
                h=(d//2 if i==0 else d%2)
                if h:
                    counts[i]+=1.
                    if not on[i]:runs[i]+=1
                on[i]=h
            if t:
                last=code[t-1,j]
                if (last==1 or last==2) and (d==1 or d==2):
                    opp+=1
                    if last!=d:changes+=1
        out[j,0]=changes/(m-1);out[j,1]=opp/(m-1)
        out[j,2:4]=runs;out[j,4:6]=counts
        if max(freq[1],freq[2])>=.95*m:out[j,6]=1
        elif changes>=.95*(m-1):out[j,7]=1
        elif freq.max()<.95*m:
            for step in range(3,17):
                hit=0
                for t in range(step,m):
                    if code[t,j]==code[t-step,j]:hit+=1
                if hit>=.99*(m-step):
                    out[j,8]=1;out[j,9]=step;break
    return out

def summarize(prices,ds,profits,volumes,late,arrays):
    code=2*ds[:,:,0].astype(np.int8)+ds[:,:,1].astype(np.int8)
    c=classify(code)
    arrays.update(price_path=prices.mean(0),profit_path=profits.mean(0),credit_path=ds.mean(0),roles=c,codes=code)
    rates=np.bincount(code.ravel(),minlength=4)/code.size
    firms=[]
    for i in (0,1):
        run=c[:,2+i].sum()
        firms.append(dict(price=float(prices[:,:,i].mean()),credit=float(ds[:,:,i].mean()),profit=float(profits[:,:,i].mean()),
                          sales=float(volumes[:,:,i].mean()),duration=float(c[:,4+i].sum()/run) if run else None))
    active=c[:,1].sum()
    return dict(price=float(prices.mean()),profit=float(profits.mean()),sales=float(volumes.sum(2).mean()),delayed=float(late.sum(2).mean()),
                neither=rates[0],one=rates[1]+rates[2],both=rates[3],a_only=rates[2],b_only=rates[1],
                fixed=c[:,6].mean(),rotate=c[:,7].mean(),othercycle=c[:,8].mean(),switch=c[:,0].mean(),
                conditional_switch=float(c[:,0].sum()/active) if active else None,firms=firms)
def shock_summary(i,kind,active,base,treated,gains,arrays):
    active=active.astype(bool);n=int(active.sum())
    result=dict(i=i,kind=kind,n=n,attempts=len(active))
    if not n:return result
    diff=treated[:,active]-base[:,active]
    gain=gains[:,active]
    same=(abs(diff[:,:,:2]).max(2)<=.01+1e-12)&(abs(diff[:,:,2:]).max(2)==0.)
    streak=same[1:-2]&same[2:-1]&same[3:]
    recovery=np.where(streak.any(0),streak.argmax(0)+2,0)
    pv=(G**np.arange(PROBE))@gain
    arrays[kind+str(i)]=np.column_stack([np.flatnonzero(active),gain[0],pv,recovery])
    result.update(spot=gain[0].mean(),pv=pv.mean(),loss=(pv<-1e-10).mean(),back=(recovery>0).mean(),
         rival_p=diff[1,:,1-i].mean(),rival_d=diff[1,:,3-i].mean(),path=diff[:21].mean(1),gain_path=gain[:21].mean(1))
    return result
def tabular(z,credit):
    p,d,pay=matrix(credit);n=len(p);k=1+int(credit);q=z['policy'];u=starts()
    a=(u[:,:2]*15).astype(int)*k+(u[:,2:]<.5)*int(credit)
    initial=n*a[:,0]+a[:,1]
    idx=history(q,initial,n,768)
    start=idx[-1];arr=dict(start=start)
    groups=np.arange(n*n);ab=np.column_stack((groups//n,groups%n))
    choices=np.column_stack((p[ab],d[ab]))
    reward=np.column_stack((pay.ravel(),pay.T.ravel()))
    x,y=ab.T;cash,late=sales(p[x],d[x],p[y],d[y])
    vol=cash+late
    rev=y*n+x
    hist=idx[256:]
    rows=choices[hist]
    out=summarize(rows[:,:,:2],rows[:,:,2:],reward[hist],np.column_stack((vol,vol[rev]))[hist],np.column_stack((late,late[rev]))[hist],arr)
    baseline=history(q,start,n,PROBE)
    base=choices[baseline]
    resp=[];shocks=[]
    trace={};s=int(z['last'])
    while s not in trace:
        trace[s]=len(trace);s=int(n*q[0,s]+q[1,s])
    cycle=list(trace)[trace[s]:];out['cycle']=cycle
    for i in (0,1):
        pv0=table_returns(q,start,pay,i,q[i])
        for m in ([0,1,2] if credit else [0,2]):
            native,opt,action=table.dynamic(q,pay,i,m)
            gap=(opt-native)*(1-G)
            measured=table_returns(q,start,pay,i,action)-pv0
            residual=abs(measured-gap[start]).max()
            assert residual<2.e-6 and gap.min()>=-1e-8
            resp.append(dict(i=i,mode=NAMES[m],gain=gap[start].mean(),avg=gap.mean(),worst=gap.max(),cycle=gap[cycle].max(),replay=measured.mean(),mesh=0.,residual=residual))
            arr[f'br_{m}_{i}']=gap;arr[f'action_{m}_{i}']=action;arr[f'sim_{m}_{i}']=measured
        old=q[i,start];rival=q[1-i,start];prev=ab[start,1-i]
        for kind in (SHOCK if credit else ['cut','joint']):
            if kind=='cut':
                cut=(pay[::k,prev].argmax(0)*k)
                if credit:cut=np.where(old%2==1,pay[1::2,prev].argmax(0)*2+1,cut)
                alt=np.where(p[cut]<p[old],cut,old)
            elif kind=='joint':alt=pay[:,rival].argmax(0)
            elif kind=='open':alt=old//2*2+1
            else:alt=old//2*2
            s1=n*alt+rival if i==0 else n*rival+alt
            changed=np.vstack((s1,history(q,s1,n,PROBE-1)))
            delta=reward[changed,i]-reward[baseline,i]
            shocks.append(shock_summary(i,kind,old!=alt,base,choices[changed],delta,arr))
    out.update(responses=resp,shocks=shocks,ages=z['ages'],coverage=z['seen']/(n**3),
               gain=max(0.,max(r['gain'] for r in resp if r['mode']=='joint')),stable=bool(min(z['ages'])>=100000))
    return out,arr

def market(a):
    p=a[...,:2];d=a[...,2:]
    u=np.exp((2.1-p)/MU);v=d*u
    c=.8*u/(1+u.sum(-1,keepdims=True));k=.2*v/(1+v.sum(-1,keepdims=True))
    return (p-1)*c+(G*p-1)*k-F*d,c+k,k
def roll(policy,s,noise,firm=None,br=None,first=None):
    data=np.empty((len(noise),len(s),4))
    for t,e in enumerate(noise):
        a=first.copy() if t==0 and first is not None else policy.act(s,e)
        if br is not None:response.act(br,s,a,firm)
        data[t]=a;s=a
    return data
def continuous(z,credit):
    obj=Frozen(z);s=starts()
    s[:,:2]=1.4+.7*s[:,:2];s[:,2:]=(s[:,2:]<.5)*int(credit)
    noise=innovations()
    hist=roll(obj,s,noise[:768])[256:]
    start=hist[-1];arr=dict(start=start)
    out=summarize(hist[:,:,:2],hist[:,:,2:],*market(hist),arr)
    noise=noise[768:]
    base=roll(obj,start,noise);pay=market(base)[0]
    w=G**np.arange(PROBE)*(1-G)
    bd,pd=obj.stability()
    out.update(prob_drift=bd,price_drift=pd,stable=bool(max(bd.max(),pd.max())<=.01))
    resp=[];shocks=[]
    for i in (0,1):
        saved={}
        for n in [33,65]:
            sol=response.solve(obj,i,n)
            idx=response.index(start,n,obj.k)
            for mode,(dev,gaps,it,resid) in sol.items():
                if not credit and mode==0:continue
                alt=roll(obj,start,noise,i,dev)
                diff=w@(market(alt)[0][:,:,i]-pay[:,:,i])
                expected=response.lookup(gaps[:,None],idx).mean()
                arr[f'sim_{mode}_{i}_{n}']=diff
                arr[f'gap_{mode}_{i}_{n}']=gaps
                if n==33:saved[mode]=(diff.mean(),expected)
                else:
                    item=dict(i=i,mode=NAMES[mode],gain=diff.mean(),avg=gaps.mean(),worst=gaps.max(),predicted=expected,
                        se=diff.std(ddof=1)/np.sqrt(len(diff)),coarse=saved[mode][0],mesh=diff.mean()-saved[mode][0],
                        mesh_model=expected-saved[mode][1],iterations=it,residual=resid)
                    resp.append(item)
                    if not credit:resp.append(dict(item,mode='price'))
        for kind in (SHOCK if credit else ['cut','joint']):
            first=base[0].copy()
            if kind=='cut':
                y=start[:,1-i];e=start[:,3-i];d=first[:,2+i]
                lo=np.full(len(y),1.4);hi=np.full(len(y),2.1)
                for _ in range(42):
                    m=.5*(hi+lo);r=dp(m,d,y,e)>0
                    lo=np.where(r,m,lo);hi=np.where(r,hi,m)
                first[:,i]=np.minimum(first[:,i],.5*(lo+hi))
            elif kind=='joint':first[:,i],first[:,2+i]=response.immediate_br(obj,start,i)
            else:first[:,2+i]=float(kind=='open')
            active=(abs(first-base[0]).max(1)>1e-10)
            if active.any():
                altered=roll(obj,start,noise,first=first)
                shocks.append(shock_summary(i,kind,active,base,altered,market(altered)[0][:,:,i]-pay[:,:,i],arr))
            else:shocks.append(dict(i=i,kind=kind,n=0,attempts=len(first)))
    out.update(responses=resp,shocks=shocks,gain=max(0.,max(r['gain'] for r in resp if r['mode']=='joint')))
    return out,arr
if __name__=='__main__':
    import psutil
    for a in ALG:
        for cr in (True,False) if a in ALG[:2] else (True,):
            start=time.monotonic()
            if a in ALG[:2]:
                job=('dev' if cr else 'closed',a,'repeated',0,3101)
                data=table.train(job,20000)
                out,_=tabular(data,cr)
            else:
                src=folder(('dev',a,'repeated',0,3101))/'model.npz'
                if not src.exists():src=ROOT/'smoke'/f'{a}-repeated-3101.npz'
                out,_=continuous(dict(np.load(src)),True)
            print(a,cr,out['stable'],out['one'],out['profit'],out['gain'],time.monotonic()-start,'seconds',psutil.virtual_memory().available/2**30,flush=True)
