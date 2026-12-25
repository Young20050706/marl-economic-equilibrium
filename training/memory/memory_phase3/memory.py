"""Paired forced histories. Memory effects do not propagate through later public observations."""
from .paths import *

def stability(z,k,hist):
    # 64 reached prefixes and paired off-path versions with predetermined perturbation lags.
    public=hist[:64,:264].copy()
    off=public.copy()
    for i,row in enumerate(off):
        lag=1+i%8
        m=i//8%2;pos=-lag
        row[pos,m]=row[pos,m]*.3+.7*((i//16)%2)
        if row.shape[1]==4 and i%3!=0:row[pos,2+m]=1-row[pos,2+m]
    x=np.concatenate([public,off])
    w=[z[f'w{i}'].astype(np.float64) for i in range(9 if 'w7' in z else 7)]
    assert len(w[0])==34
    if k:
        t=x[:,-k:].reshape(len(x),-1)*2-1
        hx=np.tanh(t@w[0]+w[1]);hx=np.tanh(hx@w[2]+w[3])
    else:
        h=c=np.zeros((34,2,len(x),32))
        for t in x.transpose(1,0,2):
            g=(2*t-1)@w[0]+w[1]+w[3]+h@w[2]
            c=expit(g[:,:,:,32:64])*c+expit(g[:,:,:,:32])*np.tanh(g[:,:,:,64:96])
            h=expit(g[:,:,:,96:])*np.tanh(c)
        hx=h
    mu=expit(hx@w[4]+w[5])
    sd=np.exp(np.clip(w[6],-5.8,-.15))
    q=1.4+.7*np.clip(mu[...,None]+sd[...,None]*np.array([-1.2815515655446004,0,1.2815515655446004]),0,1)
    price=np.ptp(q,axis=0).max((0,2,3))
    prob=np.ptp(expit(hx@w[7]+w[8]),axis=0).max((0,2)) if len(w)==9 else np.zeros(len(x))
    r={}
    for sl,label in [(slice(0,64),'reached'),(slice(64,128),'shocked'),(slice(None),'all')]:
        r[label+'_price']=float(price[sl].max());r[label+'_credit']=float(prob[sl].max())
        r[label+'_pass']=bool(max(price[sl].max(),prob[sl].max())<=.01)
    return dict(stable=r['all_pass'],**r)
def history_experiment(policy,hist,mem):
    # history includes the action at t-1, mem contains inputs only through t-2.
    pol=policy;pol.mem=mem
    base=expectations(pol.step(hist[:,-8:]))
    tests=[]
    checkpoints={}
    if not pol.k:
        pol.mem=None
        last=0
        for lag in LAGS[::-1]:
            pol.feed(hist[:,last:hist.shape[1]-lag]);last=hist.shape[1]-lag
            checkpoints[lag]=pol.mem
        for a,b in zip(mem,checkpoints[1]):assert np.max(abs(a-b))<1e-8
    for lag in LAGS:
        for kind in (['price','credit'] if pol.cr else ['price']):
            outcomes={q:[] for q in ('own','rival')}
            for j in (0,1):
                active=(hist[:,-lag,j]>=.1/.7) if kind=='price' else np.ones(len(hist),bool)
                alt=base
                if not pol.k or lag<=pol.k:
                    suffix=hist[:,(-lag if not pol.k else -pol.k):].copy()
                    if kind=='price':suffix[active,-lag,j]-=.1/.7
                    else:suffix[:,-lag,j+2]=1-suffix[:,-lag,j+2]
                    if not pol.k:
                        pol.mem=checkpoints[lag];pol.feed(suffix[:,:-1])
                        alt=expectations(pol.step(suffix[:,-1:]))
                    else:alt=expectations(pol.step(suffix))
                for which,who in [('own',j),('rival',1-j)]:
                    outcomes[which].append((alt[who]-base[who])[active])
            for which,v in outcomes.items():
                a=np.concatenate(v)
                r=dict(lag=lag,shock=kind,source=which,n=len(a))
                if len(a):
                    r.update(price=abs(a[:,0]).mean(),credit=abs(a[:,1]).mean(),signed_p=a[:,0].mean(),signed_d=a[:,1].mean())
                tests.append(r)
    return tests
def truncation(pol,hist,mem,noise,original):
    assert pol.k==0
    pol.mem=mem;full=expectations(pol.step(hist[:,-1:]))
    results=[]
    for lag in TRUNC:
        pol.mem=None
        pol.feed(hist[:,-lag:-1])
        keep=pol.mem
        dec=expectations(pol.step(hist[:,-1:]))
        alt=future(pol,hist,keep,noise)
        diff=payoff(alt)[0]-original
        results.append(dict(lag=lag,price=np.mean(abs(dec[:,:,0]-full[:,:,0])),credit=np.mean(abs(dec[:,:,1]-full[:,:,1])),
            signed_p=np.mean(dec[:,:,0]-full[:,:,0]),spot=diff[:,0].mean(),pv=diff.mean((0,2))@((1-G)*G**np.arange(D))))
    return results
def main_eval(j,model,with_shocks=True):
    stage,m,a,k,c,s=j
    pol=Policy(model,k)
    h=realization(pol);mem=pol.mem
    r=path_stats(h,m);r.update(stability(model,k,h))
    if stage=='test' or with_shocks:
        eps=shocks()[T:]
        baseline=future(pol,h,mem,eps)
        orig=payoff(baseline)[0]
        r['impulses']=impulse_stats(pol,h,mem,eps,baseline,orig)
        r['history']=history_experiment(pol,h,mem)
        if k==0:r['truncation']=truncation(pol,h,mem,eps,orig)
    return r,h
def test():
    from .design import groups
    import psutil
    def fake(m,k):
        from .engine import init_net,torch
        actor=init_net(m=='credit',k,torch.Generator().manual_seed(51),2,.12)
        return {f'w{i}':np.repeat(y.numpy()[None],34,0) for i,y in enumerate(actor)}
    for m in MKT:
        for k in (1,2,4,8,0):
            j=('dev',m,'reinforce',k,0,13101)
            f=folder(j)/'model.npz'
            if f.is_file():z=read_model(f)
            else:z=fake(m,k)
            t=time.perf_counter()
            r,h=main_eval(j,z)
            if k:
                for q in r['history']:
                    if q['lag']>k and q['n']:assert q['price']==q['credit']==0
            print(m,k,'active price lag1',r['history'][0].get('price'), 'sec',round(time.perf_counter()-t,3),'RSS MB',psutil.Process().memory_info().rss/1e6,flush=True)
    artificial=np.array([[int(c) for c in (word*512)[:512]] for word in ('1','12','1122','11112222','1112','3','0')],np.int8)
    r=roles(artificial)
    for i,j in enumerate([2,3,7,8,9,5,4]):assert r[i,j]==1
    print('artificial roles checked')
if __name__=='__main__':test()
