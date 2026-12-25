"""Unilateral response validation, fresh test and K=1 grid benchmark."""
from .assess import drive
from .paths import *
from credit_phase2.train import lock
from credit_phase2 import response as dp_grid
from credit_phase2.policy import Frozen
def context(z,k,n,stream):
    orig=Policy(z,k);history=realization(orig,n,stream);mem=orig.mem
    noise=shocks(n,stream)[T:]
    baseline=payoff(future(orig,history,mem,noise))[0]
    return history,mem,noise,baseline
def numeric(z,m,ctx,i):
    policy=Frozen(z)
    hist,_,eps,base=ctx
    res=[]
    def state(x):
        p=np.zeros((len(x),4));p[:,:2]=1.4+.7*x[:,:2]
        if m=='credit':p[:,2:]=x[:,2:]
        return p
    for n in [33,65]:
        dev,gaps,it,residual=dp_grid.solve(policy,i,n)[2]
        # The no-credit utility in the second-stage reference scales cash by 0.8.
        # Scaling the entire objective leaves the optimizers unchanged.
        if m=='price':gaps=gaps/.8
        u=hist[:,-1].copy()
        pred=dp_grid.lookup(gaps[:,None],dp_grid.index(state(u),n,policy.k)).ravel()
        total=np.zeros(len(u))
        pol=Policy(z,1)
        for t,e in enumerate(eps):
            a=pol.act(u[:,None,:],e);v=state(a)
            dp_grid.act(dev,state(u),v,i)
            a[:,i]=(v[:,i]-1.4)/.7
            if pol.cr:a[:,2+i]=v[:,2+i]
            total+=(1-G)*G**t*(payoff(a)[0][:,i]-base[:,t,i]);u=a
        res.append(dict(n=n,predicted=pred.mean(),gain=total.mean(),se=total.std(ddof=1)/np.sqrt(len(u)),residual=residual,it=it))
    return res

def test_one(j,ctx,i,model,r):
    hist,mem,noise,baseline=ctx
    side=1-i
    opp=Policy(model,j[3],side)
    pro=Policy(r,0)
    start=None if mem is None else tuple(q[side:side+1] for q in mem)
    return challenge(baseline,j,start,hist,noise,opp,pro,i)

def task(j):
    now=time.monotonic()
    stage,m,a,k,c,s=j;path=folder(j)
    trial=stage=='test'
    base=read_model(path/'model.npz')
    assert read(path/'market.json')['model_sha']==sha(path/'model.npz')
    test=context(base,k,N,0)
    valid=context(base,k,256,1) if trial else None
    rows=[];arr={}
    for i in (0,1):
        models=[];scores=[];hashes=[]
        for seed in range(3 if trial else 1):
            file=path/f'br_{i}_{seed}.npz'
            z=read_model(file);hashes.append(sha(file))
            assert list(z['job'])==list(map(str,(*j,i,seed)))
            assert int(z['periods'])==(2500 if trial else 500)*3072
            models.append(z)
            if trial:scores.append(float(test_one(j,valid,i,base,z).mean()))
        chosen=int(np.argmax(scores)) if trial else 0
        diff=test_one(j,test,i,base,models[chosen])
        arr[f'gain{i}']=diff
        row=dict(side=i,raw=diff.mean(),se=diff.std(ddof=1)/np.sqrt(N),selection=scores,best=chosen,hashes=hashes)
        if k==1:
            grid=numeric(base,m,test,i)
            row.update(dp=grid[-1]['gain'],predicted=grid[-1]['predicted'],mesh=grid[1]['gain']-grid[0]['gain'],solve=grid)
        rows.append(row)
    if not np.isfinite(np.stack(list(arr.values()))).all():raise ValueError('non-finite replay gain')
    rec=dict(job=j,seconds=time.monotonic()-now,responses=rows,gain=max(0.,max(x['raw'] for x in rows)))
    if k==1:rec.update(dp=max(0.,max(q['dp'] for q in rows)),mesh=max(abs(q['mesh']) for q in rows))
    save(path/'gains.npz',**arr)
    rec['gains_sha']=sha(path/'gains.npz')
    dump(path/'deviation.json',rec)
    return rec['seconds']
if __name__=='__main__':
    with lock('deviation'):
        freeze_sources('deviation',['paths.py','deviate.py','assess.py'])
        drive(sys.argv[1],'deviation',int(sys.argv[2]),task)
