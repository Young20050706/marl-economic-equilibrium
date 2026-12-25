from econ_plan import *
from credit_phase2.econ_net import Batch,payoffs,runbatch,torch,configs
def train(jj,n,report=None):
    return runbatch(jj,updates=n,graph=True,progress=report)
def preflight():
    import gc
    from credit_phase2.neural import runbatch as old
    assert [configs(a,v)[c] for a,v,c in [('reinforce','static',20),('mappo','static',30),('mappo','repeated',28)]]==[(.00015,.01,.5),(.0003,.06,2.),(.00015,.12,2.)]
    ms=list(markets().values());X=np.array([[float(m[q]) for q in ['share','fee_yuan','pv_A','pv_B']] for m in ms])
    a=X[:,0,None,None];fee=X[:,1,None,None];pv=X[:,None,2:]
    rng=np.random.default_rng(333)
    p=rng.uniform(1.4,2.1,(len(ms),4,2));d=np.tile([[0.,0.],[1.,0.],[0.,1.],[1.,1.]],(len(ms),1,1))
    def reward(p,d,pv):
        return payoffs(*(torch.tensor(x,dtype=torch.float,device='cuda') for x in (p,d,a,fee,pv))).cpu().numpy()
    rr=reward(p,d,pv)
    assert rr.shape==p.shape
    x,y=np.exp((2.1-p)/.26).transpose(2,0,1);u=x*d[:,:,0];v=y*d[:,:,1]
    manual=np.stack([(1-a[:,:,0])*(p[:,:,i]-1)*cash/(1+x+y)+a[:,:,0]*(pv[:,:,i]*p[:,:,i]-1)*later/(1+u+v)-fee[:,:,0]*d[:,:,i] for i,(cash,later) in enumerate([(x,u),(y,v)])],-1)
    merr=float(abs(manual-rr).max())
    assert merr<5e-7 and np.max(abs(reward(p[:,:,::-1].copy(),d[:,:,::-1].copy(),pv[:,:,::-1].copy())[:,:,::-1]-rr))<2e-7
    assert [(x[6],x[7],x[8],x[9]) for x in jobs('first')[:1]]==[(.2,.05,.95,.95)]
    logs=[]
    for a,mode in [('reinforce','static'),('mappo','static'),('mappo','repeated')]:
        src=[j for j in jobs('first' if mode=='static' else 'repeat') if j[1]==a]
        js0=src[:4]
        z=train(js0,6)
        zo=old([(*j[:4],j[-1]) for j in js0],6,True)
        def dif(x,y):return max(float(abs(x[k]-y[k]).max()) for k in x if k.startswith('w') or k=='curve')
        err=max(dif(zi,zoi) for zi,zoi in zip(z,zo))
        assert err<1e-4,err
        j0=src[0];rev=[src[-1],src[4],src[-5],j0]
        v=train(rev,6)
        e=dif(z[0],v[-1]);assert e<1e-5,e
        single=train([j0],6)[0]
        assert dif(z[0],single)<2e-4
        assert str(z[0]['job'][4])==j0[4] and all(np.isfinite(k['curve']).all() for k in v)
        logs.append(dict(alg=a,mode=mode,baseline=err,order=e,single=dif(z[0],single)))
        note('econ_preflight',phase='test',**logs[-1])
    benches=[]
    for alg in ('reinforce','mappo'):
        jj=[j for j in jobs('first')+jobs('rest')[:7000] if j[1]==alg]
        if len(jj)<512:jj.extend(j for j in jobs('rest') if j[1]==alg)
        for n in (64,256,512):
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            t=time.monotonic();rec=[]
            try:
                def cb(i):rec.append(time.monotonic())
                vals=train(jj[:n],100,cb)
                dt=rec[-1]-rec[0] if len(rec)>1 else time.monotonic()-t
                assert len(vals)==n
                benches.append(dict(alg=alg,n=n,updates=100,wall=time.monotonic()-t,peak_GiB=torch.cuda.max_memory_allocated()/2**30,last80=dt))
                note('econ_preflight',phase='speed',**benches[-1])
                del vals
            except torch.cuda.OutOfMemoryError:break
    dump(ROOT/'preflight.json',dict(version=code(),max_reward_err=merr,tests=logs,bench=benches))
    note('econ_preflight',phase='ok',max_err=merr)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['first','rest','holdout','repeat','more','all'])
    ap.add_argument('--test',action='store_true')
    ap.add_argument('--width',type=int,default=256)
    ap.add_argument('--reinforce',type=int,default=0)
    args=ap.parse_args()
    if args.test:preflight()
    assert load(ROOT/'preflight.json')['version']==code()
    def width(k):
        if args.phase=='first':return 64
        if k[0]==2:return min(96,args.width)
        return args.reinforce if k[2]=='reinforce' and args.reinforce else args.width
    training('econ_'+args.phase,jobs(args.phase),code(),train,group,width)
