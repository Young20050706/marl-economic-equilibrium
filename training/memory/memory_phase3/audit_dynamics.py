"""Independent checks of recurrence, counterfactual suffixes and no-change playback."""
from .deviate import *
from .memory import history_experiment
def check(root_model):
    z=read_model(root_model);k=int(z['job'][3]);m=z['job'][1]
    pol=Policy(z,k)
    h=realization(pol);mem=pol.mem
    eps=shocks()[T:];native=future(pol,h,mem,eps)
    pol.mem=None;pol.feed(h[:,:-1])
    for i in (0,1):
        own=Policy(z,k,i);opp=Policy(z,k,1-i)
        prior=None if not mem else tuple(q[1-i:2-i] for q in mem)
        dif=challenge(payoff(native)[0],None,prior,h,eps,opp,own,i)
        assert max(abs(dif))<5.e-9
    results=history_experiment(pol,h,mem)
    if not k:
        for which in ['credit','price'] if pol.cr else ['price']:
            for lag in [1,8,16,128]:
                val=[]
                for j in [0,1]:
                    b=h.copy()
                    good=b[:,-lag,j]>=.1/.7 if which=='price' else np.ones(N,bool)
                    if which=='price':b[good,-lag,j]-=.1/.7
                    else:b[:,-lag,2+j]=1-b[:,-lag,2+j]
                    pol.mem=None;pol.feed(b)
                    new=expectations(pol.output(pol.mem[0]))
                    pol.mem=mem;old=expectations(pol.step(h[:,-1:]))
                    val.extend(abs(new[1-j,good,0]-old[1-j,good,0]))
                if val:
                    hit=next(q for q in results if q['lag']==lag and q['source']=='rival' and q['shock']==which)
                    assert abs(hit['price']-np.mean(val))<1.e-10
    if k==1:
        out=numeric(z,m,(h,mem,eps,payoff(native)[0]),0)
        print(m,k,'numerical calibration',out)
        assert abs(out[1]['predicted']-out[1]['gain'])<max(.004,6*out[1]['se'])
    print('verified',m,k,flush=True)
if __name__=='__main__':
    import sys
    m=sys.argv[1] if len(sys.argv)>1 else 'price'
    for k in [1,0]:
        file=folder(('dev',m,'reinforce',k,0,13101))/'model.npz'
        check(file)
    dump(ROOT/('checks_'+m+'.json'),dict(replay='passed',forced_lags=[1,8,16,128],k1='checked'))
