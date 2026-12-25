"""Diagnostic for opening-history dependence at K8 in the price-only holdout.
The split is descriptive. Its 1.75 cutoff lies between separated empirical clusters.
"""
from .paths import *
from .results import PUB,mean_ci,csv_out
from concurrent.futures import ProcessPoolExecutor
from credit_phase2.train import low
CUT=1.75
def player(j):
    folder0=folder(j);p=Policy(read_model(folder0/'model.npz'),j[3])
    x=public_starts(False);e=shocks()[:T]
    def run(h,eps):
        y=future(p,h,None,eps)
        return 1.4+.7*y[:,-512:,:2].mean((1,2))
    with np.load(folder0/'sample.npz') as z:base=z['path_price'].mean(1)
    pred=run(x,e);np.testing.assert_allclose(base,pred,atol=1e-10,rtol=0)
    alt=x.copy();alt[:,:-1]=np.roll(x[:,:-1],1,axis=0)
    swapped=run(alt,e);noise=run(x,np.roll(e,1,axis=1))
    lower=np.full_like(x,(1.5-1.4)/.7);higher=np.full_like(x,(2.-1.4)/.7)
    lower[:,-1,:]=higher[:,-1,:]=.5
    low=run(lower,e);high=run(higher,e)
    if j[3]==1:
        np.testing.assert_array_equal(low,high)
        np.testing.assert_array_equal(pred,swapped)
    b=base>CUT
    row=dict(memory=NAMES[j[3]],seed=j[5],overall=base.mean(),high=b.mean(),n_high=int(b.sum()),
             lower_max=base[~b].max(),upper_min=base[b].min() if b.any() else None,
             price_lo=base[~b].mean(),price_hi=base[b].mean() if b.any() else None,
             init1=low.mean(),init2=high.mean(),initdiff=high.mean()-low.mean(),
             p1=(low>CUT).mean(),p2=(high>CUT).mean(),
             early_switch=np.mean((swapped>CUT)!=b),noise_switch=np.mean((noise>CUT)!=b))
    return row,[dict(memory=NAMES[j[3]],seed=j[5],path=i,base=base[i],earlier_swap=swapped[i],noise_swap=noise[i],cold_low=low[i],cold_high=high[i]) for i in range(N)]
def report():
    models=[('test','price','mappo',k,3,s) for k in [1,8] for s in seeds('test')]
    with ProcessPoolExecutor(4,initializer=low) as pool:r=list(pool.map(player,models))
    means=[a for a,b in r]
    csv_out('opening_seeds',means);csv_out('opening_paths',[t for a,b in r for t in b])
    for k in ['K1','K8']:
        sub=[a for a in means if a['memory']==k]
        print(k,[(x,round(float(np.mean([a[x] for a in sub])),6)) for x in ['overall','high','init1','init2','early_switch','noise_switch','p1','p2']])
        print('diff',mean_ci([x['initdiff'] for x in sub]))
        print('split',mean_ci([x['high'] for x in sub]))
        print([a['n_high'] for a in sub])
if __name__=='__main__':report()
