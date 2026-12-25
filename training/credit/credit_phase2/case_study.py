"""Descriptive diagnostic only: post-selection drift at reached states for MAPPO."""
from .summarize import *
from .policy import Frozen
from .replay import innovations
def describe_roles():
    c=read(ROOT/'selection.json')['mappo-repeated']['roles']['expanded']
    shock=innovations()[768]
    rows=[]
    for s in seeds('mappo','repeated',True):
        f=folder(('open','mappo','repeated',c,s))
        r=read(f/'result.json')
        with np.load(f/'paths.npz') as z:
            start=z['start'];code=z['codes'];firm_price=z['price_path']
        pol=Frozen(dict(np.load(f/'model.npz')))
        # End of the measurement window and first next draw, same innovations as the BR replay.
        reached=np.concatenate((start,pol.act(start,shock)))
        probs=[];prices=[]
        for j in range(34):
            m,sd,b=pol.params(reached,j)
            probs.append(b)
            prices.append(np.clip(m[:,:,:,None]+sd[:,:,:,None]*np.array([-1.2815515655446,0.,1.2815515655446]),1.4,2.1))
        b_drift=np.ptp(probs,axis=0);p_drift=np.ptp(prices,axis=0)
        kind='fixed' if r['fixed']==1 else ('rotate' if r['rotate']==1 else 'other')
        rows.append(dict(seed=s,kind=kind,full_stable=int(r['stable']),
                         initial8=''.join(['0','B','A','X'][q] for q in code[:8,0]),
                         opening1=r['firms'][0]['credit'],opening2=r['firms'][1]['credit'],
                         price1=r['firms'][0]['price'],price2=r['firms'][1]['price'],
                         profit1=r['firms'][0]['profit'],profit2=r['firms'][1]['profit'],
                         gain=r['gain'],d_full=max(r['prob_drift']),p_full=max(r['price_drift']),
                         d_reached=b_drift.max(),p_reached=p_drift.max(),sample_stable=int(max(b_drift.max(),p_drift.max())<=.01)))
    save_csv('mappo_diagnostic',rows)
    print('all-state, reached-state passes',sum(r['full_stable'] for r in rows),sum(r['sample_stable'] for r in rows))
    for r in rows:print(r['seed'],r['initial8'],round(r['d_full'],5),round(r['d_reached'],7),round(r['p_reached'],5),round(r['gain'],6))
if __name__=='__main__':describe_roles()
