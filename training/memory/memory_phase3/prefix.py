"""Post-hoc LSTM diagnostic: exchange warmed prefixes between market paths."""
from .paths import *
from .results import PUB,csv_out,mean_ci
from concurrent.futures import ProcessPoolExecutor
from credit_phase2.train import low
def swap_prefix(j):
    step=props_local=dict(market=j[1],algorithm=j[2],cell=j[4],seed=j[5])
    path=folder(j);pol=Policy(read_model(path/'model.npz'),0)
    hist=realization(pol)
    base=expectations(pol.step(hist[:,-1:]))
    original=read(path/'market.json')
    pol.mem=None;prev=0;rows=[]
    for lag in TRUNC[::-1]:
        end=len(hist[0])-lag
        pol.feed(hist[:,prev:end]);prev=end
        real=pol.mem
        for label,mem in [('swap',tuple(np.roll(t,1,axis=1) for t in real)),('zero',None),('check',real)]:
            pol.mem=mem;pol.feed(hist[:,end:])
            dec=expectations(pol.output(pol.mem[0]))
            p,d=np.abs(dec-base).mean((0,1))
            if label=='check':
                assert p<1e-10 and d<1.e-10
            else:
                if label=='zero':
                    r=next(t for t in original['truncation'] if t['lag']==lag)
                    assert abs(r['price']-p)<1.e-10 and abs(r['credit']-d)<1.e-10
                rows.append(dict(**props_local,lag=lag,method=label,price=p,credit=d))
        pol.mem=real
    return rows
if __name__=='__main__':
    js=[j for j in jobs('test') if j[3]==0]
    selection=read(ROOT/'selection.json')
    rows=[]
    with ProcessPoolExecutor(5,initializer=low) as pool:
        for i,b in enumerate(pool.map(swap_prefix,js)):
            rows.extend(b)
            if i%12==0:print(i+1,'/',len(js),flush=True)
    csv_out('prefix_seeds',rows)
    out=[]
    for m in MKT:
        for a in ALG:
            for role in ['fixed','tuned']:
                c=fixed(m,a) if role=='fixed' else selection[key(m,a,0)]['winner']
                for lag in TRUNC:
                    for method in ['swap','zero']:
                        sub=[r for r in rows if r['market']==m and r['algorithm']==a and r['cell']==c and r['lag']==lag and r['method']==method]
                        assert len(sub)==12
                        for metric in (['price','credit'] if m=='credit' else ['price']):
                            out.append(dict(market=m,algorithm=a,role=role,lag=lag,method=method,metric=metric,**mean_ci([x[metric] for x in sub])))
    csv_out('prefix',out);dump(PUB/'prefix.json',out)
    print('checked',len(js))
