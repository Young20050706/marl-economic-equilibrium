"""Additional checks, independent from the training/selection code. Never retune by these results."""
from aggregate import *
def prefix_one(j):
    from memory_phase3.param_paths import Policy,realization,expectations
    z,r=readtask(j,VER)
    pol=Policy(z,j[3])
    hist=realization(pol)
    base=expectations(pol.step(hist[:,-8:]))
    m=load(rootof(j)/'metrics.json')['data']
    q=hist[:,-512:,:2].mean()*.7+1.4
    assert abs(q-m['price'])<1e-10
    if j[3]:
        # Actually alter all earlier histories while keeping the last 8 identical.
        other=hist.copy()
        other[:,:-8]=np.roll(other[:,:-8],1,axis=0)
        check=expectations(pol.step(other))
        assert np.array_equal(check,base)
        return []
    rows=[];prev=0;pol.mem=None
    for lag in [64,32,16,8,4,2,1]:
        end=hist.shape[1]-lag
        pol.feed(hist[:,prev:end]);prev=end;real=pol.mem
        for how,mem in [('swap',tuple(np.roll(v,1,axis=1) for v in real)),('zero',None),('check',real)]:
            pol.mem=mem;pol.feed(hist[:,end:])
            alt=expectations(pol.output(pol.mem[0]))
            p,d=abs(alt-base).mean((0,1))
            if how=='check':
                assert max(p,d)<1e-10,(p,d)
            else:
                rows.append(dict(config=j[5],phase=j[0],seed=j[-1],recent=lag,method=how,price=p,credit=d))
        pol.mem=real
    return rows
def verify_mem(workers):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as pool:
        rows=[row for v in pool.map(prefix_one,jobs('confirm')) for row in v]
    a=pd.DataFrame(rows)
    assert len(a)==(len(jobs('confirm'))-12)*14
    emit('prefix_seeds',a);emit('prefix',summarize(a,['config','phase','recent','method'],['price','credit']))
    old=pd.read_csv(HERE.parent/'reference/publication/seeds.csv')
    old=old[(old.stage=='dev')&(old.market=='credit')&(old.memory=='LSTM')&(old.algorithm=='mappo')&(old.cell==28)]
    now=pd.read_csv(PUB/'seeds.csv')
    now=now[(now.config=='LSTM_b1_h32_t32')&(now.phase=='screen')]
    keys=['seed','price','profit','delta','cut_spot','cut_pv']
    merged=now[keys].merge(old[keys],on='seed',validate='1:1',suffixes=('_new','_old'))
    assert len(merged)==4
    emit('baseline_seed_check',merged)
    dump(PUB/'crosscheck.json',dict(prefix_models=len(jobs('confirm'))-12,K8_exact_exclusions=12,original_history_check='absolute error less than 1e-10',legacy_seed_mean_difference={m:float((merged[m+'_new']-merged[m+'_old']).mean()) for m in keys[1:]}))
def verify_econ(pilot=False):
    from econ_eval import parts,static
    from credit_phase2.policy import Frozen,quad
    from scipy.special import ndtr
    market=pd.read_csv(HERE/'inputs/markets.csv')
    pf=pd.read_csv(HERE/'inputs/profile_checks.csv').merge(market,on='market_id',validate='m:1')
    assert len(pf)==4*3467
    def independent(x,d,y,e,share,pv,fee):
        ux=np.exp((2.1-x)/.26);uy=np.exp((2.1-y)/.26)
        return (x-1)*(1-share)*ux/(1+ux+uy)+(pv*x-1)*share*d*ux/(1+d*ux+e*uy)-fee*d
    errs=[]
    for side,opp in [('A','B'),('B','A')]:
        x,d,y,e,v=[pf[k].to_numpy() for k in ['price_'+side,'open_'+side,'price_'+opp,'open_'+opp,'pv_'+side]]
        a=pf.share.to_numpy();f=pf.fee_yuan.to_numpy()
        prof=independent(x,d,y,e,a,v,f)
        alt=independent(pf['alt_price_'+side].to_numpy(),1-d,y,e,a,v,f)
        errs.extend([np.max(abs(prof-pf['profit_'+side])),np.max(abs(alt-prof-pf['switch_gain_'+side])),np.max(abs(prof-parts(x,d,y,e,a,f,v)[0]))])
    assert max(errs)<1.e-9,errs
    r=pd.read_csv(HERE/'inputs/theory_by_market.csv').merge(market,on='market_id',validate='1:1').dropna(subset=['sym_prob'])
    assert len(r)==3346
    b=r.sym_prob.to_numpy();c=r.sym_close_price.fillna(1.6).to_numpy();p=r.sym_open_price.fillna(1.6).to_numpy()
    fees=r.fee_yuan.to_numpy();v=r.pv_A.to_numpy();a=r.share.to_numpy()
    z=np.zeros_like(b)
    for d,t in enumerate((c,p)):
        for e,s in enumerate((c,p)):
            z+=(b if d else 1-b)*(b if e else 1-b)*independent(t,d,s,e,a,v,fees)
    e0=np.max(abs(z-r.sym_profit));assert e0<1e-8
    # Re-integrate selected frozen distributions using a different quadrature order and price grid.
    errors=[]
    for j in jobs('first' if pilot else 'static'):
        if not (j[-1]%100==1 and j[5] in ['T01_S200','T01_S220','A090_B098','A098_B090','A100_B100','F0900','T06_S600']):continue
        z,_=readtask(j,VER);mu,sd,pr=Frozen(z).params(None);pr=pr[:,0]
        data=load(rootof(j)/'metrics.json')['data']
        dist=[]
        for i in (0,1):
            pp,ww=quad(mu[i,0],sd[i,0,:,None],112)
            dist.append((pp.ravel(),np.repeat([0,1],pp.shape[1]),(np.array([1-pr[i],pr[i]])[:,None]*ww).ravel()))
        for i in (0,1):
            x,d,w=dist[i];y,e,t=dist[1-i]
            v=j[8+i];a=j[6];fee=j[7]
            income=w@independent(x[:,None],d[:,None],y,e,a,v,fee)@t
            err=abs(income-data['profit'+'AB'[i]])
            grid=np.linspace(1.4,2.1,1401)[:,None]
            dense=max(np.max(independent(grid,h,y,e,a,v,fee)@t) for h in (0,1))
            gap=dense-income-data['gain'+'AB'[i]]
            errors.append(dict(job_id=j[4],firm='AB'[i],profit_error=err,grid_minus_analytic_gain=gap))
            assert err<1.e-9 and -1e-6<gap<1e-8,(j,err,gap)
    if not pilot:emit('independent_checks',pd.DataFrame(errors))
    dump(PUB/'crosscheck.json',dict(profiles=len(pf),available_symmetric=len(r),payoff_max_abs_error=max(errs),symmetric_max_abs_error=e0,independent_firm_checks=len(errors),independent_max_profit_error=max(x['profit_error'] for x in errors)))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6)
    ap.add_argument("--pilot",action="store_true");args=ap.parse_args()
    if args.pilot:PUB=HERE.parent/"preview_first"
    if MEM:verify_mem(args.workers)
    else:verify_econ(args.pilot)
    print(load(PUB/'crosscheck.json'))
