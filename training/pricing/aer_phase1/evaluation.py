"""Held-out pricing, exact finite-state and numerical continuous deviations, and cut impulses."""
import numpy as np
import torch
from scipy.special import expit
from . import continuous_br as br
from .common import GAMMA, PRICE_TOL, GAIN_TOL, Pricing, write_json, write_npz
from .model import LOW, HIGH, SPAN, IndependentActors
from .tabular import solve_discrete, limit_cycle

PATHS=512
PROBE=256


class Frozen:
    def __init__(self,state):
        self.weights=[state[f"weights.{i}"].double().numpy() for i in range(3)]
        self.biases=[state[f"biases.{i}"][:,0,:].double().numpy() for i in range(3)]
        self.sd=state["log_std"].clamp(-5.8,-.15).double().exp().numpy()
    def parameters(self,states):
        values=[]
        for j in range(2):
            x=2*states-1.
            for i in range(3):
                x=x@self.weights[i][j]+self.biases[i][j]
                if i<2:
                    x=np.tanh(x)
            values.append(expit(x[:,0]))
        return np.stack(values,axis=1),self.sd
    def act(self,states,noises):
        loc,sd=self.parameters(states)
        return np.clip(loc+noises*sd,0.,1.)


class GridPolicy:
    def __init__(self,policy):
        self.policy=policy
    def act(self,states,noises=None):
        ij=np.rint(14*states).astype(np.int64)
        s=15*ij[:,0]+ij[:,1] if self.policy.shape[1]>1 else np.zeros(len(states),dtype=int)
        return self.policy[:,s].T/14.


def cash(actions,game):
    p=game.grid[0]+(game.grid[-1]-game.grid[0])*actions
    return game.profit(p,p[:,::-1])


def summarize_path(diff):
    return dict(mean=float(diff.mean()),se=float(diff.std(ddof=1)/np.sqrt(len(diff))))


def assess_static(policy,game):
    rows=[]
    if isinstance(policy,GridPolicy):
        a=policy.policy[:,0]; p=game.grid[a]
        prices=game.grid[game.pure]
        nearest=prices[np.argmin(np.max(np.abs(prices-p[None,:]),axis=1))]
        for i in (0,1):
            j=a[1-i];best=int(game.br_grid[j]);gain=float(game.pay[best,j]-game.pay[a[i],j])
            rows.append(dict(mean_price=float(p[i]),p10=float(p[i]),p50=float(p[i]),p90=float(p[i]),
                    abs_error=float(abs(p[i]-nearest[i])),profit=float(game.pay[a[i],j]),
                    br_price=float(game.grid[best]),br_gain=gain,gain_share=gain/game.pi_n))
    else:
        loc,sd=policy.parameters(np.full((1,2),.5));loc=loc[0]
        points,weights=br.distribution(loc,sd[:,None],80)
        price=LOW+SPAN*points
        for i in (0,1):
            j=1-i
            pay=float(weights[i]@game.profit(price[i,:,None],price[j,None,:])@weights[j])
            bp,bv,bound=br.static_best_response(price[j],weights[j])
            alt,aw=br.distribution(loc[j],sd[j],48)
            error=abs(float(game.profit(bp,LOW+SPAN*alt[0])@aw[0])-bv)
            if error>1e-8:raise ValueError("Unstable one-shot quadrature")
            row=br.price_statistics(loc[i],sd[i])
            row.update(profit=pay,br_price=bp,br_gain=bv-pay,gain_share=(bv-pay)/game.pi_n,
                       optimality_bound=bound,integration_error=error)
            rows.append(row)
    for i,row in enumerate(rows):
        row.update(firm=i+1,passed=row["abs_error"]<=PRICE_TOL and row["gain_share"]<=GAIN_TOL)
    return dict(firms=rows,passed=all(r["passed"] for r in rows))


def native_grid_value(policy,size,game):
    axis=np.linspace(0.,1.,size)
    states=np.stack(np.meshgrid(axis,axis,indexing="ij"),axis=-1).reshape(-1,2)
    loc,sd=policy.parameters(states)
    mix=[br.interpolation_weights(loc[:,i],float(sd[i]),axis) for i in (0,1)]
    immediate=np.empty((len(states),2))
    for j in range(0,len(states),64):
        v=loc[j:j+64]
        x,wx=br.distribution(v[:,0],sd[0]);y,wy=br.distribution(v[:,1],sd[1])
        x=(LOW+SPAN*x)[:,:,None];y=(LOW+SPAN*y)[:,None,:]
        wg=wx[:,:,None]*wy[:,None,:]
        immediate[j:j+len(v),0]=(game.profit(x,y)*wg).sum((1,2))
        immediate[j:j+len(v),1]=(game.profit(y,x)*wg).sum((1,2))
    output=[]
    for i in (0,1):
        v=np.zeros(len(states))
        for _ in range(800):
            future=((mix[0]@v.reshape(size,size))*mix[1]).sum(1)
            fresh=immediate[:,i]+GAMMA*future;d=fresh-v
            if abs(d).max()<2e-9:break
            v=fresh+.5*(d.max()+d.min())*GAMMA/(1-GAMMA)
        else:raise ArithmeticError("Native policy value failed to converge")
        output.append(fresh.reshape(size,size))
    return output


def play(policy,state,noise,game,firm=None,response=None):
    s=state.copy();value=np.zeros_like(s)
    for day,innovation in enumerate(noise):
        a=policy.act(s,innovation)
        if response is not None:
            if isinstance(policy,GridPolicy):
                ix=np.rint(14*s).astype(int)
                a[:,firm]=response[15*ix[:,0]+ix[:,1]]/14.
            else:a[:,firm]=br.interpolate(response,s)
        value+=GAMMA**day*cash(a,game);s=a
    return value*(1-GAMMA)


def impulse(policy,start,noise,game,firm,force=True):
    s0=start.copy();s1=start.copy();rows=[];dval=np.zeros(len(start));recovered=np.zeros(len(start),int)
    streak=np.zeros(len(start),int);spotgain=None
    other=1-firm;low=game.grid[0];span=game.grid[-1]-low
    rival_previous=low+span*start[:,other]
    if isinstance(policy,GridPolicy):cut=game.br_grid[np.rint(start[:,other]*14).astype(int)]/14.
    else:cut=(game.myopic(rival_previous)-low)/span
    for t,innov in enumerate(noise):
        baseline=policy.act(s0,innov);treated=policy.act(s1,innov)
        if t==0:
            active=(baseline[:,firm]-cut)>1e-12
            if force:treated[active,firm]=cut[active]
        diff=(treated-baseline)*span
        gain=cash(treated,game)-cash(baseline,game)
        dval+=GAMMA**t*gain[:,firm]
        if t==0:spotgain=gain[:,firm].copy()
        if t>0:
            streak=np.where(np.max(abs(diff),axis=1)<=PRICE_TOL,streak+1,0)
            back=active&(recovered==0)&(streak==3)
            recovered[back]=t-1  # first period of the three, first intervention period is one
        if t<21:
            rows.append(dict(period=t+1,eligible=int(active.sum()),
                    own=float(diff[active,firm].mean()) if active.any() else None,
                    rival=float(diff[active,other].mean()) if active.any() else None))
        s0,s1=baseline,treated
    dval*=1-GAMMA
    result=dict(firm=firm+1,eligible=int(active.sum()),not_cut=int((~active).sum()),paths=len(start),
                normalized_pv_gain=float(dval[active].mean()) if active.any() else None,
                unprofitable_rate=float((dval[active]<-1e-12).mean()) if active.any() else None,
                first_period_gain=float(spotgain[active].mean()) if active.any() else None,
                recovery_rate=float((recovered[active]>0).mean()) if active.any() else None,
                median_recovery_if_recovered=float(np.median(recovered[recovered>0])) if (recovered>0).any() else None,
                time_series=rows)
    return result,dict(active=active,gain=dval,recovered=recovered,spot_gain=spotgain)


def assess_repeated(policy,game,start_from_training,path):
    rng=np.random.default_rng(762301);state=rng.random((PATHS,2))
    finite=isinstance(policy,GridPolicy)
    if finite:state=np.floor(15*state)/14.
    prices=np.zeros_like(state);profits=np.zeros_like(state)
    for t in range(768):
        state=policy.act(state,rng.standard_normal(state.shape))
        if t>=256:
            prices+=game.grid[0]+(game.grid[-1]-game.grid[0])*state;profits+=cash(state,game)
    prices/=512;profits/=512
    start=state.copy();noise=rng.standard_normal((PROBE,PATHS,2))
    baseline=play(policy,start,noise,game)
    arrays=dict(prices=prices,profits=profits,base_pv=baseline,start=start)
    responses=[];impulses=[];cycle=None
    if finite:
        native,opt,actions,local=solve_discrete(policy.policy,game.pay)
        assert np.all(opt+1e-8>=native)
        on=limit_cycle(policy.policy,start_from_training)
        cycle=dict(length=len(on),states=on.tolist(),prices=game.grid[policy.policy[:,on]].T.tolist())
        sindex=np.rint(14*start).astype(int);si=15*sindex[:,0]+sindex[:,1]
        for i in (0,1):
            counter=play(policy,start,noise,game,i,actions[i])
            diff=counter[:,i]-baseline[:,i]
            exact=(1-GAMMA)*(opt[i,si]-native[i,si])
            if np.max(np.abs(diff-exact))>2e-6:raise ArithmeticError("Incorrect table deviation payoff")
            responses.append(dict(firm=i+1,gain=float(exact.mean()),heldout_gain=summarize_path(diff),
                     all_state_mean=float((1-GAMMA)*(opt[i]-native[i]).mean()),
                     all_state_max=float((1-GAMMA)*(opt[i]-native[i]).max()),
                     on_cycle_nash=bool(np.max(opt[i,on]-native[i,on])<1e-8),precision="finite_exact"))
            arrays[f"deviation_{i+1}"]=diff;arrays[f"all_states_{i+1}"]=(1-GAMMA)*(opt[i]-native[i])
    else:
        meshes={i:[] for i in (0,1)}
        for size in (33,65):
            native=native_grid_value(policy,size,game)
            for i in (0,1):
                action,val,audit=br.dynamic_response(policy,i,size)
                diff=play(policy,start,noise,game,i,action)[:,i]-baseline[:,i]
                grid_gap=(1-GAMMA)*(val-native[i])
                audit.update(heldout_gain=summarize_path(diff),all_state_mean=float(grid_gap.mean()),
                             all_state_max=float(grid_gap.max()),all_state_min=float(grid_gap.min()))
                meshes[i].append(audit)
                arrays[f"deviation_{i+1}_{size}"]=diff
                arrays[f"response_{i+1}_{size}"]=action
                arrays[f"state_gaps_{i+1}_{size}"]=grid_gap
        for i in (0,1):
            coarse,fine=meshes[i]; gap=fine["heldout_gain"]["mean"]-coarse["heldout_gain"]["mean"]
            responses.append(dict(firm=i+1,gain=fine["heldout_gain"]["mean"],heldout_gain=fine["heldout_gain"],
                    all_state_mean=fine["all_state_mean"],all_state_max=fine["all_state_max"],mesh_delta=gap,
                    mesh=meshes[i],precision="mesh_agreement" if abs(gap)<=.0002 else "mesh_sensitive"))
    for i in (0,1):
        row,raw=impulse(policy,start,noise,game,i)
        impulses.append(row)
        for k,v in raw.items():arrays[f"cut_{i+1}_{k}"]=v
    if not all(np.isfinite(v).all() for v in arrays.values()):raise ArithmeticError("Nonfinite path output")
    write_npz(path,**arrays)
    return dict(paths=PATHS,burn=256,measured_periods=512,probe_periods=PROBE,mean_price=prices.mean(0).tolist(),
                mean_profit=profits.mean(0).tolist(),profit_gain=((profits.mean(0)-game.pi_n)/(game.pi_m-game.pi_n)).tolist(),
                responses=responses,impulse=impulses,limit_cycle=cycle)
