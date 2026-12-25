"""Independent tabular Q-learning and textbook Dyna-Q with separately counted planning."""
from pathlib import Path
import numpy as np
from numba import njit
from .common import BUDGET, CAP, WINDOW, PROTOCOL, Pricing, read, write_json, write_npz

LOG_INTERVAL = 76_800


@njit(cache=True)
def uniform(rng, index):
    x = rng[index]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    rng[index] = x
    return float((x*np.uint64(2685821657736338717)) >> np.uint64(11)) * (1./9007199254740992.)


def initialize(game, variant, seed):
    size = 1 if variant == "static" else 225
    discount = 0. if variant == "static" else .95
    initial = game.pay.mean(axis=1)/(1.-discount)
    q = np.tile(initial, (2,size,1))
    streams = np.random.SeedSequence([seed,20261211]).generate_state(4, dtype=np.uint64)
    first = int(np.random.default_rng(np.random.SeedSequence([seed,17])).integers(size))
    return dict(q=q, greedy=q.argmax(2).astype(np.int64), rng=streams,
                control=np.array([0,first,0,0], np.int64),
                rewards=np.zeros_like(q), successors=np.full(q.shape,-1,np.int64),
                visited=np.zeros((2,size*15),np.int64), nvisited=np.zeros(2,np.int64))


@njit(cache=True)
def kernel(q, greedy, rng, ctrl, rewards, successors, visited, nvisited,
           payoff, prices, alpha, beta, gamma, plans, limit, stop_stable):
    t,s=ctrl[0],ctrl[1]
    sample=np.zeros(4)
    while t<limit:
        eps=np.exp(-beta*t)
        a=greedy[0,s]; b=greedy[1,s]
        if uniform(rng,0)<eps:a=int(15*uniform(rng,0))
        if uniform(rng,1)<eps:b=int(15*uniform(rng,1))
        nxt=0 if gamma==0. else 15*a+b
        t+=1
        for i in range(2):
            act=a if i==0 else b
            other=b if i==0 else a
            reward=payoff[act,other]
            sample[i]+=prices[act]
            sample[2+i]+=reward
            if plans>0:
                if successors[i,s,act]<0:
                    visited[i,nvisited[i]]=s*15+act
                    nvisited[i]+=1
                rewards[i,s,act]=reward
                successors[i,s,act]=nxt
            for k in range(1+plans):
                if k==0:
                    row,choice,to,r=s,act,nxt,reward
                else:
                    pair=visited[i,int(uniform(rng,i+2)*nvisited[i])]
                    row,choice=pair//15,pair%15
                    to,r=successors[i,row,choice],rewards[i,row,choice]
                target=r+gamma*q[i,to,greedy[i,to]]
                q[i,row,choice]+=(target-q[i,row,choice])*alpha
                best=np.argmax(q[i,row])
                if best!=greedy[i,row]:
                    greedy[i,row]=best
                    ctrl[2+i]=t
        s=nxt
        if stop_stable and t-max(ctrl[2],ctrl[3])>=100_000:break
    ctrl[0],ctrl[1]=t,s
    return sample


def advance(st, game, variant, plans, limit, *, native_stop=False):
    alpha,beta,gamma=(.25,1e-4,0.) if variant=="static" else (.15,4e-6,.95)
    return kernel(st["q"],st["greedy"],st["rng"],st["control"],st["rewards"],st["successors"],
                  st["visited"],st["nvisited"],game.pay,game.grid,alpha,beta,gamma,plans,limit,native_stop)


def load_state(path, key):
    with np.load(path,allow_pickle=False) as z:
        if z["identity"].item()!=key:raise ValueError(f"Checkpoint mismatch: {path}")
        return {k:z[k] for k in ("q","greedy","rng","control","rewards","successors","visited","nvisited")},z["curve"].tolist()


def save_state(path, key, st, curve):
    write_npz(path,identity=np.array(key),curve=np.asarray(curve),**st)


def freeze(folder, label, key, st, curve):
    t=int(st["control"][0])
    ages=t-st["control"][2:]
    write_npz(folder/f"{label}.npz",identity=np.array(key),step=t,policy=st["greedy"],q=st["q"],
              initial_for_cycle=st["control"][1],age=ages,stable=ages>=WINDOW,curve=np.asarray(curve))


def train_table(folder, algorithm, variant, seed, identity, original=False):
    game=Pricing(original)
    key=f"{identity}/{algorithm}/{variant}/{seed}"
    recovery=folder/"recovery.npz"
    if recovery.exists():st,curve=load_state(recovery,key)
    else:st,curve=initialize(game,variant,seed),[]
    plans=5 if algorithm=="dyna" else 0
    limit=1_000_000_000 if original else CAP
    while True:
        t=int(st["control"][0]); ages=t-st["control"][2:]
        stable=bool(np.all(ages>=WINDOW))
        if not original and t==BUDGET and not (folder/"primary.npz").exists():
            freeze(folder,"primary",key,st,curve)
        if (original or t>=BUDGET) and (stable or t>=limit):
            if original or t!=BUDGET: freeze(folder,"final",key,st,curve)
            return dict(periods=t,stable=stable,stable_firms=(ages>=WINDOW).tolist(),
                        primary=("primary" if not original else "final"),
                        last=("final" if original or t!=BUDGET else "primary"),
                        sim_steps_per_firm=plans*t,cap_reached=t==limit,identity=key)
        until=min(t+(1_000_000 if original else LOG_INTERVAL),limit)
        if not original and t<BUDGET:until=min(until,BUDGET)
        block=advance(st,game,variant,plans,until,native_stop=original or t>=BUDGET)
        end=int(st["control"][0]);mean=block/(end-t); ages=end-st["control"][2:]
        greedy_mean=game.grid[st["greedy"]].mean(axis=1)
        curve.append([end,*mean.tolist(),*ages.tolist(),*greedy_mean.tolist()])
        if original:
            if end%5_000_000==0:save_state(recovery,key,st,curve)
        elif end%(4*LOG_INTERVAL)==0 or end==BUDGET or end==limit or (end>=BUDGET and min(ages)>=WINDOW):
            save_state(recovery,key,st,curve)
        if not original and (len(curve)%4==0 or end>=BUDGET):
            write_json(folder/"status.json",dict(periods=end,kind=algorithm,seed=seed,stable_firms=(ages>=WINDOW).tolist()))


@njit(cache=True)
def follow_value(next_state, reward, gamma):
    n=len(reward); value=np.zeros(n); flag=np.zeros(n,np.int8)
    position=np.zeros(n,np.int64);stack=np.empty(n,np.int64)
    for first in range(n):
        if flag[first]:continue
        s=first; length=0
        while flag[s]==0:
            flag[s]=1;position[s]=length;stack[length]=s;length+=1;s=next_state[s]
        if flag[s]==1:
            head=position[s]; total=0.; factor=1.
            for k in range(head,length):
                total+=factor*reward[stack[k]];factor*=gamma
            value[s]=total/(1-factor);flag[s]=2
        for k in range(length-1,-1,-1):
            node=stack[k]
            if flag[node]!=2:
                value[node]=reward[node]+gamma*value[next_state[node]];flag[node]=2
    return value


@njit(cache=True)
def solve_discrete(policy, pay, gamma=.95):
    n=policy.shape[1];states=np.arange(n)
    successor=15*policy[0]+policy[1]
    native=np.empty((2,n));optimal=np.empty((2,n));responses=np.empty((2,n),np.int64)
    one_step_gap=np.empty((2,n))
    for i in range(2):
        other=policy[1-i];immediate=np.empty(n)
        for s in range(n):immediate[s]=pay[policy[i,s],other[s]]
        native[i]=follow_value(successor,immediate,gamma)
        action=policy[i].copy()
        for iteration in range(1000):
            succ=np.empty(n,np.int64);reward=np.empty(n)
            for s in range(n):
                succ[s]=15*action[s]+other[s] if i==0 else 15*other[s]+action[s]
                reward[s]=pay[action[s],other[s]]
            v=follow_value(succ,reward,gamma)
            changed=False
            for s in range(n):
                j=other[s];best=v[s];which=action[s]
                for a in range(15):
                    to=15*a+j if i==0 else 15*j+a
                    candidate=pay[a,j]+gamma*v[to]
                    if candidate>best+1e-12:best,which=candidate,a
                if which!=action[s]:
                    action[s]=which;changed=True
            if not changed:break
        else:raise ValueError("Finite best-response solver did not converge")
        optimal[i]=v;responses[i]=action
        for s in states:
            one_step_gap[i,s]=v[s]-pay[policy[i,s],other[s]]-gamma*v[successor[s]]
    return native,optimal,responses,one_step_gap


def limit_cycle(policy, start):
    seen={};path=[];s=int(start)
    while s not in seen:
        seen[s]=len(path);path.append(s);s=int(15*policy[0,s]+policy[1,s])
    return np.asarray(path[seen[s]:],dtype=int)


def original_statistics(folder, game=None):
    game=Pricing(True) if game is None else game
    with np.load(folder/"final.npz") as z:
        policy=z["policy"]; on=limit_cycle(policy,z["initial_for_cycle"].item())
    native,opt,response,local=solve_discrete(policy,game.pay)
    qloss=(opt-native)/np.maximum(opt,1e-15)
    local_loss=local/np.maximum(opt,1e-15)
    prices=game.grid[policy[:,on]]
    pi=np.stack([game.pay[policy[i,on],policy[1-i,on]] for i in (0,1)])
    return dict(cycle=len(on),symmetric_fixed=bool(len(on)==1 and policy[0,on[0]]==policy[1,on[0]]),
                average_price=float(prices.mean()),profit_gain=float((pi.mean()-game.pi_n)/(game.pi_m-game.pi_n)),
                on_nash=bool(np.max(np.abs(opt[:,on]-native[:,on]))<1e-8),
                all_nash=bool(np.max(np.abs(opt-native))<1e-8),
                qloss_on=float(qloss[:,on].mean()),qloss_all=float(qloss.mean()),
                qstar_action_gap_on=float(local_loss[:,on].mean()),qstar_action_gap_all=float(local_loss.mean()))
