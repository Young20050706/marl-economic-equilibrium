"""On-policy continuous-price learners. Both actors receive only their own profit."""
from collections import deque
import numpy as np
import torch
from torch.nn import functional as F
from .common import BATCH, BUDGET, CAP, GAMMA, PRICE_TOL, write_json, write_torch
from .model import IndependentActors, critic, PARAMS, LOW, SPAN, log_probability, tensor_profit

BASE_UPDATES=BUDGET//BATCH
LAST_UPDATES=CAP//BATCH
TAIL=33


def probe_states(static):
    if static:return torch.full((1,2),.5)
    axis=torch.linspace(0.,1.,33)
    return torch.cartesian_prod(axis,axis)


@torch.no_grad()
def quantiles(actor, probes):
    loc,sd=actor(probes)
    z=torch.tensor([-1.2815515655446004,0.,1.2815515655446004],dtype=loc.dtype)
    return (LOW+SPAN*(loc[:,:,None]+sd[None,:,None]*z).clamp(0,1)).cpu()


def price_drift(tail):
    prices=torch.stack(tuple(tail))
    return (prices.amax(0)-prices.amin(0)).amax(dim=(0,2)).tolist()


class NeuralTrainer:
    def __init__(self, algorithm, variant, seed):
        torch.set_num_threads(1);torch.manual_seed(seed)
        self.algo=algorithm;self.static=variant=="static"
        self.actor=IndependentActors()
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=PARAMS["actor_lr"],eps=1e-5)
        self.rng=torch.Generator().manual_seed(100000+seed)
        self.n,self.h=(96,32) if algorithm=="mappo" else (12,256)
        self.empty=torch.full((1,2),.5)
        self.history=torch.rand((self.n,2),generator=self.rng)
        self.value=self.co=None
        if algorithm=="mappo":
            self.value=critic()
            self.co=torch.optim.Adam(self.value.parameters(),lr=PARAMS["critic_lr"],eps=1e-5)
        self.grid=probe_states(self.static)
        self.tail=deque([quantiles(self.actor,self.grid)],maxlen=TAIL+1)
        self.update=0;self.curve=[]
        self.discount_weights=GAMMA**torch.arange(self.h,dtype=torch.float32)

    @torch.no_grad()
    def rollout(self):
        e=torch.randn((self.h,self.n,2),generator=self.rng)
        if self.static:
            loc,sd=self.actor(self.empty)
            actions=(loc+sd*e).clamp(0,1)
            old=log_probability(actions,loc,sd) if self.value is not None else None
            return self.empty,actions,old
        if self.algo=="reinforce":
            # Complete finite Monte Carlo trajectories with a negligible discounted tail.
            self.history=torch.rand((self.n,2),generator=self.rng)
        states=torch.empty_like(e); actions=torch.empty_like(e)
        old=torch.empty_like(e) if self.value is not None else None
        for t in range(self.h):
            states[t]=self.history
            loc,sd=self.actor(self.history)
            self.history=(loc+sd*e[t]).clamp(0,1)
            actions[t]=self.history
            if old is not None:old[t]=log_probability(self.history,loc,sd)
        return states,actions,old

    def mappo_update(self,states,actions,old,rewards):
        with torch.no_grad():
            if self.static:
                adv=rewards-self.value(self.empty);targets=rewards
            else:
                v=self.value(states)
                nxt=torch.cat((v[1:],self.value(self.history)[None]),dim=0)
                delta=rewards+GAMMA*nxt-v
                adv=torch.empty_like(delta); tail=torch.zeros_like(v[0])
                for t in reversed(range(self.h)):
                    tail=delta[t]+GAMMA*PARAMS["gae_lambda"]*tail;adv[t]=tail
                targets=v+adv
            adv=adv.reshape(BATCH,2)
            adv=(adv-adv.mean(0))/(adv.std(0,unbiased=False)+1e-6)
            targets=targets.reshape(BATCH,2);old=old.reshape(BATCH,2);actions=actions.reshape(BATCH,2)
        for _ in range(PARAMS["epochs"]):
            for rows in torch.randperm(BATCH,generator=self.rng).chunk(PARAMS["minibatches"]):
                x=self.empty if self.static else states.reshape(BATCH,2)[rows]
                loc,sd=self.actor(x)
                ratio=(log_probability(actions[rows],loc,sd)-old[rows]).clamp(-15,15).exp()
                clipped=ratio.clamp(1-PARAMS["clip"],1+PARAMS["clip"])
                aloss=-torch.minimum(ratio*adv[rows],clipped*adv[rows]).mean()
                pred=self.value(x).expand_as(targets[rows])
                vloss=F.smooth_l1_loss(pred,targets[rows])
                self.ao.zero_grad(set_to_none=True);self.co.zero_grad(set_to_none=True)
                (aloss+vloss).backward()
                for net in (self.actor,self.value):
                    torch.nn.utils.clip_grad_norm_(net.parameters(),PARAMS["max_norm"],error_if_nonfinite=True)
                self.ao.step();self.co.step()

    def reinforce_update(self,states,actions,rewards):
        with torch.no_grad():
            if self.static:
                values=rewards.reshape(1,BATCH,2)
                adv=(values-values.mean(1,keepdim=True))*BATCH/(BATCH-1)
            else:
                values=torch.empty_like(rewards); total=torch.zeros_like(rewards[0])
                for t in reversed(range(self.h)):
                    total=rewards[t]+GAMMA*total;values[t]=total
                # Subtract the mean return of the OTHER independent markets, never a critic.
                adv=(values-values.mean(1,keepdim=True))*self.n/(self.n-1)
                w=self.discount_weights
                adv=adv*(w/w.mean())[:,None,None]
        x=self.empty if self.static else states.reshape(BATCH,2)
        loc,sd=self.actor(x)
        loss=-(log_probability(actions.reshape(BATCH,2),loc,sd)*adv.reshape(BATCH,2)).mean()
        self.ao.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(),PARAMS["max_norm"],error_if_nonfinite=True)
        self.ao.step()

    def step(self):
        states,actions,old=self.rollout()
        rewards=tensor_profit(actions)
        if self.value is None:self.reinforce_update(states,actions,rewards)
        else:self.mappo_update(states,actions,old,rewards)
        self.update+=1
        q=quantiles(self.actor,self.grid)
        self.tail.append(q)
        return [self.update*BATCH,*(LOW+SPAN*actions.mean((0,1))).tolist(),*rewards.mean((0,1)).tolist()]

    def state(self,identity):
        snap=dict(identity=identity,update=self.update,actor=self.actor.state_dict(),ao=self.ao.state_dict(),
                  history=self.history,rng=self.rng.get_state(),tail=torch.stack(tuple(self.tail)),curve=self.curve)
        if self.value is not None:snap.update(critic=self.value.state_dict(),co=self.co.state_dict())
        return snap

    def restore(self,snap,identity):
        if snap["identity"]!=identity:raise ValueError("Neural checkpoint identity mismatch")
        self.actor.load_state_dict(snap["actor"]);self.ao.load_state_dict(snap["ao"])
        if self.value is not None:self.value.load_state_dict(snap["critic"]);self.co.load_state_dict(snap["co"])
        self.update=snap["update"];self.rng.set_state(snap["rng"]);self.history=snap["history"]
        self.curve=snap["curve"];self.tail=deque(snap["tail"].unbind(),maxlen=TAIL+1)

    def freeze(self,folder,label,identity,drift):
        write_torch(folder/f"{label}.pt",dict(identity=identity,update=self.update,actor=self.actor.state_dict(),
                    quantiles=torch.stack(tuple(self.tail)),drift=drift,stable=[d<=PRICE_TOL for d in drift],curve=self.curve))


def train_neural(folder,algorithm,variant,seed,identity):
    key=f"{identity}/{algorithm}/{variant}/{seed}"
    tr=NeuralTrainer(algorithm,variant,seed)
    rec=folder/"recovery.pt"
    if rec.exists():tr.restore(torch.load(rec,map_location="cpu",weights_only=True),key)
    while True:
        u=tr.update
        if u>=BASE_UPDATES:
            drift=price_drift(tr.tail);stable=[d<=PRICE_TOL for d in drift]
            if u==BASE_UPDATES and not (folder/"primary.pt").exists():tr.freeze(folder,"primary",key,drift)
            if all(stable) or u==LAST_UPDATES:
                if u!=BASE_UPDATES:tr.freeze(folder,"final",key,drift)
                return dict(periods=u*BATCH,stable=all(stable),stable_firms=stable,primary="primary",
                            last="primary" if u==BASE_UPDATES else "final",cap_reached=u==LAST_UPDATES,identity=key)
        row=tr.step();u=tr.update
        check=(u%25==0 or u==1 or u>=BASE_UPDATES)
        if check:
            drift=price_drift(tr.tail)
            if u<=BASE_UPDATES or u%25==0 or max(drift)<=PRICE_TOL:
                tr.curve.append(row+drift+tr.tail[-1].mean(0).flatten().tolist())
            if u%25==0 or u==1 or max(drift)<=PRICE_TOL and u>=BASE_UPDATES:
                write_json(folder/"status.json",dict(periods=u*BATCH,seed=seed,kind=algorithm,drift=drift))
        if u%100==0 or u>=BASE_UPDATES and max(drift)<=PRICE_TOL:
            write_torch(rec,tr.state(key))
