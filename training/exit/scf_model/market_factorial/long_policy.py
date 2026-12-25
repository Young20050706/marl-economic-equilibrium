"""Independent firm actors and a centralized, per-firm value estimate."""
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from market_factorial.learning import Linear, Trainer as BaseTrainer
from firm_exit.learner import advantages_for_rollout
from market_factorial.long_market import Market
from market_factorial.long_layout import PHASES, stream
from market_factorial.long_observation import Observation, state


class ShapeProbe:
    needs_obs = True

    def act(self, stage, market, ids, obs, mask):
        self.dim = obs.shape[-1]
        return np.zeros((*mask.shape[:2], market.layout.width[stage])), np.zeros((*mask.shape[:2],0),int)


class Actor(nn.Module):
    def __init__(self, layout, dim, hidden=64):
        super().__init__()
        self.layout = layout
        k = layout.copies
        self.first = Linear(layout.roles, dim, hidden, math.sqrt(2))
        self.second = Linear(layout.roles, hidden, hidden, math.sqrt(2))
        self.head, self.location, self.std_log = nn.ModuleDict(), nn.ParameterDict(), nn.ParameterDict()
        for stage, ids in layout.stage.items():
            w, nc = layout.width[stage], layout.categories.get(stage,0)
            count = len(ids)
            self.head[stage] = Linear(count,hidden,w+3*nc,.015)
            bias = torch.zeros(count,1,w)
            positive = torch.zeros_like(bias,dtype=torch.bool)
            noise = torch.full_like(bias,math.log(.12))
            if stage in ("core","middle"):
                start = 0 if stage=="core" else 2*k
                cols = slice(start,None,5)
                bias[:,:,cols] = 1/k
                bias[:,:,start+2::5] = .5
                positive[:,:,cols] = True
                noise[:,:,start+1::5] = math.log(.006)
            elif stage=="bank":
                bias[:,:,:layout.firms] = .65
                bias[:,:,layout.firms:] = .375
            elif stage=="assembly":
                bias.fill_(.5)
                positive.fill_(True)
            elif stage in ("intent","source","confirm"):
                bias.fill_(.9)
            elif stage=="operations":
                bias[:,:,1] = .5
                positive[:,:,1] = True
            elif stage=="exit":
                bias.fill_(math.log(.0002/.9998))
            elif stage=="dividends":
                bias.fill_(.65)
            self.location[stage] = nn.Parameter(bias)
            if stage!="exit":
                self.std_log[stage] = nn.Parameter(noise)
            self.register_buffer("positive_"+stage,positive)
        self.register_buffer("term_prior",torch.tensor([.7,0.,-.2]))

    def parameters_at(self, s, obs):
        ids = self.layout.stage[s]
        rows = slice(ids[0],ids[-1]+1)
        hidden = self.second(self.first(obs,rows).tanh(),rows).tanh()
        result = self.head[s](hidden)
        w = self.layout.width[s]
        loc = result[:,:,:w]+self.location[s]
        if s=="exit":
            return loc,None,None
        sd = self.std_log[s].clamp(-5.8,-.15).exp()
        nc = self.layout.categories.get(s,0)
        terms = None
        if nc:
            k = self.layout.copies
            start = 0 if s=="core" else 2*k
            loc = loc.clone()
            # A bounded price reference prevents small one-step imitation errors
            # from adding indefinitely to the last quote. The residual is free.
            last_quote = obs[:,:,-2*k:][:,:,:nc]
            loc[:,:,start+1::5] += .5 + .40*(last_quote-.5)
            terms = result[:,:,w:].reshape(*obs.shape[:2],nc,3)+self.term_prior
        return loc,sd,terms

    def action(self,s,obs,mask,saved=None):
        loc,std,logits=self.parameters_at(s,obs)
        if s=="exit":
            chosen=(torch.rand_like(loc)<loc.sigmoid()) if saved is None else saved.bool()
            chosen=chosen&mask
            return chosen.float(),(F.logsigmoid(torch.where(chosen,loc,-loc))*mask).sum(-1)
        w=self.layout.width[s]; positive=getattr(self,"positive_"+s)
        if saved is None:
            raw=loc+std*torch.randn_like(loc)
            continuous=torch.where(positive,raw.clamp_min(0),raw.clamp(0,1))*mask[:,:,:w]
            if logits is not None:
                u=torch.rand_like(logits).clamp_(1e-7,1-1e-7)
                terms=(logits-(-u.log()).log()).argmax(-1)
        else:
            continuous=saved[:,:,:w]
            if logits is not None: terms=saved[:,:,w:].long()
        effective=mask
        if logits is not None:
            effective=mask.clone()
            begin=0 if s=="core" else 2*self.layout.copies
            for k in range(self.layout.categories[s]):
                start=begin+5*k; present=continuous[:,:,start]>0
                effective[:,:,start+1:start+3]&=present[:,:,None]
                effective[:,:,start+4]&=continuous[:,:,start+3]>0
                effective[:,:,w+k]&=present&(continuous[:,:,start+2]<1.)
        z=(continuous-loc)/std
        lp=torch.where(continuous<=0,torch.special.log_ndtr(-loc/std),
                       -.5*z.square()-std.log()-.5*math.log(2*math.pi))
        lp=torch.where((continuous>=1)&~positive,torch.special.log_ndtr((loc-1)/std),lp)
        result=(lp*effective[:,:,:w]).sum(-1)
        a=continuous*effective[:,:,:w]
        if logits is not None:
            result+=(F.log_softmax(logits,-1).gather(-1,terms.unsqueeze(-1)).squeeze(-1)*effective[:,:,w:]).sum(-1)
            a=torch.cat((a,(terms*effective[:,:,w:]).float()),dim=-1)
        return a,result


class Critic(nn.Module):
    def __init__(self, dim, layout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,layout.roles))
        for layer in self.net:
            if isinstance(layer,nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x)


def models(cfg, seed):
    torch.manual_seed(stream(seed,1,cfg["copies"]))
    market = Market(cfg,1)
    probe = ShapeProbe()
    Observation(market,probe).choose("bank")
    return Actor(market.layout,probe.dim), Critic(state(market).shape[-1],market.layout)


class Policy:
    needs_obs = True

    def __init__(self, actor, tape=None):
        self.actor, self.tape = actor,tape

    @torch.no_grad()
    def act(self,s,m,ids,obs,mask):
        x, valid = torch.from_numpy(obs),torch.from_numpy(mask)
        a, lp = self.actor.action(s,x,valid)
        if self.tape is not None:
            self.tape[s].append((x,valid,a,lp))
        w = m.layout.width[s]
        a = a.numpy()
        return a[:,:,:w].astype(np.float64),a[:,:,w:].astype(int)


def sum_roles(values, layout):
    ref = values["operations"]
    result = ref.new_zeros((ref.shape[1],layout.roles))
    for stage,ids in layout.stage.items():
        result[:,ids[0]:ids[-1]+1] += values[stage].T
    return result


class Trainer(BaseTrainer):
    def __init__(self,cfg,seed,device,initial):
        self.cfg, self.seed, self.device = cfg,seed,device
        torch.set_num_threads(1)
        p = cfg["training"]
        self.env = Market(cfg,p["parallel_markets"])
        self.actor,self.critic = models(cfg,seed)
        self.actor.load_state_dict(initial["actor"])
        self.critic.load_state_dict(initial["critic"])
        self.roll_actor = copy.deepcopy(self.actor) if device.startswith("cuda") else self.actor
        self.actor.to(device)
        self.critic.to(device)
        self.ao = torch.optim.Adam(self.actor.parameters(),lr=p["actor_lr"],eps=1e-5,foreach=True)
        self.co = torch.optim.Adam(self.critic.parameters(),lr=p["critic_lr"],eps=1e-5,foreach=True)
        torch.manual_seed(stream(seed,31,cfg["copies"]))
        self.rng = np.random.default_rng(stream(seed,32,cfg["copies"]))
        self.updates = 0

    def update(self):
        env=self.env; cfg=self.cfg; p=cfg["training"]; dev=self.device; h=p["rollout_periods"]
        layout = env.layout
        registered_at_open = env.present | (~env.resolved).any(axis=0)
        tape={s:[] for s in PHASES}; policy=Policy(self.roll_actor,tape)
        states,rewards,ends,bounds_,trunc=[],[],[],[],[]
        q=vol=forced=0.; maxerr=0.; maxgain=0.
        first_equity=env.equity(); sum_gain=np.zeros_like(first_equity); sum_pay=np.zeros_like(first_equity)
        for t in range(h):
            states.append(state(env))
            px=self.rng.normal(env.cfg["price_mean"],env.cfg["price_variance"]**.5,env.n)
            reward,end,f=env.step(policy,px)
            rewards.append(reward);ends.append(end)
            sum_gain+=f["gain"];sum_pay+=f["payout"]
            maxgain=max(maxgain,float(abs(sum_gain-sum_pay-f["equity_close"]+first_equity).max()))
            cut=(env.age>=128)&~end[:,0]; reset=cut|end[:,0];bounds_.append(reset)
            if cut.any(): trunc.append((t,cut,state(env)[cut]))
            if reset.any():
                env.reset(reset); first_equity[reset]=env.equity()[reset];sum_gain[reset]=0;sum_pay[reset]=0
            q+=f["produced"][:,layout.core].sum();vol+=f["voluntary"].sum();forced+=f["forced"].sum()
            maxerr=max(maxerr,f["accounting_error"])
        if maxgain>=1e-6: raise ArithmeticError(f"Non-telescoping equity {maxgain}")
        def tensor(x): return torch.as_tensor(np.asarray(x),device=dev)
        states=tensor(states); scales=np.r_[p["reward_scales"][0]*cfg["copies"],np.repeat(p["reward_scales"][1:],layout.copies)]
        reward=tensor((np.asarray(rewards)/scales).astype(np.float32)); batch=h*env.n
        with torch.no_grad():
            value=self.critic(states)
            nval=torch.cat((value[1:],self.critic(tensor(state(env)))[None]),0)
            for t,rows,rstate in trunc: nval[t,rows]=self.critic(tensor(rstate))
            adv=advantages_for_rollout(reward,value,nval,tensor(ends),tensor(bounds_),p["discount"],p["gae_lambda"])
            target=(value+adv).reshape(batch,layout.roles)
        data={s:tuple(torch.cat(xs,dim=1).to(dev) for xs in zip(*tape[s])) for s in PHASES}
        del tape,policy
        old=sum_roles({s:z[3] for s,z in data.items()},layout)
        acted=(sum_roles({s:z[1].any(-1).float() for s,z in data.items()},layout)>0).float()
        adv=adv.reshape(batch,layout.roles); count=acted.sum(0).clamp_min(1)
        mean=(adv*acted).sum(0)/count; sigma=(((adv-mean).square()*acted).sum(0)/count).sqrt()
        adv=(adv-mean)/(sigma+1e-6);states=states.reshape(batch,-1)
        registered=torch.tensor(np.r_[True,registered_at_open],device=dev)
        for _ in range(p["epochs"]):
            for idx in torch.randperm(batch,device=dev).split(batch//p["minibatches"]):
                logs={}
                for s,(obs,mask,action,_) in data.items():
                    _,logs[s]=self.actor.action(s,obs[:,idx],mask[:,idx],saved=action[:,idx])
                ratio=(sum_roles(logs,layout)-old[idx]).clamp(-15,15).exp()
                clipped=ratio.clamp(1-p["clip_ratio"],1+p["clip_ratio"])
                g=torch.minimum(ratio*adv[idx],clipped*adv[idx])*acted[idx]
                aloss=-(g.sum(0)/acted[idx].sum(0).clamp_min(1))[registered].mean()
                vloss=F.smooth_l1_loss(self.critic(states[idx])[:,registered],target[idx][:,registered])
                self.ao.zero_grad(set_to_none=True); self.co.zero_grad(set_to_none=True)
                (aloss+vloss).backward()
                for net in (self.actor,self.critic):
                    nn.utils.clip_grad_norm_(net.parameters(),p["grad_norm"],error_if_nonfinite=True)
                self.ao.step();self.co.step()
        if self.roll_actor is not self.actor: self.roll_actor.load_state_dict(self.actor.state_dict())
        self.updates+=1
        return dict(update=self.updates,q=float(q/batch),vol=int(vol),forced=int(forced),
                    ledger_error=float(maxerr),equity_error=float(maxgain))
