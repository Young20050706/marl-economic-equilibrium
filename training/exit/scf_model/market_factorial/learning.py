"""Independent role parameters, censored actions and matched per-role PPO."""
import math
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from firm_exit.learner import advantages_for_rollout
from market_factorial.model import STAGES, WIDTH, CATS, Decision, state
from market_factorial.economy import Market, OUT

INIT=OUT/"common_init.pt"


class Linear(nn.Module):
    def __init__(self,roles,din,dout,gain):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(roles,din,dout))
        self.bias=nn.Parameter(torch.zeros(roles,1,dout))
        for m in self.weight: nn.init.orthogonal_(m,gain)

    def forward(self,x,roles=slice(None)):
        return torch.bmm(x,self.weight[roles])+self.bias[roles]


def bounds(stage):
    flag=np.zeros((len(STAGES[stage]),1,WIDTH[stage]),bool)
    if stage=="core": flag[:,:,::5]=True
    if stage=="middle": flag[:,:,[4,9]]=True
    if stage=="operations": flag[2:,:,1]=True
    return flag


def initial_bias(stage):
    a=np.zeros((len(STAGES[stage]),1,WIDTH[stage]),np.float32)
    if stage=="bank": a[0,0,:8]=np.repeat([1,.45,.45,.6],2); a[0,0,8:]=.375
    if stage=="core": a[:]=np.tile([1.,.5,.5,.12,.15],4)
    if stage=="middle": a[:,:,:4]=.97; a[:,:,4:]=np.tile([1.,.5,.5,.12,.15],2)
    if stage=="source": a.fill(.97)
    if stage=="operations":
        a[:,:,0]=.15; a[:,:,1]=1.; a[:2,:,1]=.5
    if stage=="dividends": a.fill(.8)
    if stage=="exit": a.fill(math.log(.1/.9))
    return a


class Actor(nn.Module):
    def __init__(self,dim,nterms=3,h=64):
        super().__init__()
        self.first=Linear(9,dim,h,math.sqrt(2)); self.second=Linear(9,h,h,math.sqrt(2))
        self.head=nn.ModuleDict(); self.location=nn.ParameterDict(); self.std_log=nn.ParameterDict()
        self.nt=nterms
        for s,ids in STAGES.items():
            w=WIDTH[s]; nc=CATS.get(s,0)
            self.head[s]=Linear(len(ids),h,w+nterms*nc,.015)
            self.location[s]=nn.Parameter(torch.from_numpy(initial_bias(s)))
            if s!="exit": self.std_log[s]=nn.Parameter(torch.full((len(ids),1,w),math.log(.12)))
            else: nn.init.zeros_(self.head[s].weight)
            self.register_buffer("positive_"+s,torch.from_numpy(bounds(s)))
        self.register_buffer("term_prior",torch.tensor([.7,0.,-.2]))

    def parameters_at(self,s,obs):
        ids=STAGES[s]; roles=slice(ids[0],ids[-1]+1)
        x=self.second(self.first(obs,roles).tanh(),roles).tanh()
        y=self.head[s](x); w=WIDTH[s]
        loc=y[:,:,:w]+self.location[s]
        if s=="exit": return loc,None,None
        std=self.std_log[s].clamp(-2.8,-.15).exp()
        terms=(y[:,:,w:].reshape(*obs.shape[:2],CATS[s],self.nt)+self.term_prior) if s in CATS else None
        return loc,std,terms

    def action(self,s,obs,mask,saved=None):
        loc,std,logits=self.parameters_at(s,obs)
        if s=="exit":
            chosen=(torch.rand_like(loc)<loc.sigmoid()) if saved is None else saved.bool()
            chosen=chosen&mask
            return chosen.float(),(F.logsigmoid(torch.where(chosen,loc,-loc))*mask).sum(-1)
        w=WIDTH[s]; positive=getattr(self,"positive_"+s)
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
            begin=0 if s=="core" else 4
            for k in range(CATS[s]):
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

    @torch.no_grad()
    def tie_initial_twins(self):
        def pair_rows(param,first):
            for j in range(first,param.shape[0],2):
                mean=(param[j]+param[j+1])*.5
                param[j].copy_(mean); param[j+1].copy_(mean)
        for module in (self.first,self.second):
            pair_rows(module.weight,1); pair_rows(module.bias,1)
        for s,ids in STAGES.items():
            head=self.head[s]
            if s!="bank":
                for p in (head.weight,head.bias,self.location[s]): pair_rows(p,0)
                if s!="exit": pair_rows(self.std_log[s],0)
            if s=="bank": pairs=[(j,j+1) for j in range(0,16,2)]
            elif s=="core": pairs=[(j+k,j+5+k) for j in (0,10) for k in range(5)]
            elif s=="middle": pairs=[(0,2),(1,3)]+[(4+k,9+k) for k in range(5)]
            elif s=="source": pairs=[(j+k,j+2+k) for j in (0,4) for k in range(2)]
            else: pairs=[]
            outpairs=list(pairs)
            if s in CATS:
                for j in range(0,CATS[s],2):
                    for k in range(self.nt):
                        off=WIDTH[s]+j*self.nt+k; outpairs.append((off,off+self.nt))
            for p,match in ((head.weight,outpairs),(head.bias,outpairs),(self.location[s],pairs)):
                for i,j in match:
                    avg=(p[...,i]+p[...,j])*.5; p[...,i].copy_(avg);p[...,j].copy_(avg)
            if s!="exit":
                for i,j in pairs:
                    p=self.std_log[s];avg=(p[...,i]+p[...,j])*.5;p[...,i].copy_(avg);p[...,j].copy_(avg)


class Policy:
    needs_obs=True
    def __init__(self,actor,device="cpu",tape=None):
        self.actor,self.device,self.tape=actor,device,tape

    @torch.no_grad()
    def act(self,s,m,ids,obs,mask):
        x=torch.as_tensor(obs,device=self.device); valid=torch.as_tensor(mask,device=self.device)
        a,lp=self.actor.action(s,x,valid)
        if self.tape is not None: self.tape[s].append((x,valid,a,lp))
        a=a.cpu().numpy()
        return a[:,:,:WIDTH[s]].astype(np.float64),a[:,:,WIDTH[s]:].astype(int)


class Critic(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,9))
        for l in self.net:
            if isinstance(l,nn.Linear): nn.init.orthogonal_(l.weight); nn.init.zeros_(l.bias)

    def forward(self,x): return self.net(x)


def models(cfg):
    from market_factorial.model import encode_static
    sample=Market(cfg,1)
    return Actor(encode_static(sample).shape[-1]+32+3+8+1+len(STAGES)),Critic(state(sample).shape[-1])


def summed(values):
    out=values["operations"].new_zeros((values["operations"].shape[1],9))
    for s,ids in STAGES.items(): out[:,ids[0]:ids[-1]+1]+=values[s].T
    return out


class Trainer:
    def __init__(self,cfg,seed,device="cpu"):
        self.cfg,self.device,self.seed=cfg,device,seed
        torch.set_num_threads(1); torch.manual_seed(seed)
        self.env=Market(cfg,cfg["training"]["parallel_markets"])
        self.actor,self.critic=models(cfg)
        init=torch.load(INIT,map_location="cpu",weights_only=True)
        self.actor.load_state_dict(init["actor"]); self.critic.load_state_dict(init["critic"])
        self.roll_actor=copy.deepcopy(self.actor) if device.startswith("cuda") else self.actor
        self.actor.to(device); self.critic.to(device)
        p=cfg["training"]
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=p["actor_lr"],eps=1e-5)
        self.co=torch.optim.Adam(self.critic.parameters(),lr=p["critic_lr"],eps=1e-5)
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,1729]))
        self.updates=0

    def update(self):
        env=self.env; cfg=self.cfg; p=cfg["training"]; dev=self.device; h=p["rollout_periods"]
        tape={s:[] for s in STAGES}; policy=Policy(self.roll_actor,"cpu",tape)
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
            q+=f["produced"][:,:2].sum();vol+=f["voluntary"].sum();forced+=f["forced"].sum()
            maxerr=max(maxerr,f["accounting_error"])
        if maxgain>=1e-6: raise ArithmeticError(f"Non-telescoping equity {maxgain}")
        def tensor(x): return torch.as_tensor(np.asarray(x),device=dev)
        states=tensor(states); scales=np.r_[p["reward_scales"][0]*cfg["copies"],np.repeat(p["reward_scales"][1:],2)]
        reward=tensor((np.asarray(rewards)/scales).astype(np.float32)); batch=h*env.n
        with torch.no_grad():
            value=self.critic(states)
            nval=torch.cat((value[1:],self.critic(tensor(state(env)))[None]),0)
            for t,rows,rstate in trunc: nval[t,rows]=self.critic(tensor(rstate))
            adv=advantages_for_rollout(reward,value,nval,tensor(ends),tensor(bounds_),p["discount"],p["gae_lambda"])
            target=(value+adv).reshape(batch,9)
        data={s:tuple(torch.cat(xs,dim=1).to(dev) for xs in zip(*tape[s])) for s in STAGES}
        del tape,policy
        old=summed({s:z[3] for s,z in data.items()})
        acted=(summed({s:z[1].any(-1).float() for s,z in data.items()})>0).float()
        adv=adv.reshape(batch,9); count=acted.sum(0).clamp_min(1)
        mean=(adv*acted).sum(0)/count; sigma=(((adv-mean).square()*acted).sum(0)/count).sqrt()
        adv=(adv-mean)/(sigma+1e-6);states=states.reshape(batch,-1)
        registered=torch.tensor(np.r_[True,env.present],device=dev)
        for _ in range(p["epochs"]):
            for idx in torch.randperm(batch,device=dev).split(batch//p["minibatches"]):
                logs={}
                for s,(obs,mask,action,_) in data.items():
                    _,logs[s]=self.actor.action(s,obs[:,idx],mask[:,idx],saved=action[:,idx])
                ratio=(summed(logs)-old[idx]).clamp(-15,15).exp()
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

    def weights(self):
        return dict(cfg=self.cfg,seed=self.seed,update=self.updates,actor=self.actor.state_dict(),critic=self.critic.state_dict())

    def checkpoint(self):
        fields=("cash","fixed","stock","ledger","principal","old_rate","estate_p","estate_i","estate_trade","trading",
                "resolved","history","credit_history","prices","prior","age")
        return dict(weights=self.weights(),aopt=self.ao.state_dict(),copt=self.co.state_dict(),
                    rng=self.rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.startswith("cuda") else None,
                    env={k:getattr(self.env,k) for k in fields})

    def restore(self,s):
        w=s["weights"]
        if w["cfg"]!=self.cfg or w["seed"]!=self.seed: raise ValueError("Incompatible checkpoint")
        self.actor.load_state_dict(w["actor"]);self.critic.load_state_dict(w["critic"])
        if self.roll_actor is not self.actor: self.roll_actor.load_state_dict(w["actor"])
        self.ao.load_state_dict(s["aopt"]);self.co.load_state_dict(s["copt"])
        self.rng.bit_generator.state=s["rng"]; torch.set_rng_state(s["torch_rng"].cpu())
        if s["cuda_rng"] is not None:torch.cuda.set_rng_state(s["cuda_rng"].cpu(),self.device)
        for k,v in s["env"].items():getattr(self.env,k)[:]=v
        self.updates=w["update"]
