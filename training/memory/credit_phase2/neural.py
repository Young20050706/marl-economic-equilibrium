"""Batch several independent runs on CUDA. No shared parameters or gradients across runs."""
import math,time,sys
import torch
import torch.nn.functional as fn
from .game import *
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
B=3072
L2=math.log(2*math.pi)/2

def initialize(credit,sd,mappo,seed):
    g=torch.Generator().manual_seed(seed)
    dim=4 if credit else 2
    def net(firms,widths,actor):
        out=[]
        for j,(a,b) in enumerate(zip(widths,widths[1:])):
            w=torch.empty(firms,a,b)
            gain=.02 if actor and j==len(widths)-2 else (math.sqrt(2) if actor else 1.)
            for m in w: torch.nn.init.orthogonal_(m,gain=gain,generator=g)
            out.extend([w,torch.zeros(firms,1,b)])
        return out
    params=net(2,[dim,64,64,1+int(credit)],True)
    params.append(torch.full((2,1,1+int(credit)),math.log(sd)))
    if credit:params.extend([torch.zeros(2,64,1),torch.zeros(2,1,1)])
    if mappo:params.extend(net(1,[dim,64,64,2],False))
    return params

class Optim:
    def __init__(self,par,lrs):
        self.par=par;self.lr=lrs
        self.m=[torch.zeros_like(p) for p in par]
        self.v=[torch.zeros_like(p) for p in par]
        self.count=torch.zeros((),device=par[0].device)
    @torch.no_grad()
    def step(self):
        self.count.add_(1.)
        b1=1-.9**self.count;b2=(1-.999**self.count).sqrt()
        norm=sum((p.grad**2).sum((1,2,3),keepdim=True) for p in self.par).sqrt()
        scale=(.7/(norm+1e-6)).clamp_max(1)
        for p,m,v,lr in zip(self.par,self.m,self.v,self.lr):
            g=p.grad*scale
            m.lerp_(g,.1);v.mul_(.999).addcmul_(g,g,value=.001)
            p.add_((-lr/b1)*m/(v.sqrt()/b2+1e-5))

def linear(x,w,b):
    return torch.baddbmm(b.flatten(0,1),x.flatten(0,1),w.flatten(0,1)).view(*x.shape[:3],-1)

class Batch:
    def __init__(self,jobs,device='cuda'):
        stage,a,v,_,_=jobs[0]
        assert all(tuple(j[:3])==(stage,a,v) for j in jobs)
        self.dev=device;self.jobs=jobs;self.k=k=len(jobs)
        self.static=v=='static';self.credit=stage!='closed';self.ppo=a=='mappo'
        self.dim=4 if self.credit else 2
        self.h=32 if self.ppo else 256
        self.n=B//self.h
        params=[configs(a,v)[j[3]] for j in jobs]
        rates=torch.tensor(params,device=device).view(k,1,1,1,3)
        initial=[initialize(self.credit,cfg[1],self.ppo,j[-1]) for cfg,j in zip(params,jobs)]
        self.par=[torch.stack(x).to(device).requires_grad_() for x in zip(*initial)]
        self.actor=self.par[:9 if self.credit else 7]
        self.ao=Optim(self.actor,[rates[...,0]]*7+([rates[...,0]*rates[...,2]]*2 if self.credit else []))
        if self.ppo:
            self.critic=self.par[-6:]
            self.co=Optim(self.critic,[.0005]*6)
        self.gen=[torch.Generator(device=device).manual_seed(100000+j[-1]) for j in jobs]
        self.history=torch.stack([torch.rand((self.n,self.dim),generator=g,device=device) for g in self.gen])
        if self.credit:self.history[:,:,2:]=(self.history[:,:,2:]<.5).float()
        self.null=torch.full((k,1,self.dim),.5,device=device)
        self.dw=G**torch.arange(self.h,device=device,dtype=torch.float)
        self.dw=(self.dw/self.dw.mean()).view(1,self.h,1,1)
        self.noise=torch.empty(k,self.h,self.n,2,2,device=device)
        self.begin=torch.empty_like(self.history)
        self.shuffle=torch.empty(k,3,B,dtype=torch.int64,device=device)
        self.diag=torch.zeros(k,6,device=device)
        self.graph=None
    def actor_eval(self,s):
        p=self.actor
        x=(2*s-1).unsqueeze(1).expand(-1,2,-1,-1)
        x=linear(x,p[0],p[1]).tanh()
        x=linear(x,p[2],p[3]).tanh()
        means=linear(x,p[4],p[5]).sigmoid()
        ls=p[6].clamp(-5.8,-.15)
        if self.credit:return means,ls,linear(x,p[7],p[8]).squeeze(-1)
        return means,ls,None
    def value(self,s):
        x=s.unsqueeze(1)
        for i in (0,2,4):
            x=linear(x,self.critic[i],self.critic[i+1])
            if i!=4:x=x.tanh()
        return x[:,0]
    def choose(self,par,d):
        mu,ls,h=par
        if self.credit:
            loc=torch.where(d,mu[...,1],mu[...,0]);logs=torch.where(d,ls[...,1],ls[...,0])
        else:loc=mu[...,0];logs=ls[...,0]
        return loc,logs
    def sample(self,s,eps):
        par=self.actor_eval(s)
        e=eps.transpose(1,2)
        d=(e[...,1]<par[2].sigmoid()) if self.credit else None
        loc,logs=self.choose(par,d)
        p=(loc+logs.exp()*e[...,0]).clamp(0.,1.).transpose(1,2)
        return torch.cat([p,d.transpose(1,2).float()],2) if self.credit else p
    def logp(self,s,a):
        par=self.actor_eval(s)
        p=a[:,:,:2].transpose(1,2)
        d=(a[:,:,2:].transpose(1,2)>.5) if self.credit else None
        loc,ls=self.choose(par,d);sd=ls.exp()
        z=(p-loc)/sd
        interior=-.5*z.square()-ls-L2
        tail=torch.special.log_ndtr(torch.where(p<=0,-loc,loc-1.)/sd)
        lp=torch.where((p<=0)|(p>=1),tail,interior)
        if self.credit:lp=lp-fn.softplus(torch.where(d,-par[2],par[2]))
        return lp.transpose(1,2)
    @torch.no_grad()
    def rollout(self):
        if self.static:
            states=self.null
            a=self.sample(states,self.noise.flatten(1,2))
        else:
            s=self.history if self.ppo else self.begin
            seq=[]
            for e in self.noise.unbind(1):
                s=self.sample(s,e); seq.append(s)
            a=torch.cat(seq,dim=1)
            states=torch.cat([self.history if self.ppo else self.begin,a[:,:-self.n]],dim=1)
            self.history.copy_(s)
        p=1.4+.7*a[:,:,:2]
        u=((2.1-p)/MU).exp()
        rewards=.8*(p-1)*u/(1+u.sum(2,keepdim=True))
        if self.credit:
            d=a[:,:,2:];v=d*u
            rewards=rewards+.2*(G*p-1)*v/(1+v.sum(2,keepdim=True))-F*d
        else:d=torch.zeros_like(p)
        self.diag.copy_(torch.cat([rewards.mean(1),p.mean(1),d.mean(1)],1))
        if not self.ppo:
            if self.static:
                adv=(rewards-rewards.mean(1,keepdim=True))*B/(B-1)
            else:
                r=rewards.view(self.k,self.h,self.n,2)
                rs=[];acc=0.
                for q in reversed(r.unbind(1)):
                    acc=q+G*acc;rs.append(acc)
                val=torch.stack(rs[::-1],1)
                adv=((val-val.mean(2,keepdim=True))*self.n/(self.n-1)*self.dw).flatten(1,2)
            return states,a,adv,None,None
        old=self.logp(states,a)
        val=self.value(states)
        if self.static:adv=rewards-val;targets=rewards
        else:
            nxt=torch.cat([val[:,self.n:],self.value(self.history)],1)
            diff=(rewards+G*nxt-val).view(self.k,self.h,self.n,2)
            acc=0.;out=[]
            for q in reversed(diff.unbind(1)):
                acc=q+G*.95*acc;out.append(acc)
            adv=torch.cat(out[::-1],1);targets=val+adv
        adv=(adv-adv.mean(1,keepdim=True))/(adv.std(1,unbiased=False,keepdim=True)+1e-6)
        return states,a,adv,old,targets
    def step(self):
        s,a,adv,old,target=self.rollout()
        if not self.ppo:
            for p in self.par:p.grad=None
            loss=-(self.logp(s,a)*adv).mean((1,2)).sum()
            loss.backward();self.ao.step()
        else:
            for order in self.shuffle.unbind(1):
                for ids in order.chunk(4,1):
                    def pick(x):return torch.gather(x,1,ids[:,:,None].expand(-1,-1,x.shape[2]))
                    data=s if self.static else pick(s)
                    prob=self.logp(data,pick(a))
                    ratio=(prob-pick(old)).clamp(-15,15).exp()
                    ad=pick(adv)
                    loss=-torch.minimum(ratio*ad,ratio.clamp(.85,1.15)*ad).mean((1,2))
                    tv=pick(target);pred=self.value(data).expand_as(tv)
                    vl=fn.smooth_l1_loss(pred,tv,reduction='none').mean((1,2))
                    for p in self.par:p.grad=None
                    (loss+vl).sum().backward()
                    self.ao.step();self.co.step()
    def inputs(self,count):
        # Each generator belongs to one seed. Block size is fixed, including the last block.
        noise=[];beg=[];shuf=[]
        for g in self.gen:
            noise.append(torch.stack([torch.randn((count,self.h,self.n,2),device=self.dev,generator=g),
                                      torch.rand((count,self.h,self.n,2),device=self.dev,generator=g)],-1))
            if not self.ppo and not self.static:
                b=torch.rand((count,self.n,self.dim),device=self.dev,generator=g)
                if self.credit:b[:,:,2:]=(b[:,:,2:]<.5).float()
                beg.append(b)
            if self.ppo:shuf.append(torch.rand((count,3,B),device=self.dev,generator=g).argsort(-1))
        return torch.stack(noise,1),torch.stack(beg,1) if beg else None,torch.stack(shuf,1) if shuf else None
    def execute(self,updates=2500,use_graph=True,progress=None):
        if self.dev=='cpu':use_graph=False
        # Warm-up steps are actual training steps. Capturing records kernels, replay executes them.
        curve=[];tail=[]
        for lo in range(0,updates,20):
            noise,begin,order=self.inputs(20)
            for j in range(min(20,updates-lo)):
                t=lo+j+1
                self.noise.copy_(noise[j])
                if begin is not None:self.begin.copy_(begin[j])
                if order is not None:self.shuffle.copy_(order[j])
                if use_graph and t==4:
                    self.graph=torch.cuda.CUDAGraph()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
                        self.step()
                if self.graph is not None:self.graph.replay()
                else:self.step()
                if t==1 or t%25==0 or t==updates:curve.append(self.diag.clone())
                if updates-t<34:tail.append([p.detach().clone() for p in self.actor])
            if progress and ((lo+20)%500==0 or lo==0):
                if use_graph:torch.cuda.synchronize()
                progress(min(lo+20,updates))
        if use_graph:torch.cuda.synchronize()
        assert self.ao.count.item()==updates*(12 if self.ppo else 1)
        if self.ppo:assert self.co.count.item()==12*updates
        snaps=[torch.stack(t,1).cpu().numpy() for t in zip(*tail)]
        traj=torch.stack(curve,1).cpu().numpy()
        assert all(np.isfinite(q).all() for q in snaps+[traj])
        return [dict(**{'w'+str(i):p[k] for i,p in enumerate(snaps)},curve=traj[k],periods=updates*B,job=np.array(job,dtype='U24')) for k,job in enumerate(self.jobs)]

def runbatch(jobs,updates=2500,graph=True,progress=None):
    with torch.cuda.stream(torch.cuda.Stream()):
        batch=Batch(jobs)
        return batch.execute(updates,graph,progress)
if __name__=='__main__':
    import argparse,psutil
    parser=argparse.ArgumentParser()
    parser.add_argument('--size',type=int,default=12);parser.add_argument('--updates',type=int,default=60)
    args=parser.parse_args()
    for alg in ('reinforce','mappo'):
        for v in ('static','repeated'):
            js=jobs(alg,v)[:args.size]
            t=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            data=runbatch(js,args.updates)
            elapsed=time.monotonic()-t
            free,total=torch.cuda.mem_get_info()
            print(alg,v,len(js),args.updates,elapsed,'peak allocated + free GiB',torch.cuda.max_memory_allocated()/2**30,free/2**30,'RAM',psutil.virtual_memory().available/2**30, 'diag',data[0]['curve'][-1],flush=True)
            for j,d in zip(js[:2],data[:2]):save(ROOT/'smoke'/f'{alg}-{v}-{j[-1]}.npz',**d)
            if args.size<16:
                q=runbatch(js,6,graph=False);r=runbatch(js,6)
                for h,k in zip(q,r):
                    for name in h:
                        if name.startswith('w'):np.testing.assert_allclose(h[name],k[name],rtol=1.e-5,atol=1.e-6)
                print('capture vs eager passed')
