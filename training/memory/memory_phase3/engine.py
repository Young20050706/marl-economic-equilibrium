"""Independent batched policies. Window state is always oldest first.
The recurrent path uses PyTorch's fused single-cell ops and a batched gradient
matrix product across time. Inputs and segment-boundary states are detached.
"""
from .design import *
import torch
from torch.nn import functional as fn
from credit_phase2.neural import Optim,linear,B,L2
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')

def cell(ig,hg,c):
    if ig.is_cuda:
        h,cy,work=torch.ops.aten._thnn_fused_lstm_cell(ig.flatten(0,1),hg.flatten(0,1),c.flatten(0,1))
        return h.view_as(c),cy.view_as(c),work
    i,f,g,o=(ig+hg).chunk(4,-1)
    cy=c*f.sigmoid()+i.sigmoid()*g.tanh()
    return o.sigmoid()*cy.tanh(),cy,None

class Sequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,h,c):
        hh=[h];cc=[c];tmp=[]
        for ig in x.unbind(0):
            h,c,buf=cell(ig,torch.bmm(h,w),c)
            hh.append(h);cc.append(c);tmp.append(buf)
        ctx.hh=hh;ctx.cc=cc;ctx.tmp=tmp;ctx.w=w
        return torch.stack(hh[1:],1).flatten(1,2)
    @staticmethod
    def backward(ctx,grad):
        w=ctx.w;hh=ctx.hh;cc=ctx.cc;back=[]
        dh=None;dc=None
        for t,g in reversed(list(enumerate(grad.view(len(w),len(hh)-1,-1,32).unbind(1)))):
            v=g if dh is None else dh+g
            u,dc,_=torch.ops.aten._thnn_fused_lstm_cell_backward_impl(v.flatten(0,1),dc,cc[t].flatten(0,1),cc[t+1].flatten(0,1),ctx.tmp[t],False)
            u=u.view(len(w),-1,128)
            back.append(u)
            if t:dh=torch.bmm(u,w.transpose(1,2))
        dz=torch.stack(back[::-1],0)
        dw=torch.bmm(torch.cat(hh[:-1],1).transpose(1,2),dz.transpose(0,1).reshape(len(w),-1,128))
        return dz,dw,None,None

def lstm_seq(x,par,mem,t):
    w,b,v,bb=par[:4]
    h,c=mem
    m,f,n,_=h.shape
    proj=linear(x,w,b+bb).reshape(m*f,t,n,128).transpose(0,1)
    vf=v.flatten(0,1);hx=h.flatten(0,1);cx=c.flatten(0,1)
    if x.is_cuda and torch.is_grad_enabled():
        y=Sequence.apply(proj,vf,hx,cx)
    else:
        ys=[]
        for z in proj.unbind(0):
            hx,cx,_=cell(z,torch.bmm(hx,vf),cx)
            ys.append(hx)
        y=torch.cat(ys,1)
    return y.reshape(m,f,n*t,32)
def recurrent_step(x,par,mem):
    w,b,v,bb=par[:4]
    h,c=mem
    z=linear(x,w,b+bb)
    y,cy,_=cell(z.flatten(0,1),torch.bmm(h.flatten(0,1),v.flatten(0,1)),c.flatten(0,1))
    return y.view_as(h),cy.view_as(c)
def inp(x,f):
    return (x*2-1).unsqueeze(1).expand(-1,f,-1,-1)
def hidden(x,par,mem=None,t=1,one=False):
    y=inp(x,par[0].shape[1])
    if mem is None:
        y=torch.tanh(linear(y,par[0],par[1]))
        return torch.tanh(linear(y,par[2],par[3])),None
    if one:
        hs=recurrent_step(y,par,mem)
        return hs[0],hs
    return lstm_seq(y,par,mem,t),None
def head(y,par):
    mu=linear(y,par[4],par[5]).sigmoid()
    return mu,par[6].clamp(-5.8,-.15),linear(y,par[7],par[8]).squeeze(-1) if len(par)==9 else None
def dist(x,par,mem=None,t=1,one=False):
    y,hs=hidden(x,par,mem,t,one)
    return head(y,par),hs
def choose(params,d):
    mu,ls,z=params
    if z is None:return mu[...,0],ls[...,0]
    return torch.where(d,mu[...,1],mu[...,0]),torch.where(d,ls[...,1],ls[...,0])
def sample(params,eps):
    eps=eps.transpose(1,2)
    z=params[2]
    d=eps[...,1]<z.sigmoid() if z is not None else None
    mu,ls=choose(params,d)
    p=(mu+ls.exp()*eps[...,0]).clamp(0,1)
    return (p if d is None else torch.cat((p,d.float()),1)).transpose(1,2)
def logp(par,actions):
    gate=par[2];nf=par[0].size(1)
    p=actions[:,:,:nf].transpose(1,2)
    d=actions[:,:,nf:].transpose(1,2)>.5 if gate is not None else None
    mu,ls=choose(par,d);sd=ls.exp()
    a=-.5*((p-mu)/sd).square()-ls-L2
    tail=torch.special.log_ndtr(torch.where(p<=0,-mu,mu-1)/sd)
    lp=torch.where((p<=0)|(p>=1),tail,a)
    if gate is not None:lp=lp-fn.softplus(torch.where(d,-gate,gate))
    return lp.transpose(1,2)
def init_net(credit,k,gen,firms,sd,actor=True):
    dim=(4 if credit else 2)*max(1,k);wid=64 if k else 32
    def wt(a,b,gain):
        p=torch.empty(firms,a,b)
        for u in p:torch.nn.init.orthogonal_(u,gain=gain,generator=gen)
        return p
    def bias(n):return torch.zeros(firms,1,n)
    if k:
        gain=math.sqrt(2) if actor else 1.
        par=[wt(dim,64,gain),bias(64),wt(64,64,gain),bias(64)]
    else:
        par=[wt(dim,128,1.),bias(128),wt(32,128,1.),bias(128)]
        par[1][:,:,32:64]=1.
    n=1+int(credit) if actor else firms
    par.extend([wt(wid,n,.02 if actor else 1.),bias(n)])
    if actor:
        par.append(torch.full((firms,1,n),math.log(sd)))
        if credit:par.extend([torch.zeros(firms,wid,1),bias(1)])
    return par

def zero(par,n):
    m,f=par[0].shape[:2]
    return tuple(par[0].new_zeros(m,f,n,32) for _ in range(2))
def burn(x,par):
    mem=zero(par,x.shape[1])
    for step in x.unbind(2):
        mem=recurrent_step(inp(step,par[0].size(1)),par,mem)
    return mem
def draw_public(n,credit,g,device):
    x=torch.rand((*n,8,4 if credit else 2),device=device,generator=g)
    if credit:x[...,2:]=(x[...,2:]<.5).float()
    return x
def reward(a):
    p=1.4+.7*a[...,:2];u=((2.1-p)/MU).exp()
    cash=(p-1)*u/(1+u.sum(-1,keepdim=True))
    if a.shape[-1]==2:return cash
    d=a[...,2:];v=d*u
    return .8*cash+.2*(G*p-1)*v/(1+v.sum(-1,keepdim=True))-F*d

def pack_models(data,device='cuda',sides=None,tail=-1):
    out=[]
    for j in range(9 if 'w7' in data[0] else 7):
        vals=[row['w'+str(j)][tail] for row in data]
        if sides is not None:vals=[p[s:s+1] for p,s in zip(vals,sides)]
        out.append(torch.as_tensor(np.stack(vals),device=device))
    return out
def copy_mem(target,new):
    if target is not None:
        for t,v in zip(target,new):t.copy_(v)
def freeze_mem(mem):return None if mem is None else tuple(y.clone() for y in mem)
def as_actions(p,q,credit,i):
    a,b=(p,q) if i==0 else (q,p)
    if credit:return torch.stack((a[:,:,0],b[:,:,0],a[:,:,1],b[:,:,1]),2)
    return torch.cat((a,b),2)

class Learner:
    """All runs in a batch share architecture only. For responses j extends by (firm,start)."""
    def __init__(self,jobs,frozen=None,device='cuda'):
        self.dev=device;self.jobs=jobs;self.count=m=len(jobs)
        self.br=frozen is not None
        stage,market,alg,k=jobs[0][:4]
        assert all(j[1:4]==jobs[0][1:4] for j in jobs)
        self.k=0 if self.br else k
        self.other_k=k;self.ppo=self.br or alg=='mappo';self.credit=market=='credit'
        self.d=4 if self.credit else 2
        self.f=1 if self.br else 2
        self.h=32 if self.ppo else 256;self.n=B//self.h
        self.span=max(1,k)
        self.side=jobs[0][6] if self.br else None
        if self.br:
            assert all(j[6]==self.side for j in jobs)
            self.rival=pack_models(frozen,device,[1-self.side]*m)
        settings=[(.0003,.12,1.) if self.br else grid(j[1],alg)[j[4]] for j in jobs]
        seeds=[j[5]+(200000+100000*j[6]+20000*j[7] if self.br else 0) for j in jobs]
        init=[]
        for seed,params in zip(seeds,settings):
            g=torch.Generator().manual_seed(seed)
            z=init_net(self.credit,self.k,g,self.f,params[1])
            if self.ppo:
                # Centralized value network has one trunk and one value per learner.
                val=init_net(self.credit,self.k,g,1,0.,False)
                if self.f==2:
                    val[4]=torch.nn.init.orthogonal_(torch.empty(val[4].size(1),2),generator=g).unsqueeze(0)
                    val[5]=torch.zeros(1,1,2)
                z.extend(val)
            init.append(z)
        self.par=[torch.stack(q).to(device).requires_grad_() for q in zip(*init)]
        self.actor=self.par[:9 if self.credit else 7]
        lr=torch.tensor(settings,device=device).view(m,1,1,1,3)
        self.ao=Optim(self.actor,[lr[...,0]]*7+[lr[...,0]*lr[...,2]]*2)
        if self.ppo:
            self.v=self.par[-6:];self.vo=Optim(self.v,[.0005]*6)
        self.gen=[torch.Generator(device=device).manual_seed(1000000+s) for s in seeds]
        self.begin=torch.stack([draw_public((self.n,),self.credit,g,device) for g in self.gen])
        self.noise=torch.empty(m,self.h,self.n,2,2,device=device)
        self.shuffle=torch.empty(m,3,self.n,dtype=torch.int64,device=device)
        self.diag=torch.zeros(m,6,device=device)
        self.history=self.begin[:,:,-self.span:].flatten(2).contiguous().clone()
        self.mem=self.vm=self.rm=None
        with torch.no_grad():
            if not self.k and self.ppo:
                self.mem=burn(self.begin[:,:,:-1],self.actor)
                self.vm=burn(self.begin[:,:,:-1],self.v)
            if self.br and not k:self.rm=burn(self.begin[:,:,:-1],self.rival)
        dw=G**torch.arange(self.h,device=device,dtype=torch.float)
        self.dw=(dw/dw.mean()).view(1,self.h,1,1)
        self.graph=None

    def value(self,x,mem,t,one=False):
        y,hs=hidden(x,self.v,mem,t,one)
        return linear(y,self.v[4],self.v[5])[:,0],hs

    @torch.no_grad()
    def rollout(self):
        if self.ppo:
            history=self.history;mem=freeze_mem(self.mem);vm=freeze_mem(self.vm)
        else:
            history=self.begin[:,:,-self.span:].flatten(2)
            mem=None if self.k else burn(self.begin[:,:,:-1],self.actor);vm=None
        prev=mem;rm=self.rm;states=[];acts=[];allacts=[]
        for e in self.noise.unbind(1):
            state=history if self.k else history[:,:,-self.d:]
            states.append(state)
            pr,mem=dist(state,self.actor,mem,one=True)
            if not self.br:
                act=sample(pr,e);market_a=act
            else:
                op,rm=dist(history,self.rival,rm,one=True)
                act=sample(pr,e[:,:,self.side:self.side+1])
                other=sample(op,e[:,:,1-self.side:2-self.side])
                market_a=as_actions(act,other,self.credit,self.side)
            history=market_a if self.span==1 else torch.cat([history[:,:,self.d:],market_a],2)
            acts.append(act);allacts.append(market_a)
        s=torch.cat(states,1);a=torch.cat(acts,1);both=torch.cat(allacts,1) if self.br else a
        rew=reward(both)
        self.diag[:,:2]=rew.mean(1)
        self.diag[:,2:2+self.d]=both.mean(1)
        if self.br:rew=rew[:,:,self.side:self.side+1]
        if not self.ppo:
            rs=[];acc=0.
            for q in reversed(rew.view(self.count,self.h,self.n,2).unbind(1)):
                acc=q+G*acc;rs.append(acc)
            v=torch.stack(rs[::-1],1)
            adv=((v-v.mean(2,keepdim=True))*self.n/(self.n-1)*self.dw).flatten(1,2)
            return s,a,adv,None,None,prev,None
        self.history.copy_(history)
        copy_mem(self.mem,mem);copy_mem(self.rm,rm)
        old=logp(dist(s,self.actor,prev,self.h)[0],a)
        end=history if self.k else history[:,:,-self.d:]
        if vm is None:
            val=self.value(s,None,self.h)[0]
            nxtval=self.value(end,None,1)[0]
        else:
            seq=torch.cat([s,end],1)
            y,_=hidden(seq,self.v,vm,self.h+1)
            val_all=linear(y,self.v[4],self.v[5])[:,0]
            val=val_all[:,:B];nxtval=val_all[:,B:]
            # Retain the cell as well as the hidden vector AFTER processing this segment.
            vv=vm
            for xx in s.split(self.n,1):vv=recurrent_step(inp(xx,1),self.v,vv)
            copy_mem(self.vm,vv)
        nxt=torch.cat((val[:,self.n:],nxtval),1)
        td=(rew+G*nxt-val).view(self.count,self.h,self.n,self.f)
        acc=0.;rs=[]
        for q in reversed(td.unbind(1)):
            acc=q+G*.95*acc;rs.append(acc)
        adv=torch.cat(rs[::-1],1);targets=val+adv
        adv=(adv-adv.mean(1,keepdim=True))/(adv.std(1,unbiased=False,keepdim=True)+1.e-6)
        return s,a,adv,old,targets,prev,vm

    def step(self):
        s,a,adv,old,target,mem,vm=self.rollout()
        if not self.ppo:
            for p in self.par:p.grad=None
            lp=logp(dist(s,self.actor,mem,self.h)[0],a)
            loss=-(lp*adv).mean((1,2)).sum()
            loss.backward();self.ao.step()
            return
        for order in self.shuffle.unbind(1):
            for ids in order.chunk(4,1):
                def pick(x):
                    z=x.view(self.count,self.h,self.n,-1)
                    return z.gather(2,ids[:,None,:,None].expand(-1,self.h,-1,z.shape[3])).flatten(1,2)
                def sub(h):
                    if h is None:return None
                    return tuple(q.gather(2,ids[:,None,:,None].expand(-1,q.shape[1],-1,32)) for q in h)
                obs=pick(s);action=pick(a);ad=pick(adv)
                if mem is None:
                    param=dist(obs,self.actor)[0]
                    pred=self.value(obs,None,self.h)[0]
                else:
                    # Combine actor and critic recurrences into a single batched sequence.
                    lstm=[torch.cat((self.actor[j],self.v[j]),1) for j in range(4)]
                    init=tuple(torch.cat(t,1) for t in zip(sub(mem),sub(vm)))
                    h=lstm_seq(inp(obs,self.f+1),lstm,init,self.h)
                    param=head(h[:,:self.f],self.actor)
                    pred=linear(h[:,self.f:],self.v[4],self.v[5])[:,0]
                ratio=(logp(param,action)-pick(old)).clamp(-15,15).exp()
                loss=-torch.minimum(ratio*ad,ratio.clamp(.85,1.15)*ad).mean((1,2))
                vl=fn.smooth_l1_loss(pred,pick(target),reduction='none').mean((1,2))
                for p in self.par:p.grad=None
                (loss+vl).sum().backward()
                self.ao.step();self.vo.step()

    def inputs(self,n):
        noise=[];starts=[];perm=[]
        for g in self.gen:
            shape=(n,self.h,self.n,2)
            noise.append(torch.stack([torch.randn(shape,device=self.dev,generator=g),torch.rand(shape,device=self.dev,generator=g)],-1))
            if self.ppo:perm.append(torch.rand((n,3,self.n),generator=g,device=self.dev).argsort(-1))
            else:starts.append(draw_public((n,self.n),self.credit,g,self.dev))
        return torch.stack(noise,1),torch.stack(starts,1) if starts else None,torch.stack(perm,1) if perm else None

    def train(self,updates,graph=True,report=None):
        start=time.perf_counter();curve=[];tail=[]
        for off in range(0,updates,20):
            e,b,p=self.inputs(20)
            for j in range(min(20,updates-off)):
                t=off+j+1
                self.noise.copy_(e[j])
                if self.ppo:self.shuffle.copy_(p[j])
                else:self.begin.copy_(b[j])
                if graph and t==4 and self.dev=='cuda':
                    self.graph=torch.cuda.CUDAGraph()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):self.step()
                if self.graph is not None:self.graph.replay()
                else:self.step()
                if t==1 or t%25==0 or t==updates:curve.append(self.diag.clone())
                if updates-t<(1 if self.br else 34):tail.append([p.detach().clone() for p in self.actor])
            if report and (off==0 or (off+20)%500==0 or off+20>=updates):
                if self.dev=='cuda':torch.cuda.synchronize()
                report(t,time.perf_counter()-start)
        assert self.ao.count.item()==updates*(12 if self.ppo else 1)
        if self.ppo:assert self.vo.count.item()==updates*12
        arrays=[torch.stack(t,1).cpu().numpy() for t in zip(*tail)]
        track=torch.stack(curve,1).cpu().numpy()
        assert all(np.isfinite(x).all() for x in arrays+[track])
        return [dict(**{f'w{i}':u[k] for i,u in enumerate(arrays)},curve=track[k],periods=updates*B,job=np.array(j,dtype='U24')) for k,j in enumerate(self.jobs)]

def run(jobs,steps,frozen=None,graph=True,report=None):
    with torch.cuda.stream(torch.cuda.Stream()):
        r=Learner(jobs,frozen)
        return r.train(steps,graph,report)
