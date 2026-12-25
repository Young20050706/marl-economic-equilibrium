"""Preflight invariants for both networks, policy rollouts and recurrence."""
from .engine import *
from credit_phase2 import neural as base
def near(a,b,tol=2e-5):
    np.testing.assert_allclose(a.detach().cpu().numpy() if torch.is_tensor(a) else a,b.detach().cpu().numpy() if torch.is_tensor(b) else b,atol=tol,rtol=tol)
def check():
    register();torch.manual_seed(223)
    for market in MKT:
        cr=market=='credit';d=2+cr*2
        x=torch.rand(3,17,d,device='cuda')
        if cr:x[:,:,2:]=(x[:,:,2:]<.5).float()
        for alg in ALG:
            js=[('dev',market,alg,1,0,13101+s) for s in range(3)]
            obj=Learner(js)
            # The old actor is identical when supplied with these parameters.
            legacy=object.__new__(base.Batch)
            legacy.actor=obj.actor;legacy.credit=cr
            old=legacy.actor_eval(x)
            new=dist(x,obj.actor)[0]
            for i in range(2+int(cr)):near(new[i],old[i])
            eps=torch.randn(3,17,2,2,device='cuda');eps[...,1].uniform_()
            y=legacy.sample(x,eps);near(sample(new,eps),y)
            near(logp(new,y),legacy.logp(x,y))
            p=1.4+.7*y[:,:,:2]
            u=torch.exp((2.1-p)/.26)
            expect=(p-1)*u/(1+u.sum(-1,keepdim=True))
            if cr:
                vv=y[:,:,2:]*u
                expect=.8*expect+.2*(.95*p-1)*vv/(1+vv.sum(-1,keepdim=True))-.05*y[:,:,2:]
            near(reward(y),expect,1e-7)
        # A fused scan and gradients agree with the unfused equations.
        js=[('dev',market,'mappo',0,0,13101+s) for s in range(3)]
        l=Learner(js);net=l.actor
        start=zero(net,7);obs=torch.rand((3,9*7,d),device='cuda')
        h=lstm_seq(inp(obs,2),net,start,9);mult=torch.randn_like(h)
        gr=torch.autograd.grad((h*mult).sum(),net[:4])
        hx,cx=start;hs=[]
        for s in obs.split(7,1):
            z=linear(inp(s,2),net[0],net[1])+linear(hx,net[2],net[3])
            i,f,g,o=z.chunk(4,-1);cx=cx*f.sigmoid()+i.sigmoid()*g.tanh();hx=o.sigmoid()*cx.tanh()
            hs.append(hx)
        true=torch.cat(hs,2);near(h,true)
        gref=torch.autograd.grad((true*mult).sum(),net[:4])
        for u,v in zip(gr,gref):near(u,v,6.e-5)
        l.noise.copy_(l.inputs(20)[0][0])
        s,a,*_=l.rollout()
        near(s[:,l.n:],a[:,:-l.n])
        end=l.history.clone()
        s2,a2,*_=l.rollout();near(s2[:,:l.n],end)
        for k in (1,2,4,8):
            obj=Learner([('dev',market,'mappo',k,0,13101)])
            obj.noise.copy_(obj.inputs(20)[0][0])
            s,a,*_=obj.rollout()
            if k>1:near(s[:,obj.n:,:-d],s[:,:-obj.n,d:])
            near(s[:,obj.n:,-d:],a[:,:-obj.n])
        print(market,'forward/backward, prices, history transitions and rewards OK')
    for alg,k in [('reinforce',0),('mappo',0),('mappo',8)]:
        js=[('dev','credit',alg,k,0,13101+s) for s in range(3)]
        for op in [False,True] if alg=='mappo' else [False]:
            if op:
                frozen=y
                jj=[(*j,1,0) for j in js]
            else:frozen=None;jj=js
            x=run(jj,6,frozen,False);y=run(jj,6,frozen,True)
            for u,v in zip(x,y):
                for name in u:
                    if name.startswith('w'):near(u[name],v[name],5.e-5)
            print(alg,k,'br',op,'graph replay OK')
    dump(ROOT/'unit.json',dict(phase='passed',gradient_atol=6e-5,graph_atol=5e-5,modules=['K1','k2-8','LSTM','PPO-response']))
if __name__=='__main__':check()
