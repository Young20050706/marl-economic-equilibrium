"""Continuous stochastic best responses using a four-layer price grid.
Credit-only deviations keep the complete proposed price draw and can change d
after that private draw. Price-only keeps the proposed d. No rival draw observed.
"""
from .policy import *
from numba import njit
from scipy.special import ndtr

def transit(mu,sd,x):
    z=(x[None,:]-mu[:,None])/sd
    cdf=ndtr(z);mass=np.diff(cdf,axis=1)
    moment=mu[:,None]*mass-sd*np.diff(np.exp(-.5*z*z)/np.sqrt(2*np.pi),axis=1)
    hi=np.clip((moment-x[:-1]*mass)/(x[1]-x[0]),0,mass)
    out=np.zeros_like(z)
    out[:,1:]=hi;out[:,:-1]+=mass-hi;out[:,0]+=cdf[:,0];out[:,-1]+=1-cdf[:,-1]
    assert np.abs(out.sum(1)-1).max()<1e-10
    return out

def index(s,n,k):
    t=np.clip((s[:,:2]-1.4)*((n-1)/.7),0,n-1)
    x,y=np.minimum(t.astype(int),n-2).T
    a,b=t[:,0]-x,t[:,1]-y
    z=(s[:,2].astype(int)*k+s[:,3].astype(int))*n*n+x*n+y
    return [(z,(1-a)*(1-b)),(z+1,(1-a)*b),(z+n,a*(1-b)),(z+n+1,a*b)]
def lookup(table,idx):
    return sum(table[i]*w[:,None] for i,w in idx)
def act(response,s,base,firm):
    n,k,mode,data=response
    ix=index(s,n,k);i=firm
    if mode==1:
        # Evaluate the advantage of credit at the unmodified proposed price.
        t=np.clip((base[:,i]-1.4)*(2*(n-1)/.7),0.,2*n-2);j=np.minimum(t.astype(int),2*n-3)
        adv=sum(w*((1-t+j)*data[o,j]+(t-j)*data[o,j+1]) for o,w in ix)
        base[:,2+i]=(adv>0).astype(float)
    else:
        p=lookup(data,ix)
        d=base[:,2+i].astype(int)
        if mode==2:
            d=(p[:,2]>0).astype(int) if k==2 else np.zeros(len(s),int)
            base[:,2+i]=d
        base[:,i]=p[np.arange(len(s)),d]

@njit(cache=True)
def _moments(x,w,m):
    out=np.empty((len(x),m))
    for i in range(len(x)):
        a=np.ones(x.shape[1]);b=(x[i]-1.75)/.35
        out[i,0]=w[i].sum();out[i,1]=(w[i]*b).sum()
        for j in range(2,m):
            c=2*((x[i]-1.75)/.35)*b-a
            out[i,j]=(w[i]*c).sum();a=b;b=c
    return out

def utility(axis,opp):
    # Chebyshev expansion in the rival price only. Check against direct integration.
    m=22
    theta=np.pi*(np.arange(m)+.5)/m
    q=1.75+.35*np.cos(theta);T=np.cos(theta[:,None]*np.arange(m))*2/m;T[:,0]*=.5
    full=[]
    for h in range(len(opp)):
        u=0.
        for e,(p,w,mom) in enumerate(opp):
            curve=profit(axis[:,None],h,q,e)
            u=u+mom@(curve@T).T
        full.append(u)
        sample=np.linspace(0,len(u)-1,min(37,len(u))).astype(int)
        check=sum((profit(axis[:,None],h,p[sample,None,:],e)*w[sample,None,:]).sum(2) for e,(p,w,mom) in enumerate(opp))
        assert np.max(np.abs(u[sample]-check))<2.e-10
    return np.ascontiguousarray(np.stack(full,axis=1))
def rival(policy,states,firm,order=48):
    mu,sd,b=policy.params(states);i=1-firm
    opp=[]
    for e in range(policy.k):
        p,w=quad(mu[i,:,e],sd[i,0,e],order)
        w*=(b[i] if e else 1-b[i])[:,None]
        opp.append((p,w,_moments(p,w,22)))
    return opp

@njit(cache=True)
def maximize(ends,bend,future,prob,mode,action):
    count,k,n=ends.shape
    new=np.empty(count)
    for s in range(count):
        v0=0.;v1=0.
        for h in range(k):
            val=-1.e9;arg=0.
            left=ends[s,h,0]+G*future[s,h*n]
            for j in range(n-1):
                right=ends[s,h,j+1]+G*future[s,h*n+j+1]
                c=bend[s,h,j]
                slope=right-left-c
                if c<0 and slope>0 and slope+2*c<0:
                    t=-.5*slope/c
                    y=left+.5*t*slope
                elif left>=right:t=0.;y=left
                else:t=1.;y=right
                if y>val:val=y;arg=j+t
                left=right
            if h==0:v0=val
            else:v1=val
            action[s,h]=1.4+(.7/(n-1))*arg
        if k==2:
            action[s,2]=v1-v0
            new[s]=max(v0,v1) if mode==2 else v0+(v1-v0)*prob[s]
        else:new[s]=v0
    return new
@njit(cache=True)
def opt_credit(immediate,future,n,grid,frac,weights):
    value=np.empty(len(future))
    for s in range(len(future)):
        val=0.
        for j in range(grid.shape[1]):
            a=grid[s,j];r=frac[s,j]
            q0=future[s,a]+r*(future[s,a+1]-future[s,a])
            q1=future[s,a+n]+r*(future[s,a+n+1]-future[s,a+n])
            val+=weights[s,j]*max(immediate[s,0,j]+G*q0,immediate[s,1,j]+G*q1)
        value[s]=val
    return value
def continuation(value,n,k,i):
    current=value.reshape(k,k,n,n).transpose(0,2,1,3).reshape(n*k,n*k)
    return np.ascontiguousarray(current.T if i==0 else current)
def solve(policy,i,n):
    k=policy.k;states=probe(n,policy.credit);m=len(states)
    axis=np.linspace(1.4,2.1,n);fine=np.linspace(1.4,2.1,2*n-1)
    mu,sd,b=policy.params(states)
    opponent=rival(policy,states,i);utility_grid=utility(fine,opponent)
    ends=np.ascontiguousarray(utility_grid[:,:,::2])
    bend=np.ascontiguousarray(2*(ends[:,:,1:]+ends[:,:,:-1]-2*utility_grid[:,:,1::2]))
    def weights(j):
        return np.concatenate([transit(mu[j,:,h],sd[j,0,h],axis)*(b[j] if h else 1-b[j])[:,None] for h in range(k)],1)
    trans=weights(1-i);own=weights(i)
    qpoints=[];wts=[];own_pay=np.zeros(m)
    for h in range(k):
        p,w=quad(mu[i,:,h],sd[i,0,h],48)
        w*=(b[i] if h else 1-b[i])[:,None]
        qpoints.append(p);wts.append(w)
    mass=np.concatenate(wts,1);pos=np.clip((np.concatenate(qpoints,1)-1.4)/.7*(n-1),0,n-1)
    grid=np.minimum(pos.astype(np.int32),n-2)
    frac=pos-grid
    immediate=np.empty((m,k,mass.shape[1]))
    for h in range(k):
        r=np.arange(m)[:,None]
        lo=ends[r,h,grid];hi=ends[r,h,grid+1]
        immediate[:,h]=lo+frac*(hi-lo+bend[r,h,grid]*(frac-1))
        block=slice(h*qpoints[0].shape[1],(h+1)*qpoints[0].shape[1])
        own_pay+=(mass[:,block]*immediate[:,h,block]).sum(1)
    result={}
    # Start each optimization from the evaluated incumbent value.
    native=np.zeros(m)
    for mode in ([-1,2,0,1] if k==2 else [-1,2]):
        value=native.copy();action=np.empty((m,3 if k==2 else 1))
        for it in range(900):
            future=trans@continuation(value,n,k,i)
            if mode==-1:new=own_pay+G*(future*own).sum(1)
            elif mode==1:new=opt_credit(immediate,future,n,grid,frac,mass)
            else:new=maximize(ends,bend,future,b[i],mode,action)
            gap=new-value;residual=np.max(np.abs(gap))
            if residual<2.e-8:break
            value=new+(.5*G/(1-G))*(gap.max()+gap.min())
        else:raise RuntimeError('Bellman failed')
        if mode==-1:native=new;continue
        if mode==1:
            effect=future[:,n:]-future[:,:n]
            action=utility_grid[:,1]-utility_grid[:,0]
            action[:,::2]+=G*effect
            action[:,1::2]+=.5*G*(effect[:,1:]+effect[:,:-1])
        result[mode]=((n,k,mode,action),(1-G)*(new-native),it+1,residual)
    if k==1:result[0]=result[2]
    return result
def immediate_br(policy,s,i):
    # One-stage joint deviation, conditional only on public history.
    opp=rival(policy,s,i);axis=np.linspace(1.4,2.1,129)
    u=utility(axis,opp)
    ends=np.ascontiguousarray(u[:,:,::2])
    bend=np.ascontiguousarray(2*(ends[:,:,1:]+ends[:,:,:-1]-2*u[:,:,1::2]))
    data=np.zeros((len(s),3))
    maximize(ends,bend,np.zeros((len(s),65*policy.k)),np.zeros(len(s)),2,data)
    d=(data[:,2]>0).astype(int)
    return data[np.arange(len(s)),d],d

if __name__=='__main__':
    import psutil
    for name in ['reinforce','mappo']:
        file=ROOT/'smoke'/f'{name}-repeated-3101.npz'
        policy=Frozen(dict(np.load(file)))
        for n in (33,65):
            t=time.perf_counter();sol=solve(policy,0,n)
            print(name,n,time.perf_counter()-t,[(mode,g.min(),g.max(),it) for mode,(_,g,it,err) in sol.items()],psutil.Process().memory_info().rss/2**30)
