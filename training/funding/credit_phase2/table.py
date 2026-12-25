"""Independent greedy tables, exponential exploration, Dyna-Q last observed model."""
import numpy as np
from numba import njit
from .game import *
@njit(cache=True)
def uniform(rng,i):
    x=rng[i]; x^=x>>np.uint64(12);x^=x<<np.uint64(25);x^=x>>np.uint64(27)
    rng[i]=x
    return float((x*np.uint64(2685821657736338717))>>np.uint64(11))*(1./9007199254740992.)

@njit(cache=True)
def train_kernel(q,policy,rng,s,pay,alpha,beta,gamma,plans,periods,curve):
    n=q.shape[2];m=q.shape[1]*n
    rewards=np.zeros((2,m));succ=np.full((2,m),-1,np.int32)
    visited=np.zeros((2,m),np.int32);seen=np.zeros(2,np.int32)
    last=np.zeros(2,np.int64); stats=np.zeros(6)
    every=periods//len(curve)
    for t in range(periods):
        eps=np.exp(-beta*t)
        a=policy[0,s];b=policy[1,s]
        if uniform(rng,0)<eps:a=int(n*uniform(rng,0))
        if uniform(rng,1)<eps:b=int(n*uniform(rng,1))
        to=n*a+b if gamma>0. else 0
        for i in range(2):
            x,y=(a,b) if i==0 else (b,a)
            idx=s*n+x;r=pay[x,y]
            stats[i]+=r;stats[2+i]+=1.40+.05*(x//(n//15));stats[4+i]+=x%(n//15)
            if succ[i,idx]<0:
                visited[i,seen[i]]=idx;seen[i]+=1
            rewards[i,idx]=r;succ[i,idx]=to
            for j in range(1+plans):
                if j==0:
                    row=s;col=x;nxt=to;reward=r
                else:
                    old=visited[i,int(uniform(rng,i+2)*seen[i])]
                    row=old//n;col=old%n;nxt=succ[i,old];reward=rewards[i,old]
                target=reward+gamma*q[i,nxt,policy[i,nxt]]
                prev=q[i,row,col]
                cur=prev+alpha*(target-prev);q[i,row,col]=cur
                best=policy[i,row];bk=q[i,row,best]
                if best==col and cur<prev:
                    best=0;bk=q[i,row,0]
                    for z in range(1,n):
                        if q[i,row,z]>bk:
                            best=z;bk=q[i,row,z]
                elif cur>bk or (cur==bk and col<best):best=col
                if best!=policy[i,row]:
                    policy[i,row]=best;last[i]=t+1
        s=to
        if (t+1)%every==0:
            curve[t//every,:6]=stats/every
            curve[t//every,6:8]=t+1-last
            stats[:]=0.
    return periods-last,s,seen

def train(job,periods=BUDGET):
    stage,a,v,c,seed=job
    pay=matrix(stage!='closed')[2];n=len(pay)
    gamma=0. if v=='static' else G
    m=1 if not gamma else n*n
    q=np.tile(pay.mean(1)/(1-gamma),(2,m,1))
    policy=q.argmax(2)
    rng=np.random.SeedSequence([seed,20261211]).generate_state(4,dtype=np.uint64)
    s=int(np.random.default_rng(np.random.SeedSequence([seed,17])).integers(m))
    curve=np.empty((100,8))
    alpha,beta,_=configs(a,v)[c]
    ages,last,seen=train_kernel(q,policy,rng,s,pay,alpha,beta,gamma,5 if a=='dyna' else 0,periods,curve)
    assert np.array_equal(policy,q.argmax(2)) and np.isfinite(q).all()
    return dict(policy=policy,q=q,ages=ages,last=last,seen=seen,curve=curve,periods=periods,job=np.array(job,dtype='U24'))

@njit(cache=True)
def follow(nxt,r):
    n=len(r);value=np.zeros(n);flag=np.zeros(n,np.int8)
    pos=np.empty(n,np.int64);stack=np.empty(n,np.int64)
    for first in range(n):
        if flag[first]:continue
        s=first;length=0
        while flag[s]==0:
            flag[s]=1;pos[s]=length;stack[length]=s;length+=1;s=nxt[s]
        if flag[s]==1:
            val=0.;fac=1.
            for k in range(pos[s],length):
                val+=fac*r[stack[k]];fac*=G
            value[s]=val/(1.-fac)
        for k in range(length-1,-1,-1):
            z=stack[k];value[z]=r[z]+G*value[nxt[z]];flag[z]=2
    return value

@njit(cache=True)
def dynamic(policy,pay,i,mode):
    # 0 price only, 1 credit only, 2 joint
    m=policy.shape[1];n=len(pay);z=n//15
    other=policy[1-i];own=policy[i]
    nxt=np.empty(m,np.int64);r=np.empty(m)
    chosen=own.copy();native=np.zeros(m)
    for iteration in range(500):
        for s in range(m):
            a,b=chosen[s],other[s]
            nxt[s]=n*a+b if i==0 else n*b+a
            r[s]=pay[a,b]
        val=follow(nxt,r)
        if iteration==0:native[:]=val
        error=0.
        for s in range(m):
            b=other[s];best=val[s];which=chosen[s]
            for a in range(n):
                if (mode==0 and a%z!=own[s]%z) or (mode==1 and a//z!=own[s]//z):continue
                to=n*a+b if i==0 else n*b+a
                u=pay[a,b]+G*val[to]
                if u>best+1e-12:best=u;which=a
            error=max(error,best-val[s]);chosen[s]=which
        if error<1e-11:return native,val,chosen
    raise ValueError('policy iteration')
