"""Independent NumPy evaluation of hidden state and conditional action distributions."""
from .design import *
from scipy.special import expit,ndtr
from numba import njit
from functools import lru_cache
from credit_phase2.game import profit,dp
from credit_phase2.policy import quad
N=512
T=768
D=256
def read_model(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files if k.startswith('w') or k in ['periods','job']}

class Policy:
    def __init__(self,z,k,side=None):
        self.k=k
        self.par=[z['w'+str(i)][-1].astype(np.float64) for i in range(9 if 'w7' in z else 7)]
        if side is not None:self.par=[x[side:side+1] for x in self.par]
        self.f=len(self.par[0]);self.cr=len(self.par)==9;self.d=4 if self.cr else 2
        self.sd=np.exp(np.clip(self.par[6],-5.8,-.15))
        self.mem=None
    def state(self):return self.mem
    def step(self,x):
        p=self.par
        if self.k:
            z=x[:,-self.k:,:].reshape(len(x),-1)*2-1
            h=np.tanh(z@p[0]+p[1]);h=np.tanh(h@p[2]+p[3])
        else:
            z=x[:,-1,:]*2-1
            if self.mem is None:
                h=c=np.zeros((self.f,len(z),32))
            else:h,c=self.mem
            g=(z@p[0]+p[1]+p[3])+h@p[2]
            i,f,t,o=np.split(g,4,axis=-1)
            c=c*expit(f)+expit(i)*np.tanh(t)
            h=expit(o)*np.tanh(c)
            self.mem=(h,c)
            return self.output(h)
        return self.output(h)
    def output(self,h):
        p=self.par;mu=expit(h@p[4]+p[5])
        g=expit((h@p[7]+p[8])[:,:,0]) if self.cr else None
        return (mu,self.sd,g)
    def feed(self,x):
        # Consume fixed observations without drawing an action.
        if self.k:return
        p=self.par
        if self.mem is None:h=c=np.zeros((self.f,len(x),32))
        else:h,c=self.mem
        for t in x.transpose(1,0,2):
            vals=(2*t-1)@p[0]+p[1]+p[3]+h@p[2]
            c=c*expit(vals[:,:,32:64])+expit(vals[:,:,:32])*np.tanh(vals[:,:,64:96])
            h=expit(vals[:,:,96:])*np.tanh(c)
        self.mem=(h,c)
    def act(self,x,noise):
        return draw(self.step(x),noise)

def draw(params,noise):
    mu,sd,prob=params
    if prob is None:return np.clip(mu[:,:,0].T+noise[...,0]*sd[:,:,0].T,0,1)
    d=noise[...,1]<prob.T
    p=np.where(d,mu[:,:,1].T,mu[:,:,0].T)+noise[...,0]*np.where(d,sd[:,:,1].T,sd[:,:,0].T)
    return np.concatenate((np.clip(p,0,1),d),1)
def expectations(params):
    mu,sd,prob=params
    a=-mu/sd;b=(1-mu)/sd
    mean=mu*(ndtr(b)-ndtr(a))+sd*(np.exp(-.5*a*a)-np.exp(-.5*b*b))/np.sqrt(2*np.pi)+ndtr(-b)
    if prob is None:return np.stack([1.4+.7*mean[:,:,0],np.zeros_like(mean[:,:,0])],2)
    return np.stack([1.4+.7*((1-prob)*mean[:,:,0]+prob*mean[:,:,1]),prob],2)
def public_starts(credit,n=N,stream=0):
    rng=np.random.default_rng(3388201+stream*10)
    x=rng.random((n,8,4))
    x[:,:,2:]=(x[:,:,2:]<.5)
    return np.ascontiguousarray(x if credit else x[:,:,:2])
@lru_cache(2)
def shocks(n=N,stream=0):
    rng=np.random.default_rng(3388202+stream*10)
    return np.stack((rng.standard_normal((T+D,n,2)),rng.random((T+D,n,2))),axis=-1)
def payoff(a):
    p=1.4+.7*a[...,:2];x=np.exp((2.1-p)/MU)
    cash=x/(1+x.sum(-1,keepdims=True))
    if a.shape[-1]==2:return (p-1)*cash,cash,np.zeros_like(cash)
    d=a[...,2:];v=d*x
    later=.2*v/(1+v.sum(-1,keepdims=True))
    return .8*(p-1)*cash+(.95*p-1)*later-F*d,.8*cash+later,later
def realization(pol,n=N,stream=0):
    start=public_starts(pol.cr,n,stream)
    hist=np.empty((n,T+8,pol.d));hist[:,:8]=start
    pol.mem=None;pol.feed(start[:,:7])
    e=shocks(n,stream)
    for t in range(T):hist[:,8+t]=pol.act(hist[:,t:t+8],e[t])
    return hist
def future(pol,history,mem,noise,first=None):
    pol.mem=mem
    hist=np.empty((len(history),8+len(noise),pol.d));hist[:,:8]=history[:,-8:]
    for t,eps in enumerate(noise):
        new=pol.act(hist[:,t:t+8],eps)
        hist[:,8+t]=first if t==0 and first is not None else new
    return hist[:,8:]
def challenge(baseline,j,opp_mem,history,noise,rival,learner,i):
    rival.mem=opp_mem
    learner.mem=None
    learner.feed(history[:,:-1])
    h=np.empty((len(history),8+len(noise),rival.d));h[:,:8]=history[:,-8:]
    for t,e in enumerate(noise):
        x=h[:,t:t+8]
        h[:,8+t,i::2]=learner.act(x,e[:,i:i+1])
        h[:,8+t,1-i::2]=rival.act(x,e[:,1-i:2-i])
    return (payoff(h[:,8:])[0][:,:,i]-baseline[:,:,i])@((1-G)*G**np.arange(len(noise)))

@njit(cache=True)
def roles(codes):
    n,t=codes.shape;out=np.zeros((n,12))
    for i in range(n):
        freq=np.zeros(4);ns=0;den=0
        for u in range(t):
            h=codes[i,u];freq[h]+=1
            if u>0 and h in (1,2) and codes[i,u-1] in (1,2):
                den+=1
                if h!=codes[i,u-1]:ns+=1
        out[i,0]=ns/(t-1);out[i,1]=den/(t-1)
        if max(freq[1],freq[2])>=.95*t:out[i,2]=1
        elif ns>=.95*(t-1):out[i,3]=1
        elif freq[0]>=.95*t:out[i,4]=1
        elif freq[3]>=.95*t:out[i,5]=1
        else:
            for period in range(2,33):
                miss=0
                for u in range(t-period):
                    if codes[i,u]!=codes[i,u+period]:miss+=1
                    if miss>.01*(t-period):break
                if miss<=.01*(t-period):
                    out[i,6]=period
                    if freq[0]+freq[3]<=.01*t:
                        if abs(freq[1]-freq[2])>.05*t:out[i,9]=1
                        if period in (4,8) and abs(freq[1]-freq[2])<=.05*t:
                            match=0
                            for offset in range(period):
                                cnt=0
                                for u in range(t):
                                    if codes[i,u]==1+int((u+offset)%period>=period//2):cnt+=1
                                match=max(cnt,match)
                            if match>=.99*t:out[i,7+int(period==8)]=1
                    break
            if out[i,6]==0:out[i,10]=1
        out[i,11]=max(freq[1],freq[2])/t
    return out

def path_stats(hist,m):
    a=hist[:,-512:]
    price=1.4+.7*a[:,:,:2]
    prof,qty,late=payoff(a)
    pn,pj=sol(m)
    r=dict(price=price.mean(),price_sd=price.std(1).mean(),price_diff=abs(price[:,:,0]-price[:,:,1]).mean(),
        profit=prof.mean(),profit_diff=abs(prof.mean(1)[:,0]-prof.mean(1)[:,1]).mean(),
        sales=qty.sum(2).mean(),delayed=late.sum(2).mean(),delta=(prof.mean()-pn)/(pj-pn))
    for i in (0,1):
        r['price'+str(i)]=price[:,:,i].mean()
        r['profit'+str(i)]=prof[:,:,i].mean()
    if m=='credit':
        codes=(a[:,:,2]*2+a[:,:,3]).astype(np.int8)
        f=np.bincount(codes.ravel(),minlength=4)/codes.size;tab=roles(codes)
        r.update(neither=f[0],both=f[3],one=f[1]+f[2],credit1=f[2]+f[3],credit2=f[1]+f[3],
            switch=tab[:,0].mean(),fixed=tab[:,2].mean(),rotate=tab[:,3].mean(),always_none=tab[:,4].mean(),
            always_both=tab[:,5].mean(),periodic=(tab[:,6]>0).mean(),pair2=tab[:,7].mean(),pair4=tab[:,8].mean(),
            uneven=tab[:,9].mean(),irregular=tab[:,10].mean(),cycles=np.bincount(tab[:,6].astype(int),minlength=33).tolist())
        assert abs(sum(r[k] for k in ['fixed','rotate','always_none','always_both','periodic','irregular'])-1)<1e-9
    return r

def mixture_best(params,i):
    mu,sd,prob=params;j=1-i;k=1+int(prob is not None)
    p=[];w=[];d=[]
    for c in range(k):
        q,u=quad(1.4+.7*mu[j,:,c],sd[j,0,c]*.7,48)
        if prob is not None:u*=((prob[j] if c else 1-prob[j])[:,None])
        p.append(q);w.append(u);d.append(c+np.zeros_like(q))
    p=np.concatenate(p,1);w=np.concatenate(w,1);d=np.concatenate(d,1)
    offers=[]
    for h in range(k):
        l=np.full((len(p),1),1.4);r=np.full_like(l,2.1)
        for _ in range(36):
            x=.5*(l+r);sign=(dp(x,h,p,d)*w).sum(1,keepdims=True)>0
            l=np.where(sign,x,l);r=np.where(sign,r,x)
        offers.append((x[:,0],(profit(x,h,p,d)*w).sum(1)))
    term=(offers[1][1]>offers[0][1]) if k==2 else np.zeros(len(p),bool)
    return np.where(term,offers[-1][0],offers[0][0]),term
def impulse_stats(pol,hist,mem,noise,baseline,orig):
    pol.mem=mem;params=pol.step(hist[:,-8:])
    out=[];keys=('cut','open','close','joint') if pol.cr else ('cut',)
    for i in (0,1):
        for op in keys:
            a=baseline[:,0,:].copy()
            if op=='cut':
                y=hist[:,-1,1-i]*.7+1.4
                term=a[:,2+i] if pol.cr else 0
                prior=hist[:,-1,3-i] if pol.cr else 0
                l=np.full(len(y),1.4);r=np.full(len(y),2.1)
                for _ in range(36):
                    x=(l+r)*.5;pos=dp(x,term,y,prior)>0
                    l=np.where(pos,x,l);r=np.where(pos,r,x)
                a[:,i]=np.minimum(a[:,i],(x-1.4)/.7)
            elif op=='joint':
                x,dc=mixture_best(params,i);a[:,i]=(x-1.4)/.7;a[:,i+2]=dc
            else:a[:,i+2]=float(op=='open')
            active=np.max(abs(a-baseline[:,0]),axis=1)>1.e-9
            n=int(active.sum());r=dict(side=i,operation=op,n=n)
            if n:
                b=baseline[active];h=hist[active];hs=None if mem is None else tuple(z[:,active] for z in mem)
                alt=future(pol,h,hs,noise[:,active],a[active])
                gain=payoff(alt)[0][:,:,i]-orig[active,:,i]
                pv=gain@G**np.arange(D)
                diff=alt-b;diff[:,:,:2]*=.7
                same=abs(diff[:,:,:2]).max(2)<=.01+1e-12
                if pol.cr:same&=abs(diff[:,:,2:]).max(2)==0
                streak=same[:,1:-2]&same[:,2:-1]&same[:,3:]
                first=np.where(streak.any(1),streak.argmax(1)+2,D+1)
                r.update(spot=gain[:,0].mean(),pv=pv.mean(),loss=(pv< -1.e-10).mean(),recovery=(first<=D).mean(),
                    wait_capped=np.minimum(first-1,D).mean(),rival=diff[:,1,1-i].mean(),
                    rival_d=diff[:,1,3-i].mean() if pol.cr else 0.,trace=diff[:,:65,1-i].mean(0).tolist(),
                    dtrace=diff[:,:65,3-i].mean(0).tolist() if pol.cr else [],income=gain[:,:65].mean(0).tolist())
            out.append(r)
    return out
