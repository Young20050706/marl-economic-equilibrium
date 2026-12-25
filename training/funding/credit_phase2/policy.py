"""Evaluate frozen policies without PyTorch. States are p1,p2,d1,d2 (prices in currency units)."""
from .game import *
from scipy.special import expit,ndtr
from functools import lru_cache

def probe(n,credit):
    axis=np.linspace(1.4,2.1,n)
    return np.stack(np.meshgrid(np.arange(1+int(credit)),np.arange(1+int(credit)),axis,axis,indexing='ij'),-1).reshape(-1,4)[:,[2,3,0,1]]

class Frozen:
    def __init__(self,z):
        self.ws=[z['w'+str(i)] for i in range(9 if 'w7' in z else 7)]
        self.credit=len(self.ws)==9
        self.static=str(z['job'][2])=='static'
        self.k=1+int(self.credit)
    def params(self,s,t=-1):
        w=[x[t].astype(float) for x in self.ws]
        if self.static:
            x=np.zeros((1,w[0].shape[1]))
        else:
            x=np.array(s[:,:2+2*int(self.credit)],dtype=np.float64)
            x[:,:2]=(x[:,:2]-1.4)/.7
            x=2*x-1.
        h=np.tanh(x@w[0]+w[1])
        h=np.tanh(h@w[2]+w[3])
        mu=1.4+.7*expit(h@w[4]+w[5])
        sd=.7*np.exp(np.clip(w[6],-5.8,-.15))
        prob=expit(h@w[7]+w[8]) if self.credit else np.zeros((2,len(x),1))
        return mu,sd,prob[:,:,0]
    def act(self,s,noise):
        mu,sd,prob=self.params(s)
        d=noise[:,:,1].T<prob
        c=d.astype(int)
        p=mu[np.arange(2)[:,None],np.arange(len(s)) if not self.static else 0,c]+sd[np.arange(2)[:,None],0,c]*noise[:,:,0].T
        return np.concatenate((np.clip(p,1.4,2.1).T,c.T),1)
    def stability(self):
        s=probe(33,self.credit) if not self.static else np.ones((1,4))
        low=hi=ql=qh=None
        for t in range(len(self.ws[0])):
            mu,sd,b=self.params(s,t)
            q=np.clip(mu[:,:,:,None]+sd[:,:,:,None]*np.array([-1.2815515655446,0.,1.2815515655446]),1.4,2.1)
            if t==0:low=hi=b;ql=qh=q
            else:low=np.minimum(low,b);hi=np.maximum(hi,b);ql=np.minimum(ql,q);qh=np.maximum(qh,q)
        return (hi-low).max(1),(qh-ql).max((1,2,3))

@lru_cache(None)
def leg(order):return np.polynomial.legendre.leggauss(order)
def quad(mu,sd,n=48):
    mu=np.asarray(mu).reshape(-1,1);sd=np.broadcast_to(sd,mu.shape)
    l=(1.4-mu)/sd;r=(2.1-mu)/sd
    a=np.maximum(-9,l);b=np.minimum(9,r);x,w=leg(n)
    z=.5*((b-a)*x+b+a)
    p=np.concatenate((np.full_like(l,1.4),mu+sd*z,np.full_like(l,2.1)),1)
    w=np.concatenate((ndtr(l),.5*(b-a)*w*np.exp(-z*z/2)/np.sqrt(2*np.pi),ndtr(-r)),1)
    assert abs(w.sum(1)-1).max()<1e-8
    return p,w/w.sum(1,keepdims=True)
def price_mae(mu,sd,ref):
    a=(1.4-mu)/sd;b=(ref-mu)/sd;c=(2.1-mu)/sd
    density=lambda z:np.exp(-z*z/2)/np.sqrt(2*np.pi)
    left=(ref-1.4)*ndtr(a)+(ref-mu)*(ndtr(b)-ndtr(a))+sd*(density(b)-density(a))
    right=(2.1-ref)*ndtr(-c)+(mu-ref)*(ndtr(c)-ndtr(b))+sd*(density(b)-density(c))
    return float(left+right)

def static(z,tab,credit,theory):
    if tab:
        x,d,r=matrix(credit);acts=z['policy'][:,0]
        dist=[(x[[i]],d[[i]],np.ones(1)) for i in acts]
        prob=d[acts];age=z['ages']
        stable=bool(min(age)>=100000);more=dict(ages=age)
        def mae(i,h,target):return abs(x[acts[i]]-target)
    else:
        policy=Frozen(z);mu,sd,b=policy.params(None);prob=b[:,0]
        bd,qd=policy.stability()
        stable=bool(max(bd.max(),qd.max())<=.01);more=dict(prob_drift=bd,price_drift=qd)
        def distribution(i,n):
            p,w=quad(mu[i,0],sd[i,0,:,None],n)
            a=np.arange(policy.k)
            weights=np.where(a,prob[i],1-prob[i])[:,None]*w
            return p.ravel(),np.repeat(a,p.shape[1]),weights.ravel()
        dist=[distribution(i,80) for i in (0,1)]
        def mae(i,h,target):return price_mae(mu[i,0,h],sd[i,0,h],target)
    rows=[]
    for i in range(2):
        p,d,w=dist[i];q,e,u=dist[1-i]
        val=w@profit(p[:,None],d[:,None],q,e)@u
        c,k=sales(p[:,None],d[:,None],q,e)
        if tab:
            alt=r[:,acts[1-i]]
            best=alt.argmax();px=x[best];cr=int(matrix(credit)[1][best]);v=alt[best]
            mode=matrix(credit)[1]
            gp=alt[mode==d[0]].max()-val
            gc=alt[x==p[0]].max()-val
        else:
            bp=[];vals=[];keep=[]
            for h in range(1+int(credit)):
                f=lambda t:float(profit(t,h,q,e)@u)
                result=minimize_scalar(lambda t:-f(t),bounds=(1.4,2.1),method='bounded',options={'xatol':1.e-12})
                xx=np.linspace(1.4,2.1,141)
                assert -result.fun+1e-10>=np.max(profit(xx[:,None],h,q,e)@u)
                bp.append(result.x);vals.append(-result.fun)
                keep.append(profit(p[:,None],h,q,e)@u)
            cr=int(np.argmax(vals));px=bp[cr];v=vals[cr]
            a1,b1,c1=distribution(1-i,48)
            assert abs(v-profit(px,cr,a1,b1)@c1)<1e-8
            gp=np.dot([1-prob[i],prob[i]][:len(vals)],vals)-val
            gc=w@np.max(keep,0)-val
        rows.append(dict(profit=val,price=p@w,credit=prob[i],sales=w@(c+k)@u,delayed=w@k@u,
                         best_price=px,best_credit=cr,gain=max(0.,v-val),price_gain=max(0.,gp),credit_gain=max(0.,gc)))
    gain=max(f['gain'] for f in rows)
    near=bool(gain<=.01*theory['pi_n'])
    errors=[(max(abs(prob[i]-t[1+2*i]) for i in range(2)),max(mae(i,t[1+2*i],t[2*i]) for i in range(2)),j) for j,t in enumerate(theory['pure'])]
    perr,err,idx=min(errors)
    pure=bool(perr<=.05+1.e-10 and err<=.01+1.e-10)
    mixed=False
    if credit and not tab:
        for a,b,m,_ in theory['mixed']:
            mixed|=bool(max(abs(prob-m))<=.05 and max(max(mae(i,1,a),mae(i,0,b)) for i in range(2))<=.01 and near)
    return dict(stable=stable,near=near,pure=pure,mixed=mixed,role=idx if pure else -1,role_error=perr,error=err,
        passed=stable and near,price=float(np.mean([f['price'] for f in rows])),gain=gain,profit=float(np.mean([f['profit'] for f in rows])),
        sales=sum(f['sales'] for f in rows),both=prob[0]*prob[1],one=prob[0]+prob[1]-2*prob[0]*prob[1],
        neither=(1-prob[0])*(1-prob[1]),firms=rows,**more)
if __name__=='__main__':
    for a in ALG[2:]:
        for v in MODES:
            z=dict(np.load(ROOT/'smoke'/f'{a}-{v}-3101.npz'))
            p=Frozen(z)
            s=probe(3,True)
            print(a,v,p.act(s,np.zeros((len(s),2,2)))[:2],p.stability())
            if v=='static':print(static(z,False,True,read(ROOT/'theory.json')['open']['continuous']))
