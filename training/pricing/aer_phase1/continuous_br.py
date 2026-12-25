"""Off-policy unilateral deviations for continuous clipped-normal prices."""
import heapq
from functools import lru_cache
import numpy as np
from scipy.special import ndtr, ndtri
from .model import COST, DISCOUNT, HIGH, LOW, MU, NASH, SPAN, profit


@lru_cache(maxsize=12)
def legendre(order):
    return np.polynomial.legendre.leggauss(order)


def density(z):
    return np.exp(-.5*z*z)/np.sqrt(2*np.pi)


def distribution(loc,sd,order=48):
    """Quadrature in standard-deviation units with both clipping atoms explicit."""
    loc=np.atleast_1d(loc)[:,None]
    sd=np.broadcast_to(sd,loc.shape)
    left=-loc/sd; right=(1-loc)/sd
    low=np.maximum(left,-9.); high=np.minimum(right,9.)
    u,w=legendre(order)
    z=(high+low)*.5+(high-low)*.5*u
    points=np.concatenate((np.zeros_like(loc),np.clip(loc+sd*z,0,1),np.ones_like(loc)),axis=1)
    weights=np.concatenate((ndtr(left),(high-low)*.5*w*density(z),ndtr(-right)),axis=1)
    if np.max(abs(weights.sum(1)-1))>1e-8:
        raise ArithmeticError("Clipped-Gaussian quadrature lost probability")
    return points,weights/weights.sum(1,keepdims=True)


def static_best_response(rival,weights,tolerance=1e-11):
    """Certify a global profit maximum using a bound on absolute second derivative."""
    curvature=.25*(2/MU+(HIGH-COST)/MU**2)
    def objective(p):
        return float(profit(p,rival)@weights)
    left,right=objective(LOW),objective(HIGH)
    best,price=max((left,LOW),(right,HIGH))
    queue=[]
    def push(lo,hi,vl,vr):
        upper=max(vl,vr)+curvature*(hi-lo)**2/8.
        heapq.heappush(queue,(-upper,lo,hi,vl,vr))
    push(LOW,HIGH,left,right)
    while -queue[0][0] > best+tolerance:
        _,lo,hi,vl,vr=heapq.heappop(queue)
        mid=.5*(lo+hi);vm=objective(mid)
        if vm>best:
            best,price=vm,mid
        push(lo,mid,vl,vm);push(mid,hi,vm,vr)
    return price,best,max(0.,-queue[0][0]-best)


def price_statistics(loc,sd):
    """Exact absolute error about the Nash benchmark and clipped price quantiles."""
    k=(NASH-LOW)/SPAN
    left,center,right=-loc/sd,(k-loc)/sd,(1-loc)/sd
    mean=loc*(ndtr(right)-ndtr(left))+sd*(density(left)-density(right))+ndtr(-right)
    upper=(loc-k)*(ndtr(right)-ndtr(center))+sd*(density(center)-density(right))+(1-k)*ndtr(-right)
    qs=LOW+SPAN*np.clip(loc+sd*ndtri([.05,.5,.95]),0,1)
    return dict(mean_price=float(LOW+SPAN*mean),abs_error=float(SPAN*(2*upper-mean+k)),
                p05=float(qs[0]),p50=float(qs[1]),p95=float(qs[2]),
                at_floor=float(ndtr(left)),at_ceiling=float(ndtr(-right)))


def interpolation_weights(loc,sd,axis):
    """Expected piecewise-linear interpolation weights under the rival's policy."""
    z=(axis[None,:]-loc[:,None])/sd
    prob=np.diff(ndtr(z),axis=1)
    moment=loc[:,None]*prob+sd*(density(z[:,:-1])-density(z[:,1:]))
    right=np.clip((moment-prob*axis[:-1])* (len(axis)-1),0.,prob)
    weights=np.zeros((len(loc),len(axis)))
    weights[:,:-1]+=prob-right;weights[:,1:]+=right
    weights[:,0]+=ndtr(z[:,0]);weights[:,-1]+=ndtr(-z[:,-1])
    np.testing.assert_allclose(weights.sum(1),1.,atol=1e-12)
    return weights


def interpolate(table,states):
    size=table.shape[0]
    pos=np.clip(states,0.,1.)*(size-1)
    ix=np.minimum(pos.astype(int),size-2)
    x,y=ix.T
    a,b=(pos-ix).T
    return ((1-a)*((1-b)*table[x,y]+b*table[x,y+1])+
            a*((1-b)*table[x+1,y]+b*table[x+1,y+1]))


def dynamic_response(policy,firm,size):
    """Bellman optimization with a continuous maximizer in every interpolation cell."""
    axis=np.linspace(0.,1.,size)
    states=np.stack(np.meshgrid(axis,axis,indexing="ij"),axis=-1).reshape(-1,2)
    loc,scales=policy.parameters(states)
    rival=1-firm
    mean=loc[:,rival];sd=float(scales[rival])
    transitions=interpolation_weights(mean,sd,axis)
    quad,weights=distribution(mean,sd)
    rival_prices=LOW+SPAN*quad
    fine=np.linspace(LOW,HIGH,2*size-1)
    utility=np.empty((len(states),len(fine)))
    for start in range(0,len(states),128):
        rows=slice(start,start+128)
        u=profit(fine[None,:,None],rival_prices[rows,None,:])
        utility[rows]=np.einsum("sbq,sq->sb",u,weights[rows],optimize=False)
    ends=utility[:,::2];mid=utility[:,1::2]
    # On a cell the continuation value is linear in own price. The stage payoff
    # is represented by its quadratic through both endpoints and the midpoint.
    curvature=2*(ends[:,1:]+ends[:,:-1]-2*mid)
    parallel=np.arange(len(states))
    value=np.zeros((size,size))
    for iteration in range(1,601):
        expected=transitions@(value.T if firm==0 else value)
        nodes=ends+DISCOUNT*expected
        slope=np.diff(nodes,axis=1)-curvature
        interior=np.divide(-slope,2*curvature,out=np.zeros_like(slope),where=curvature< -1e-15)
        best_t=np.clip(interior,0,1)
        cand=nodes[:,:-1]+best_t*(slope+best_t*curvature)
        use_right=nodes[:,1:]>cand
        cand=np.where(use_right,nodes[:,1:],cand)
        best_t=np.where(use_right,1.,best_t)
        best=cand.argmax(1)
        new=cand[parallel,best]
        diff=new-value.ravel()
        residual=float(np.max(np.abs(diff)))
        if residual<2e-9:
            break
        shift=.5*(diff.max()+diff.min())*DISCOUNT/(1-DISCOUNT)
        value=(new+shift).reshape(size,size)
    else:
        raise ArithmeticError("Best response Bellman iteration did not converge")
    best_action=((best+best_t[parallel,best])/(size-1)).reshape(size,size)
    check_positions=(axis[:-1]+.25*np.diff(axis))*SPAN+LOW
    check_rows=np.linspace(0,len(states)-1,min(129,len(states)),dtype=int)
    exact=(profit(check_positions[None,:,None],rival_prices[check_rows,None,:])*weights[check_rows,None,:]).sum(2)
    stage_est=ends[check_rows,:-1]+.25*(np.diff(ends[check_rows],axis=1)-curvature[check_rows])+.0625*curvature[check_rows]
    audit=dict(nodes=size,iterations=iteration,bellman_residual=residual,
               sampled_payoff_interpolation_error=float(abs(exact-stage_est).max()))
    return best_action,value,audit
