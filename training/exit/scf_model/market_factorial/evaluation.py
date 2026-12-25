"""Held-out paths, end-of-period equity, actual alternative deliveries and unilateral quotes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from market_factorial.economy import Market,OUT,NAMES,CELLS,setup,BUY,SELL,TOL
from market_factorial.model import STAGES,CATS,WIDTH,Rule
from market_factorial.learning import models
from train import sha,write_json

DESIGN=dict(paths=192,periods=512,price_seed=2026120211,action_seed=2026120212)
WINDOW=8
SOURCING=[(c,g,(4*c+2*g,4*c+2*g+1)) for c in (0,1) for g in (0,1)]+[
          (m,2,(8+2*(m-2),9+2*(m-2))) for m in range(2,6)]
PRODUCTS=("A","B","X")
PAIR_NAMES=[f"{NAMES[i]}_{PRODUCTS[g]}" for i,g,_ in SOURCING]


class Sampler:
    needs_obs=True
    def __init__(self,actor,core=None,shift=0.,supplier=None):
        self.actor=actor;self.core=core;self.shift=shift;self.supplier=supplier
        self.changed=0

    @torch.no_grad()
    def act(self,s,m,ids,obs,mask):
        x=torch.from_numpy(obs); valid=torch.from_numpy(mask);w=WIDTH[s]
        mu,std,terms=self.actor.parameters_at(s,x)
        if s=="exit":
            a=((torch.rand_like(mu)<mu.sigmoid())&valid).float()
        else:
            raw=mu+std*torch.randn_like(mu)
            a=torch.where(getattr(self.actor,"positive_"+s),raw.clamp_min(0),raw.clamp(0,1))*valid[:,:,:w]
        ts=np.zeros((len(ids),m.n,0),int)
        if terms is not None:
            u=torch.rand_like(terms).clamp_(1e-7,1-1e-7)
            t=(terms-(-u.log()).log()).argmax(-1);begin=0 if s=="core" else 4
            for j in range(CATS[s]):
                p=begin+5*j;pos=a[:,:,p]>0
                a[:,:,p+1:p+3]*=pos[:,:,None];a[:,:,p+4]*=a[:,:,p+3]>0
                t[:,:,j]*=valid[:,:,w+j]&pos&(a[:,:,p+2]<1)
            ts=t.numpy()
        a=a.numpy().astype(float)
        if s=="core" and self.core is not None:
            for j in range(4):
                if self.supplier is not None and self.supplier!=j+2:continue
                k=5*j
                active=(a[self.core,:,k]>0)&mask[self.core,:,k+1]
                old=a[self.core,:,k+1].copy()
                a[self.core,active,k+1]=np.clip(old[active]+self.shift/m.price_caps[4*self.core+j],0,1)
                self.changed+=int(np.sum(active&(old!=a[self.core,:,k+1])))
        return a,ts


def load_weight(path):
    w=torch.load(path,map_location="cpu",weights_only=True)
    actor,_=models(w["cfg"]);actor.load_state_dict(w["actor"]);return w["cfg"],actor.eval()


def probes(copies):
    shifts=[]
    for c in range(copies):
        for shift in (-.25,.25):shifts.append((f"C{c+1}_{'low' if shift<0 else 'high'}",c,shift,None))
        if copies==2:
            for j in range(2,6):shifts.append((f"C{c+1}_{NAMES[j]}_low",c,-.25,j))
    return shifts


def switching(quantity,delivery,dates,copies,h):
    n=len(dates)
    data={k:np.zeros((n,len(SOURCING))) for k in ("eligible","prior_order","prior_delivery","switched_order",
         "switched_delivery","transferred_order","transferred_delivery","alternative_delivered","left_censored","right_censored",
         "all_events","post_peer_order","post_peer_delivery","matched_days","matched_old_order","matched_old_delivery",
         "matched_extra_order","matched_extra_delivery","matched_switched_order","matched_switched_delivery")}
    lost=np.full((n,len(SOURCING)),-1,int)
    if copies==2:
        for j,(buyer,_,edges) in enumerate(SOURCING):
            for a,b in (edges,edges[::-1]):
                sup,peer=SELL[a],SELL[b]
                time=dates[:,sup]
                candidate=(time<=h)&(time<dates[:,peer])&(time<dates[:,buyer])
                ei=np.flatnonzero(candidate)
                if len(ei):
                    day=time[ei]; offsets=np.arange(WINDOW)
                    new_idx=day[:,None]+offsets
                    old_idx=day[:,None]-2-offsets
                    observed=new_idx<h
                    matched=observed&(old_idx>=0)
                    new_idx=new_idx.clip(0,h-1);old_idx=old_idx.clip(0,h-1)
                    lost[ei,j]=sup;data["all_events"][ei,j]=1
                    data["matched_days"][ei,j]=matched.sum(1)
                    for kind,history in (("order",quantity),("delivery",delivery)):
                        peer_after=history[new_idx,ei[:,None],b]
                        data["post_peer_"+kind][ei,j]=(peer_after*observed).sum(1)
                        lost_before=(history[old_idx,ei[:,None],a]*matched).sum(1)
                        peer_before=(history[old_idx,ei[:,None],b]*matched).sum(1)
                        extra=np.minimum(lost_before,np.maximum(0.,(peer_after*matched).sum(1)-peer_before))
                        data["matched_old_"+kind][ei,j]=lost_before
                        data["matched_extra_"+kind][ei,j]=extra
                        data["matched_switched_"+kind][ei,j]=(extra>TOL)
                data["left_censored"][:,j]+=candidate&(time<=WINDOW)
                data["right_censored"][:,j]+=candidate&(time>h-WINDOW)
                valid=candidate&(time>WINDOW)&(time<=h-WINDOW)
                ids=np.flatnonzero(valid)
                if not len(ids):continue
                day=time[ids];before=day[:,None]-WINDOW-1+np.arange(WINDOW)
                after=day[:,None]+np.arange(WINDOW)
                data["eligible"][ids,j]=1.
                for kind,history in (("order",quantity),("delivery",delivery)):
                    orig=history[before,ids[:,None],a].sum(1)
                    prior=history[before,ids[:,None],b].sum(1)
                    next_=history[after,ids[:,None],b].sum(1)
                    extra=np.minimum(orig,np.maximum(0.,next_-prior))
                    data["prior_"+kind][ids,j]=(orig>TOL)
                    data["switched_"+kind][ids,j]=(extra>TOL)
                    data["transferred_"+kind][ids,j]=extra
                    if kind=="delivery":data["alternative_delivered"][ids,j]=next_*(orig>TOL)
    return {"switch_"+k:v for k,v in data.items()}|{"switch_lost":lost}


def assess(cfg,policy,design=DESIGN):
    n,h=design["paths"],design["periods"];m=Market(cfg,n)
    rng=np.random.default_rng(design["price_seed"])
    px=rng.normal(m.cfg["price_mean"],m.cfg["price_variance"]**.5,(h,n))
    torch.manual_seed(design["action_seed"]);g=cfg["training"]["discount"]
    dates=np.full((n,8),h+1,int);vol=np.zeros((n,8),bool);forced=vol.copy()
    total_q=np.zeros((n,2));late=total_q.copy();short=total_q.copy()
    div,liq,face,gain,pvtraining,cum_gain,cum_pay=(np.zeros((n,8)) for _ in range(7))
    equity_start=m.equity();errors=[0.,0.]
    pbank,loss,loans=(np.zeros(n) for _ in range(3))
    quantity=np.zeros((h,n,16));delivery=np.zeros_like(quantity);value=np.zeros((n,16))
    initial_q=np.zeros(n);trace=hashlib.sha256()
    for t in range(h):
        reward,end,f=m.step(policy,px[t]);w=g**t
        event=f["forced"]|f["voluntary"];dates[event]=t+1
        vol|=f["voluntary"];forced|=f["forced"]
        q=f["produced"][:,:2];total_q+=q
        if t==0:initial_q=q.sum(1).copy()
        if t>=h//2:late+=q
        if 32<=t<64:short+=q
        div+=w*f["dividends"];liq+=w*f["surplus"];face+=f["surplus"]
        gain+=w*f["gain"];pvtraining+=w*reward[:,1:]
        cum_gain+=f["gain"];cum_pay+=f["payout"]
        pbank+=w*f["bank"];loss+=f["bank_loss"].sum(1);loans+=f["draws"].sum(1)
        quantity[t]=f["ordered"];delivery[t]=f["delivered"];value+=delivery[t]*m.offers[:,:,1]
        errors[0]=max(errors[0],f["accounting_error"])
        errors[1]=max(errors[1],float(np.max(np.abs(cum_gain-cum_pay-f["equity_close"]+equity_start))))
        if np.any((f["surplus"][:,:2]>TOL)&~event[:,:2]):raise ArithmeticError("A core residual arrived after its exit")
        for trace_field in (reward,q,event,f["surplus"],f["delivered"],m.trading):
            trace.update(np.ascontiguousarray(trace_field).tobytes())
        if end[:,0].all():break
    if max(errors)>=1e-6:raise ArithmeticError(errors)
    np.testing.assert_allclose(pvtraining, gain if cfg["objective"]=="equity" else div+liq,atol=1e-8)
    qty=delivery.sum(0);present=m.present
    alive=m.trading.reshape(n,4,2).any(2)
    coreq=total_q/h;corelate=late/(h-h//2); u=corelate.sum(1)/(2*cfg["copies"])
    records=dict(exit_dates=dates,voluntary=vol,forced=forced,live=m.trading.copy(),type_live=alive,
                 core_q=coreq,core_late=corelate,late_q=corelate.sum(1),utilization=u,
                 short_util=short.sum(1)/(32*2*cfg["copies"]),q=coreq.sum(1),payout=div+liq,
                 div=div,liq=liq,face=face,gain=gain,trained=pvtraining,equity_end=m.equity(),
                 equity_start=equity_start,undiscounted_gain=cum_gain,undiscounted_payout=cum_pay,
                 bank_pv=pbank,bank_loss=loss,loans=loans/h,delivered=qty,order=quantity.sum(0))
    records.update(switching(quantity,delivery,dates,cfg["copies"],h))
    switch={k.removeprefix("switch_"):dict(zip(PAIR_NAMES,v.sum(0).tolist())) for k,v in records.items()
            if k.startswith("switch_") and k!="switch_lost"}
    s=dict(paths=n,periods=h,capacity=2*cfg["copies"],utilization=float(u.mean()),late_q=float(corelate.sum(1).mean()),
           core_late=corelate.mean(0)[:cfg["copies"]].tolist(),q=float(coreq.sum(1).mean()),
           short_util=float(records["short_util"].mean()),initial_q=float(initial_q.mean()),
           all_original_live=int(m.trading[:,present].all(1).sum()),any_live=int(m.trading.any(1).sum()),
           all_types=int(alive.all(1).sum()),types_alive=dict(zip(("C","A","B","X"),alive.sum(0).tolist())),
           forced=dict(zip(NAMES,forced.sum(0).tolist())),voluntary=dict(zip(NAMES,vol.sum(0).tolist())),
           firms_present=dict(zip(NAMES,present.tolist())),loans_per_period=float(loans.mean()/h),
           bank_loss_per_path=float(loss.mean()),bank_pv=float(pbank.mean()),
           payout=(div+liq).mean(0).tolist(),net_equity_gain=gain.mean(0).tolist(),
           switch=switch,changes=getattr(policy,"changed",0),ledger_error=errors[0],equity_identity_error=errors[1],
           deal_prices=[float(x/y) if y>EPS else None for x,y in zip(value.sum(0),qty.sum(0))],
           trace=trace.hexdigest())
    return s,records


EPS=1e-10


def evaluate(folder,step,probe=("native",None,0.,None),repeat=False):
    name,c,shift,supplier=probe;path=folder/f"step_{step:04}.pt";stem=folder/f"eval_{step:04}_{name}"
    weight_hash=sha(path); version=sha(Path(__file__))
    js=stem.with_suffix(".json"); npz=stem.with_suffix(".npz")
    if js.exists() and not repeat:
        saved=json.loads(js.read_text(encoding="utf8"))
        if saved["weights"]==weight_hash and saved["evaluator"]==version and saved["path_hash"]==sha(npz):return saved["summary"]
    cfg,net=load_weight(path)
    summary,records=assess(cfg,Sampler(net,c,shift,supplier))
    if repeat:
        old=json.loads(js.read_text(encoding="utf8"))
        if old["summary"]!=summary or old["weights"]!=weight_hash:raise ValueError(f"Reload differs: {stem}")
        with np.load(npz) as arr:
            for k,v in records.items():np.testing.assert_array_equal(arr[k],v)
        return summary
    tmp=npz.with_suffix(".npz.tmp")
    with tmp.open("wb") as handle:np.savez_compressed(handle,**records)
    tmp.replace(npz)
    write_json(js,dict(weights=weight_hash,evaluator=version,design=DESIGN,probe=probe,step=step,
                       cfg_cell=cfg["cell"],path_hash=sha(npz),summary=summary))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",required=True,type=Path);parser.add_argument("--steps",nargs="+",type=int,default=[0,50,500,1000])
    parser.add_argument("--probes",action="store_true");parser.add_argument("--verify",action="store_true")
    args=parser.parse_args();torch.set_num_threads(1)
    for step in args.steps:evaluate(args.folder,step)
    if args.probes:
        cfg,_=load_weight(args.folder/f"step_{max(args.steps):04}.pt")
        for probe in probes(cfg["copies"]):evaluate(args.folder,max(args.steps),probe)
    if args.verify:evaluate(args.folder,max(args.steps),repeat=True)
