"""Attribute C's actual payments to delivery dates and suppliers A and B."""
import numpy as np
from market import DISCOUNT, PRICE, TERM, UPFRONT
from market_factorial.economy import safe_ratio

NAMES=("units","face","cod","upfront_units","issued","term_face","pv","written_off")


class Receipts:
    def __init__(self,m,groups):
        self.k=m.k
        self.block=m.layout.block
        self.slices=m.layout.buy[:self.block]
        self.totals=np.zeros((groups,m.n,2,len(NAMES)))
        self.pending=[]
        self.max_error=0.
        for due in range(len(m.terms)):
            face=m.ledger[:,:self.block,due].copy()
            if face.any():
                self.pending.append([face,np.full(face.shape,due,int),-1,-1])
        arrears=m.estate_trade[:,:self.block].copy()
        if arrears.any():
            self.pending.append([arrears,np.full(arrears.shape,-1,int),-1,-1])

    def add(self,group,column,values):
        if group>=0:
            self.totals[group,:,:,column]+=values.reshape(len(values),self.k,2,self.k).sum(axis=(1,3))

    def observe(self,m,f,day,group):
        b=self.block
        take=lambda name:f[name][:,:b]
        offer=m.offers[:,:b]
        qty=take("delivered");face=qty*offer[:,:,PRICE]
        term=offer[:,:,TERM].astype(int);issued=take("issued")
        for col,v in enumerate((qty,face,take("cash_on_delivery"),qty*offer[:,:,UPFRONT],issued,term*issued)):
            self.add(group,col,v)
        self.add(group,6,take("cash_on_delivery"))
        early=take("early_face").copy()
        early_paid=np.zeros_like(early)
        if early.any():
            for rank in range(len(m.terms)):
                pool=sum((np.where(due==rank,face,0.) for face,due,_,_ in self.pending),start=np.zeros_like(early))
                frac=np.minimum(1.,safe_ratio(early,pool))
                for remaining,due,birth,old_group in self.pending:
                    retired=np.where(due==rank,remaining*frac,0.)
                    remaining-=retired
                    cash=retired*(1-offer[:,:,DISCOUNT]);early_paid+=cash
                    self.add(old_group,6,cash*.98**(day-birth))
                early=np.maximum(0.,early-np.minimum(early,pool))
        if issued.any():
            self.pending.append([issued.copy(),np.maximum(1,term),day,group])
        estate=~m.trading[:,self.slices]
        pool=sum((np.where((due==0)|estate,face,0.) for face,due,_,_ in self.pending),start=np.zeros_like(early))
        paid_frac=np.minimum(1.,safe_ratio(take("paid_trade"),pool))
        loss_frac=np.minimum(1.,safe_ratio(take("writeoff"),pool))
        paid_total=np.zeros_like(early);loss_total=np.zeros_like(early);keep=[]
        for remaining,due,birth,old_group in self.pending:
            due_now=(due==0)|estate
            paid=np.where(due_now,remaining*paid_frac,0.)
            loss=np.where(due_now,remaining*loss_frac,0.)
            self.add(old_group,6,paid*.98**(day-birth))
            self.add(old_group,7,loss)
            paid_total+=paid;loss_total+=loss
            remaining[:]=np.maximum(0.,remaining-paid-loss)
            remaining[m.resolved[:,self.slices]]=0.
            due[:]=np.where(estate,-1,due-1)
            if np.any(remaining>1e-12):
                keep.append([remaining,due,birth,old_group])
        self.pending=keep
        remaining=sum((item[0] for item in keep),start=np.zeros_like(early))
        actual=m.ledger[:,:b].sum(2)+m.estate_trade[:,:b]
        self.max_error=max(self.max_error,*[float(np.abs(x).max()) for x in
                    (early_paid-take("early_cash"),paid_total-take("paid_trade"),
                     loss_total-take("writeoff"),remaining-actual)])
        if self.max_error>=1e-6:
            raise ArithmeticError(f"Invoice attribution error {self.max_error}")

    def verify_runoff(self):
        left=max((face.max() for face,_,_,group in self.pending if group>=0),default=0.)
        if left>=1e-6:
            raise ArithmeticError(f"Measured deliveries still have outstanding invoices: {left}")
        return float(left)
