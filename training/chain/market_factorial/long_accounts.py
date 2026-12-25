"""Attribute real trade receipts to the original order, including estate collections."""
import numpy as np
from market import DISCOUNT,PRICE,TERM
from market_factorial.economy import safe_ratio

PART_BOUNDS = (.01,2.,4.,5.91,6.5,8.)
RAW_BOUNDS = (.01,1.,1.6,1.9,2.,2.5)
FIELDS=("ordered","willing","confirmed","delivered","cod","early_cash","maturity_or_estate_cash","written_off")
GROUPS=2*7*2*3+1
OPENING=GROUPS-1


class TradeReceipts:
    """Invoices sharing an edge and maturity rank pari passu within that bucket."""
    def __init__(self,m):
        self.book=[]
        self.bins=np.zeros((GROUPS,len(FIELDS)))
        self.max_residual=0.
        shape=m.estate_trade.shape
        for col in range(len(m.terms)):
            face=m.ledger[:,:,col].copy()
            if face.any():
                self.book.append((face,np.full(shape,col,int),np.full(shape,OPENING,int)))
        if m.estate_trade.any():
            self.book.append((m.estate_trade.copy(),np.full(shape,-1,int),np.full(shape,OPENING,int)))

    def add(self,tag,value,field):
        self.bins[:,field]+=np.bincount(tag.ravel(),weights=value.ravel(),minlength=GROUPS)

    def record(self,m,flow,opening_stock):
        L=m.layout
        price=m.offers[:,:,PRICE]
        term=m.offers[:,:,TERM].astype(int)
        ready=np.concatenate((opening_stock[:,L.middle,1],opening_stock[:,L.source,0]),axis=1)
        inventory=(ready[:,L.sell-m.k]>1e-8).astype(int)
        kind=np.arange(L.edges)>=L.block
        band=np.concatenate((np.searchsorted(PART_BOUNDS,price[:,:L.block],side="left"),
                             np.searchsorted(RAW_BOUNDS,price[:,L.block:],side="left")),axis=1)
        tag=(((kind[None,:]*7+band)*2+inventory)*3+np.clip(term-1,0,2)).astype(int)
        willing=np.concatenate((flow["preaccepted"],flow["raw_willing"]),axis=1)
        confirmed=np.concatenate((flow["parts_willing"],flow["raw_willing"]),axis=1)
        for j,v in enumerate((flow["ordered"],willing,confirmed,flow["delivered"],flow["cash_on_delivery"])):
            self.add(tag,v,j)
        early=flow["early_face"].copy()
        discount=1-m.offers[:,:,DISCOUNT]
        early_cash=np.zeros_like(early)
        # Early settlement retires nearest maturities first, before today's invoices exist.
        if early.any():
            for due in range(len(m.terms)):
                pool=sum((np.where(age==due,face,0.) for face,age,_ in self.book),start=np.zeros_like(early))
                frac=np.minimum(1.,safe_ratio(early,pool))
                for face,age,old_tag in self.book:
                    retired=np.where(age==due,face*frac,0.)
                    face-=retired
                    payment=retired*discount
                    early_cash+=payment
                    self.add(old_tag,payment,5)
                early=np.maximum(0.,early-np.minimum(early,pool))
        if flow["issued"].any():
            self.book.append((flow["issued"].copy(),np.maximum(1,term),tag))
        estate=~m.trading[:,L.buy]
        due_pool=sum((np.where((age==0)|estate,face,0.) for face,age,_ in self.book),start=np.zeros_like(early))
        paid_fraction=np.minimum(1.,safe_ratio(flow["paid_trade"],due_pool))
        loss_fraction=np.minimum(1.,safe_ratio(flow["writeoff"],due_pool))
        paid_total=np.zeros_like(early)
        remaining=[]
        for face,age,old_tag in self.book:
            eligible=(age==0)|estate
            paid=np.where(eligible,face*paid_fraction,0.)
            loss=np.where(eligible,face*loss_fraction,0.)
            self.add(old_tag,paid,6)
            self.add(old_tag,loss,7)
            paid_total+=paid
            face[:]=np.maximum(0.,face-paid-loss)
            # Resolved claims have no future legal payments, including roundoff dust.
            face[m.resolved[:,L.buy]]=0.
            age[:]=np.where(estate,-1,age-1)
            if np.any(face>1e-12):
                remaining.append((face,age,old_tag))
        self.book=remaining
        outstanding=sum((face for face,_,_ in self.book),start=np.zeros_like(early))
        for discrepancy in (early_cash-flow["early_cash"],paid_total-flow["paid_trade"],
                            outstanding-m.ledger.sum(2)-m.estate_trade):
            self.max_residual=max(self.max_residual,float(np.abs(discrepancy).max()))
        if self.max_residual>=1e-6:
            raise ArithmeticError(f"Trade-receipt attribution discrepancy {self.max_residual}")
