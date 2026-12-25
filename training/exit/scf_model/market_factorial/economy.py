"""One or two firms per product type in the same tiered cash and inventory ledger."""
from pathlib import Path
import json

import numpy as np
from market import PRICE, Q, UPFRONT, TERM, EARLY, DISCOUNT, EPS, proportional_scale

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/market_factorial"
NAMES = ("C1","C2","A1","A2","B1","B2","X1","X2")
BUY = np.repeat(np.arange(6), [4,4,2,2,2,2])
SELL = np.r_[np.tile(np.arange(2,6),2), np.tile([6,7],4)]
BUYERS, SELLERS = np.eye(8)[BUY], np.eye(8)[SELL]
LAYERS = ((0,2,0,8,2,6),(2,6,8,16,6,8),(6,8,16,16,8,8))
LEGACY_FIRMS = [0,2,4,6]
LEGACY_EDGES = [0,2,8,12]
TOL = 1e-8
CELLS = {"A":(1,"payout"),"B":(1,"equity"),"C":(2,"payout"),"D":(2,"equity")}


def setup(cell):
    copies,objective=CELLS[cell]
    base=json.loads((ROOT/"config_middle_cost_1p8.json").read_text(encoding="utf8"))
    return dict(cell=cell,copies=copies,objective=objective,market=base["market"],training=base["training"])


def safe_ratio(x,y):
    return np.divide(x,y,out=np.zeros(np.broadcast_shapes(np.shape(x),np.shape(y))),where=y>0)


def ration(request, stock):
    """Scale all affordable requests for the same seller by a common factor."""
    return request * proportional_scale(stock,request.sum(axis=1))[:,None,:]


class Market:
    def __init__(self,cfg,count):
        self.config=cfg
        self.cfg=cfg["market"]
        self.n=count
        self.present=np.tile(np.arange(2)<cfg["copies"],4)
        self.cap=cfg["copies"]*self.cfg["bank_principal_cap"]
        self.initial=np.repeat(self.cfg["initial_cash"],2)*self.present
        self.fixed0=np.repeat(self.cfg["fixed_assets"],2)*self.present
        self.cost=np.repeat(self.cfg["unit_cost"],2)
        v=self.cfg["stock_values"]
        self.stock_values=np.repeat([[v[0],v[1]],[v[2],v[4]],[v[3],v[5]],[v[6],0]],2,axis=0)
        self.price_caps=np.repeat([self.cfg["price_caps"][0],self.cfg["price_caps"][2]],8)
        self.terms=np.asarray(self.cfg["trade_terms"],int)
        self.cash=np.zeros((count,8))
        self.fixed=np.zeros_like(self.cash)
        self.stock=np.zeros((count,8,2))
        self.ledger=np.zeros((count,16,len(self.terms)))
        self.principal,self.old_rate,self.estate_p,self.estate_i=(np.zeros_like(self.cash) for _ in range(4))
        self.estate_trade=np.zeros((count,16))
        self.trading=np.zeros_like(self.cash,dtype=bool)
        self.resolved=np.ones_like(self.trading)
        self.history=np.zeros((count,4,16,8))
        self.credit_history=np.zeros((count,4,8,3))
        self.prices=np.zeros((count,4))
        self.prior=np.zeros((count,8,5))
        self.age=np.zeros(count,int)
        self.offers=np.zeros((count,16,6)); self.accept=np.zeros((count,16))
        self.early_accept=np.zeros_like(self.accept)
        self.line,self.rate,self.divcap=(np.zeros_like(self.cash) for _ in range(3))
        self.current_price=np.zeros(count)
        self.reset(np.ones(count,bool))

    def reset(self,rows):
        self.cash[rows]=self.initial
        self.fixed[rows]=self.fixed0
        self.trading[rows]=self.present
        self.resolved[rows]=~self.present
        self.age[rows]=0
        for a in (self.stock,self.ledger,self.principal,self.old_rate,self.estate_p,self.estate_i,
                  self.estate_trade,self.history,self.credit_history,self.prices,self.prior):
            a[rows]=0

    def inventory_values(self):
        return (self.stock*self.stock_values).sum(axis=2)

    def book(self):
        return np.concatenate((self.cash[:,:,None],self.inventory_values()[:,:,None],self.fixed[:,:,None],
                               SELLERS.T@self.ledger,BUYERS.T@self.ledger,self.principal[:,:,None],
                               (self.principal*(1+self.old_rate))[:,:,None],self.prior,
                               np.broadcast_to((self.cost*self.present)[None,:,None],(self.n,8,1))),axis=2)

    def equity(self):
        cfg=self.cfg
        assets=np.maximum(0.,self.cash+cfg["inventory_recovery"]*self.inventory_values()+cfg["fixed_recovery"]*self.fixed)
        debts=self.principal*(1+self.old_rate)+self.estate_p+self.estate_i
        trade=self.ledger.sum(axis=2)+self.estate_trade
        value=np.zeros_like(assets)
        for i,j,k,l,s,e in LAYERS:
            available=np.maximum(0.,assets[:,i:j]-debts[:,i:j])
            if e>s:
                claims=trade[:,k:l].reshape(self.n,j-i,e-s)
                total=claims.sum(axis=2)
                fraction=np.minimum(1.,safe_ratio(available,total))
                paid=claims*fraction[:,:,None]
                assets[:,s:e]+=paid.sum(axis=1)
                available-=paid.sum(axis=2)
            value[:,i:j]=np.maximum(0.,available)
        return np.where(self.resolved,0.,value)

    def borrowing_base(self):
        face=self.ledger.sum(axis=2); c=self.cfg
        return self.trading*np.maximum(0.,c["collateral_cash"]*self.cash+c["collateral_inventory"]*self.inventory_values()
            +c["collateral_receivables"]*(face@SELLERS)+c["collateral_fixed"]*self.fixed-c["payables_deduction"]*(face@BUYERS)-self.principal)

    def bank_quotes(self,a):
        free=np.maximum(0.,self.cap-(self.principal+self.estate_p).sum(1))
        requested=self.borrowing_base()*a[:,:8]
        self.line[:]=requested*proportional_scale(free,requested.sum(1))[:,None]
        self.rate[:]=a[:,8:16]*self.cfg["max_contract_rate"]*self.trading

    def offer(self,edges,a,terms):
        o=self.offers
        o[:,edges,Q]=a[:,:,0]
        o[:,edges,PRICE]=a[:,:,1]*self.price_caps[edges]
        o[:,edges,UPFRONT]=a[:,:,2]
        o[:,edges,EARLY]=a[:,:,3]
        o[:,edges,DISCOUNT]=a[:,:,4]*self.cfg["max_early_discount"]
        o[:,edges,TERM]=self.terms[terms]*self.trading[:,BUY[edges]]*self.trading[:,SELL[edges]]

    def early_settlement(self):
        proposed=self.ledger.sum(2)*self.offers[:,:,EARLY]*self.early_accept
        discount=1-self.offers[:,:,DISCOUNT]
        paid_face=np.zeros_like(proposed)
        for i,j,k,l,s,e in LAYERS[:-1]:
            shape=(self.n,j-i,e-s)
            wanted=(proposed[:,k:l]*discount[:,k:l]).reshape(shape)
            scale=proportional_scale(self.cash[:,i:j],wanted.sum(2))
            actual=wanted*scale[:,:,None]
            self.cash[:,i:j]-=actual.sum(2)
            self.cash[:,s:e]+=actual.sum(1)
            paid_face[:,k:l]=(proposed[:,k:l].reshape(shape)*scale[:,:,None]).reshape(self.n,-1)
        remaining=paid_face.copy()
        due_retired=np.minimum(remaining,self.ledger[:,:,0])
        for term in range(len(self.terms)):
            used=np.minimum(remaining,self.ledger[:,:,term])
            self.ledger[:,:,term]-=used
            remaining-=used
        return paid_face,due_retired

    def goods(self,targets):
        produced=np.zeros_like(self.cash); delivered=np.zeros((self.n,16))
        wanted=self.offers[:,:,Q]*self.accept
        pre=self.offers[:,:,PRICE]*self.offers[:,:,UPFRONT]
        source=produced[:,6:8]
        source[:]=np.minimum(targets[:,6:8],self.cash[:,6:8]/self.cost[6:8])
        self.cash[:,6:8]-=source*self.cost[6:8]
        self.stock[:,6:8,0]+=source

        order=wanted[:,8:].reshape(self.n,4,2); deposit=pre[:,8:].reshape(self.n,4,2)
        total=order.sum(2); price=safe_ratio((order*deposit).sum(2),total)
        balances=self.cash[:,2:6]; cost=self.cost[2:6]; raw=self.stock[:,2:6,0]
        make=np.minimum(np.minimum(targets[:,2:6],raw+total),
                        np.minimum(balances/cost,(balances+price*raw)/(cost+price)))
        budget=np.maximum(0.,balances-cost*make)
        allocation=np.zeros_like(order)
        remaining_stock=self.stock[:,6:8,0].copy()
        for iteration in range(5):
            rest=np.maximum(order-allocation,0.)*(remaining_stock[:,None,:]>EPS)
            eligible=rest*proportional_scale(budget,(rest*deposit).sum(2))[:,:,None]
            # A zero-price order can always participate, even if a different order needs cash.
            eligible=np.where(deposit<=EPS,rest,eligible)
            filled=ration(eligible,remaining_stock)
            allocation+=filled
            remaining_stock=np.maximum(0.,remaining_stock-filled.sum(1))
            budget=np.maximum(0.,budget-(filled*deposit).sum(2))
            if self.config["copies"]==1 or not np.any((rest-filled>EPS)&(remaining_stock[:,None,:]>EPS)&(filled.sum(2)[:,:,None]>EPS)): break
        delivered[:,8:]=allocation.reshape(self.n,8)
        raw+=allocation.sum(2)
        self.stock[:,6:8,0]-=allocation.sum(1)
        money=allocation*deposit
        balances-=money.sum(2); self.cash[:,6:8]+=money.sum(1)
        mid=produced[:,2:6]
        mid[:]=np.minimum(np.minimum(targets[:,2:6],raw),np.maximum(balances,0.)/cost)
        self.cash[:,2:6]-=mid*cost; raw-=mid; self.stock[:,2:6,1]+=mid

        order=wanted[:,:8].reshape(self.n,2,4); deposit=pre[:,:8].reshape(self.n,2,4)
        allocation=np.zeros_like(order); remaining_stock=self.stock[:,2:6,1].copy()
        cash=self.cash[:,:2].copy(); held=self.stock[:,:2].copy(); cc=self.cost[0]
        for iteration in range(7):
            avail=np.minimum(np.maximum(order-allocation,0.),remaining_stock[:,None,:])
            by_type=avail.reshape(self.n,2,2,2); totals=by_type.sum(3)
            prices=safe_ratio((avail*deposit).reshape(self.n,2,2,2).sum(3),totals)
            q=np.minimum(np.minimum(targets[:,:2],(held+totals).min(2)),cash/cc)
            q=np.minimum(q,((cash[:,:,None]+prices*held)/(cc+prices)).min(2))
            q=np.maximum(0.,np.minimum(q,(cash+(prices*held).sum(2))/(cc+prices.sum(2))))
            need=np.maximum(0.,q[:,:,None]-held)
            priority=(by_type*safe_ratio(need,totals)[:,:,:,None]).reshape(self.n,2,4)
            extra=np.maximum(0.,avail-priority)
            residual=np.maximum(0.,cash-cc*q-(priority*deposit).sum(2))
            scale=proportional_scale(residual,(extra*deposit).sum(2))
            request=priority+extra*np.where(deposit>EPS,scale[:,:,None],1.)
            filled=ration(request,remaining_stock)
            allocation+=filled; remaining_stock=np.maximum(0.,remaining_stock-filled.sum(1))
            cash=np.maximum(0.,cash-(filled*deposit).sum(2))
            held+=filled.reshape(self.n,2,2,2).sum(3)
            if self.config["copies"]==1 or not np.any((avail-filled>EPS)&(remaining_stock[:,None,:]>EPS)&(filled.sum(2)[:,:,None]>EPS)): break
        delivered[:,:8]=allocation.reshape(self.n,8)
        money=allocation*deposit
        self.stock[:,2:6,1]-=allocation.sum(1)
        self.cash[:,2:6]+=money.sum(1)
        core=produced[:,:2]
        core[:]=np.maximum(0.,np.minimum(np.minimum(targets[:,:2],held.min(2)),cash/cc))
        self.stock[:,:2]=held-core[:,:,None]
        self.cash[:,:2]=cash-cc*core
        self.stock[:]=np.maximum(0.,self.stock)
        issued=delivered*self.offers[:,:,PRICE]*(1-self.offers[:,:,UPFRONT])
        return produced,delivered,issued[:,:,None]*(self.offers[:,:,TERM,None]==self.terms)

    def settle(self,voluntary,draws,issued):
        due=self.ledger[:,:,0].copy(); pending=self.ledger.sum(2)+issued.sum(2)
        future=issued.copy(); future[:,:,:-1]+=self.ledger[:,:,1:]
        old=self.principal.copy(); interest=old*self.old_rate
        inventory=self.inventory_values()*self.cfg["inventory_recovery"]
        forced=np.zeros_like(self.trading)
        paid_p,paid_i,loss,surplus,sold_i,sold_f,floor=(np.zeros_like(self.cash) for _ in range(7))
        paid,due_paid,writeoff=(np.zeros_like(due) for _ in range(3))
        incoming=np.zeros_like(self.cash)
        for i,j,k,l,s,e in LAYERS:
            f=slice(i,j); edges=slice(k,l); cash=self.cash[:,f]; operating=self.trading[:,f]
            out_due=due[:,edges].reshape(self.n,j-i,e-s)
            forced[:,f]=operating&(cash+TOL<old[:,f]+interest[:,f]+out_due.sum(2))
            new=voluntary[:,f]|forced[:,f]; operating&=~new
            estate=~operating&~self.resolved[:,f]
            sold_i[:,f]=inventory[:,f]*new; sold_f[:,f]=self.fixed[:,f]*self.cfg["fixed_recovery"]*new
            cash+=sold_i[:,f]+sold_f[:,f]
            self.stock[:,f]*=~new[:,:,None]; self.fixed[:,f]*=~new
            floor[:,f]=np.maximum(-cash,0.)*new; cash+=floor[:,f]
            ep=self.estate_p[:,f]; ei=self.estate_i[:,f]
            ep+=(old[:,f]+draws[:,f])*new; ei+=interest[:,f]*new
            ppay=np.minimum(np.maximum(cash,0.),ep); ep-=ppay
            paid_p[:,f]=np.where(operating,old[:,f],ppay); cash-=paid_p[:,f]
            ipay=np.minimum(np.maximum(cash,0.),ei); ei-=ipay
            paid_i[:,f]=np.where(operating,interest[:,f],ipay); cash-=paid_i[:,f]
            finished=estate&(incoming[:,f]<=EPS)
            if e>s:
                shape=(self.n,j-i,e-s)
                arrears=self.estate_trade[:,edges].reshape(shape)
                arrears+=pending[:,edges].reshape(shape)*new[:,:,None]
                roll=future[:,edges].reshape(*shape,len(self.terms)); roll*=~new[:,:,None,None]
                part=np.minimum(1.,safe_ratio(np.maximum(cash,0.),arrears.sum(2)))
                from_estate=arrears*part[:,:,None]; arrears-=from_estate
                payments=np.where(operating[:,:,None],out_due,from_estate)
                paid[:,edges]=payments.reshape(self.n,-1)
                due_paid[:,edges]=(out_due*np.where(operating,1.,part)[:,:,None]).reshape(self.n,-1)
                cash-=payments.sum(2); self.cash[:,s:e]+=payments.sum(1)
                writeoff[:,edges]=(arrears*finished[:,:,None]).reshape(self.n,-1)
                arrears*=~finished[:,:,None]
                incoming[:,s:e]=roll.sum(axis=(1,3))+arrears.sum(1)
            loss[:,f]=ep*finished; ep*=~finished; ei*=~finished; self.resolved[:,f]|=finished
            surplus[:,f]=np.maximum(cash,0.)*estate; cash-=surplus[:,f]
        self.ledger[:]=future; self.principal[:]=draws*self.trading; self.old_rate[:]=self.rate*self.trading
        self.cash[:]=np.maximum(0.,self.cash)
        return dict(forced=forced,paid_principal=paid_p,paid_interest=paid_i,bank_loss=loss,surplus=surplus,
                    paid_trade=paid,due_paid=due_paid,writeoff=writeoff,inventory_sale=sold_i,fixed_sale=sold_f,floor=floor)

    def step(self,policy,price):
        from market_factorial.model import Decision
        opening_cash=self.cash.copy(); opening_face=self.ledger.sum(2)+self.estate_trade
        opening_bank=self.principal+self.estate_p; due=self.ledger[:,:,0].copy()
        equity_open=self.equity()
        for a in (self.offers,self.accept,self.early_accept,self.rate,self.line,self.divcap,self.current_price): a.fill(0.)
        dec=Decision(self,policy)
        a,_=dec.act("bank"); self.bank_quotes(a[0])
        gap=self.principal*(1+self.old_rate)+due@BUYERS-self.cash-due@SELLERS
        eligible=self.trading&(gap>TOL)
        a,_=dec.act("exit",eligible)
        vol=eligible&(a[:,:,0].T>.5); self.trading&=~vol; self.line*=self.trading
        a,terms=dec.act("core")
        for c in range(2): self.offer(slice(4*c,4*c+4),a[c].reshape(self.n,4,5),terms[c])
        a,terms=dec.act("middle")
        for m in range(4):
            self.accept[:,[m,m+4]]=a[m,:,0:4:2]
            self.early_accept[:,[m,m+4]]=a[m,:,1:4:2]
            self.offer(slice(8+2*m,10+2*m),a[m,:,4:14].reshape(self.n,2,5),terms[m])
        a,_=dec.act("source")
        for x in range(2):
            self.accept[:,8+x::2]=a[x,:,::2]; self.early_accept[:,8+x::2]=a[x,:,1::2]
        a,_=dec.act("operations")
        draws=a[:,:,0].T*self.line
        targets=a[:,:,1].T.copy()
        targets[:,:2]*=self.cfg["assembly_capacity"]; targets[:,6:]*=2
        self.cash+=draws
        early,due_early=self.early_settlement()
        produced,delivered,issued=self.goods(targets)
        sales=produced[:,:2]*price[:,None]
        self.cash[:,:2]+=sales; self.current_price[:]=price
        f=self.settle(vol,draws,issued)
        next_due=self.ledger[:,:,0]; loan=self.principal*(1+self.old_rate)
        reserve=np.maximum(0.,loan+next_due@BUYERS-self.cfg["next_receivables_reserve_credit"]*(next_due@SELLERS))
        earned=self.cash+self.inventory_values()+self.ledger.sum(2)@(SELLERS-BUYERS)-loan-self.initial
        self.divcap[:]=np.maximum(0.,np.minimum(self.cash-reserve,earned))*self.trading
        a,_=dec.act("dividends"); div=a[:,:,0].T*self.divcap; self.cash-=div
        payout=div+f["surplus"]; equity_close=self.equity(); gain=payout+equity_close-equity_open
        bank=(f["paid_interest"]-f["bank_loss"]).sum(1)-self.cfg["funding_cost"]*(opening_bank+draws).sum(1)
        trade=delivered*self.offers[:,:,PRICE]*self.offers[:,:,UPFRONT]+early*(1-self.offers[:,:,DISCOUNT])+f["paid_trade"]
        received=trade@SELLERS+f["inventory_sale"]; received[:,:2]+=sales
        purchase=trade@BUYERS; processing=produced*self.cost; ocf=received-purchase-processing
        cash_err=self.cash-opening_cash-draws-ocf-f["fixed_sale"]-f["floor"]+f["paid_principal"]+f["paid_interest"]+payout
        trade_err=opening_face+issued.sum(2)-early-f["paid_trade"]-f["writeoff"]-self.ledger.sum(2)-self.estate_trade
        bank_err=opening_bank+draws-f["paid_principal"]-f["bank_loss"]-self.principal-self.estate_p
        err=max(abs(cash_err).max(),abs(trade_err).max(),abs(bank_err).max())
        if not np.isfinite(err) or err>=1e-6 or not np.isfinite(gain).all(): raise ArithmeticError(f"ledger residual {err}")
        accepted=self.offers[:,:,Q]*self.accept
        hist=np.stack((self.offers[:,:,Q],self.offers[:,:,PRICE],self.offers[:,:,UPFRONT],self.offers[:,:,TERM],
                       accepted,delivered,due,due_early+f["due_paid"]),axis=2)
        for rec,item in ((self.history,hist),(self.credit_history,np.stack((draws,f["paid_principal"],f["bank_loss"]),axis=2)),
                         (self.prices,price)):
            rec[:,1:]=rec[:,:-1].copy(); rec[:,0]=item
        self.prior[:]=np.stack((received,purchase,processing,ocf,produced),axis=2)
        self.age+=1
        terminal=np.column_stack((self.resolved.all(1),self.resolved))
        reward=np.column_stack((bank,gain if self.config["objective"]=="equity" else payout))
        f.update(voluntary=vol,eligible=eligible,dividends=div,payout=payout,gain=gain,bank=bank,draws=draws,
                 equity_open=equity_open,equity_close=equity_close,produced=produced,delivered=delivered,
                 ordered=self.offers[:,:,Q].copy(),accepted=accepted,accounting_error=float(err))
        return reward,terminal,f
