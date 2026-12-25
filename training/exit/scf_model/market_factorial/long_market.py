"""One to three suppliers per type, using the D45 same-period cash and goods ledger."""
import numpy as np

from market import DISCOUNT, EARLY, EPS, PRICE, Q, TERM, UPFRONT, proportional_scale
from market_factorial.economy import Market as OriginalMarket, TOL, ration, safe_ratio
from market_factorial.long_layout import Layout
from market_factorial.long_observation import Observation


class Market(OriginalMarket):
    def __init__(self, cfg, count):
        self.config, self.cfg, self.n = cfg, cfg["market"], count
        self.k = cfg["copies"]
        self.layout = layout = Layout(self.k)
        firms, edges = layout.firms, layout.edges
        self.present = np.ones(firms, bool)
        self.cap = self.k*self.cfg["bank_principal_cap"]
        self.initial = np.repeat(self.cfg["initial_cash"], self.k)
        self.fixed0 = np.repeat(self.cfg["fixed_assets"], self.k)
        self.external_exit_pending = False
        if cfg.get("active_cores", self.k) != self.k:
            if self.k != 3 or cfg["active_cores"] != 2:
                raise ValueError("The intervention uses two active core firms in the three-copy layout")
            self.disable_future_core()
        self.cost = np.repeat(self.cfg["unit_cost"], self.k)
        v = self.cfg["stock_values"]
        self.stock_values = np.repeat([[v[0],v[1]], [v[2],v[4]], [v[3],v[5]], [v[6],0]], self.k, axis=0)
        self.price_caps = np.repeat(np.array(self.cfg["price_caps"])[[0,2]], layout.block)
        self.terms = np.asarray(self.cfg["trade_terms"], int)
        self.cash = np.zeros((count, firms))
        self.fixed = np.zeros_like(self.cash)
        self.stock = np.zeros((count, firms, 2))
        self.ledger = np.zeros((count, edges, len(self.terms)))
        self.principal, self.old_rate, self.estate_p, self.estate_i = (np.zeros_like(self.cash) for _ in range(4))
        self.estate_trade = np.zeros((count, edges))
        self.trading = np.zeros_like(self.cash, dtype=bool)
        self.resolved = np.ones_like(self.trading)
        self.history = np.zeros((count, 4, edges, 8))
        self.credit_history = np.zeros((count, 4, firms, 3))
        self.prices = np.zeros((count, 4))
        self.prior = np.zeros((count, firms, 5))
        self.age = np.zeros(count, int)
        self.offers = np.zeros((count, edges, 6))
        self.accept = np.zeros((count, edges))
        self.early_accept = np.zeros_like(self.accept)
        self.line, self.rate, self.divcap = (np.zeros_like(self.cash) for _ in range(3))
        self.current_price = np.zeros(count)
        self.locked = np.zeros_like(self.cash)
        self.intent = np.zeros((count, self.k, 2*self.k))
        self.received_raw = np.zeros((count, 2*self.k, self.k))
        self.made_orders = np.zeros_like(self.cash)
        self.reset(np.ones(count, bool))

    def disable_future_core(self):
        """Retire C3 in future resets without erasing its outstanding estate."""
        self.present[2] = False
        self.initial[2] = 0.
        self.fixed0[2] = 0.

    def schedule_core_exit(self):
        if self.k != 3 or not self.present[2]:
            raise ValueError("C3 has already been removed or is outside this layout")
        self.external_exit_pending = True

    def mask_fixture(self):
        """Synthetic teaching fixtures may set rows in bulk; remove absent companies."""
        if self.present.all():
            return
        absent = ~self.present
        inactive_edge = absent[self.layout.buy] | absent[self.layout.sell]
        self.trading[:, absent] = False
        self.resolved[:, absent] = True
        for field in (self.cash, self.fixed, self.stock, self.principal, self.old_rate,
                      self.estate_p, self.estate_i, self.prior):
            field[:, absent] = 0
        self.ledger[:, inactive_edge] = 0
        self.estate_trade[:, inactive_edge] = 0
        self.history[:, :, inactive_edge] = 0
        self.credit_history[:, :, absent] = 0

    def book(self):
        return np.concatenate((self.cash[:,:,None],self.inventory_values()[:,:,None],self.fixed[:,:,None],
                               self.layout.sellers.T@self.ledger,self.layout.buyers.T@self.ledger,self.principal[:,:,None],
                               (self.principal*(1+self.old_rate))[:,:,None],self.prior,
                               np.broadcast_to((self.cost*self.present)[None,:,None],(self.n,self.layout.firms,1))),axis=2)

    def equity(self):
        cfg=self.cfg
        assets=np.maximum(0.,self.cash+cfg["inventory_recovery"]*self.inventory_values()+cfg["fixed_recovery"]*self.fixed)
        debts=self.principal*(1+self.old_rate)+self.estate_p+self.estate_i
        trade=self.ledger.sum(axis=2)+self.estate_trade
        value=np.zeros_like(assets)
        for i,j,k,l,s,e in self.layout.layers:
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
            +c["collateral_receivables"]*(face@self.layout.sellers)+c["collateral_fixed"]*self.fixed-c["payables_deduction"]*(face@self.layout.buyers)-self.principal)

    def bank_quotes(self,a):
        free=np.maximum(0.,self.cap-(self.principal+self.estate_p).sum(1))
        requested=self.borrowing_base()*a[:,:self.layout.firms]
        self.line[:]=requested*proportional_scale(free,requested.sum(1))[:,None]
        self.rate[:]=a[:,self.layout.firms:]*self.cfg["max_contract_rate"]*self.trading

    def offer(self,edges,a,terms):
        o=self.offers
        o[:,edges,Q]=a[:,:,0]
        o[:,edges,PRICE]=a[:,:,1]*self.price_caps[edges]
        o[:,edges,UPFRONT]=a[:,:,2]
        o[:,edges,EARLY]=a[:,:,3]
        o[:,edges,DISCOUNT]=a[:,:,4]*self.cfg["max_early_discount"]
        o[:,edges,TERM]=self.terms[terms]*self.trading[:,self.layout.buy[edges]]*self.trading[:,self.layout.sell[edges]]

    def settle(self,voluntary,draws,issued):
        due=self.ledger[:,:,0].copy(); pending=self.ledger.sum(2)+issued.sum(2)
        future=issued.copy(); future[:,:,:-1]+=self.ledger[:,:,1:]
        old=self.principal.copy(); interest=old*self.old_rate
        inventory=self.inventory_values()*self.cfg["inventory_recovery"]
        forced=np.zeros_like(self.trading)
        paid_p,paid_i,loss,surplus,sold_i,sold_f,floor=(np.zeros_like(self.cash) for _ in range(7))
        paid,due_paid,writeoff=(np.zeros_like(due) for _ in range(3))
        incoming=np.zeros_like(self.cash)
        for i,j,k,l,s,e in self.layout.layers:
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


    def protect(self, wished):
        """Scale both customers together before committing any of the same cash twice."""
        finished = self.stock[:, self.layout.middle, 1]
        cost = self.cost[self.layout.middle]
        capacity = finished + self.cash[:, self.layout.middle]/cost
        self.intent[:] = ration(wished, capacity)
        self.locked[:, self.layout.middle] = np.maximum(0, self.intent.sum(1)-finished)*cost
        self.check_cash()

    def check_cash(self):
        if (self.locked < -TOL).any() or (self.cash-self.locked < -TOL).any():
            raise ArithmeticError("Protected or free cash became negative")

    def settle_early_from_free_cash(self):
        discount = 1-self.offers[:, :, DISCOUNT]
        proposed = self.ledger.sum(2)*self.offers[:, :, EARLY]*self.early_accept
        face = np.zeros_like(proposed)
        for i, j, k, l, s, e in self.layout.layers[:-1]:
            shape = (self.n, j-i, e-s)
            wanted = (proposed[:, k:l]*discount[:, k:l]).reshape(shape)
            free = self.cash[:, i:j]-self.locked[:, i:j]
            scale = proportional_scale(free, wanted.sum(2))
            payment = wanted*scale[:, :, None]
            self.cash[:, i:j] -= payment.sum(2)
            self.cash[:, s:e] += payment.sum(1)
            face[:, k:l] = (proposed[:, k:l].reshape(shape)*scale[:, :, None]).reshape(self.n, -1)
        self.check_cash()
        remaining = face.copy()
        due_retired = np.minimum(remaining, self.ledger[:, :, 0])
        for term in range(len(self.terms)):
            used = np.minimum(remaining, self.ledger[:, :, term])
            self.ledger[:, :, term] -= used
            remaining -= used
        return face, due_retired

    def clear_raw(self, willing):
        unit_cash = (self.offers[:, self.layout.block:, PRICE]*self.offers[:, self.layout.block:, UPFRONT]).reshape(self.n, 2*self.k, self.k)
        supply = self.stock[:, self.layout.source, 0] + self.cash[:, self.layout.source]/self.cost[self.layout.source]
        budget = np.maximum(0, self.cash[:, self.layout.middle]-self.locked[:, self.layout.middle])
        filled = np.zeros_like(willing)
        # Each round exhausts a buyer's budget, a seller's stock/capacity or an order.
        for _ in range(max(8, 4*self.k)):
            rest = np.maximum(0, willing-filled)*(supply[:, None, :] > EPS)
            scale = proportional_scale(budget, (rest*unit_cash).sum(2))[:, :, None]
            affordable = rest*np.where(unit_cash > 0, scale, 1.)
            part = ration(affordable, supply)
            if not (part > 0).any():
                break
            filled += part
            supply = np.maximum(0, supply-part.sum(1))
            budget = np.maximum(0, budget-(part*unit_cash).sum(2))
            if not ((rest-part > EPS) & (supply[:, None, :] > EPS)
                    & ((budget[:, :, None] > EPS) | (unit_cash == 0))).any():
                break
        outgoing = filled.sum(1)
        make = np.maximum(0, outgoing-self.stock[:, self.layout.source, 0])
        self.made_orders[:, self.layout.source] = make
        self.cash[:, self.layout.source] -= make*self.cost[self.layout.source]
        self.stock[:, self.layout.source, 0] += make-outgoing
        money = filled*unit_cash
        self.cash[:, self.layout.middle] -= money.sum(2)
        self.cash[:, self.layout.source] += money.sum(1)
        self.stock[:, self.layout.middle, 0] += filled.sum(2)
        self.received_raw[:] = filled
        self.check_cash()
        return filled

    def clear_parts(self, willing, assembly_target):
        """Reserve affordable paired A/B inputs and assembly cost as in the D45 market."""
        unit_cash = (self.offers[:, :self.layout.block, PRICE]*self.offers[:, :self.layout.block, UPFRONT]).reshape(self.n, self.k, 2*self.k)
        finished = self.stock[:, self.layout.middle, 1]
        available = finished + np.minimum(self.stock[:, self.layout.middle, 0], self.locked[:, self.layout.middle]/self.cost[self.layout.middle])
        supply = available.copy()
        cash = self.cash[:, self.layout.core].copy()
        held = self.stock[:, self.layout.core].copy()
        cc = self.cost[0]
        filled = np.zeros_like(willing)
        for _ in range(max(8, 4*self.k)):
            rest = np.minimum(np.maximum(0, willing-filled), supply[:, None, :])
            by_type = rest.reshape(self.n, self.k, 2, self.k)
            totals = by_type.sum(3)
            prices = safe_ratio((rest*unit_cash).reshape(self.n, self.k, 2, self.k).sum(3), totals)
            feasible = np.minimum(assembly_target, (held+totals).min(2))
            feasible = np.minimum(feasible, cash/cc)
            feasible = np.minimum(feasible, ((cash[:, :, None]+prices*held)/(cc+prices)).min(2))
            feasible = np.maximum(0., np.minimum(feasible, (cash+(prices*held).sum(2))/(cc+prices.sum(2))))
            need = np.maximum(0, feasible[:, :, None]-held)
            priority = (by_type*safe_ratio(need, totals)[:, :, :, None]).reshape(self.n, self.k, 2*self.k)
            extra = np.maximum(0., rest-priority)
            residual = np.maximum(0., cash-cc*feasible-(priority*unit_cash).sum(2))
            scale = proportional_scale(residual, (extra*unit_cash).sum(2))
            request = priority + extra*np.where(unit_cash > 0, scale[:, :, None], 1.)
            part = ration(request, supply)
            if not (part > 0).any():
                break
            filled += part
            supply = np.maximum(0, supply-part.sum(1))
            cash = np.maximum(0, cash-(part*unit_cash).sum(2))
            held += part.reshape(self.n, self.k, 2, self.k).sum(3)
            if not ((rest-part > EPS) & (supply[:, None, :] > EPS)
                    & ((cash[:, :, None] > EPS) | (unit_cash == 0))).any():
                break
        outgoing = filled.sum(1)
        make = np.maximum(0., outgoing-finished)
        expense = make*self.cost[self.layout.middle]
        if (expense-self.locked[:, self.layout.middle] > TOL).any():
            raise ArithmeticError("Confirmed manufacturing exceeded protected cash")
        self.made_orders[:, self.layout.middle] = make
        self.stock[:, self.layout.middle, 0] -= make
        finished += make-outgoing
        self.cash[:, self.layout.middle] -= expense
        self.locked[:, self.layout.middle] -= expense
        self.check_cash()
        self.locked.fill(0.)
        self.cash[:, self.layout.middle] += (filled*unit_cash).sum(1)
        core = np.maximum(0., np.minimum(assembly_target, np.minimum(held.min(2), cash/cc)))
        self.made_orders[:, self.layout.core] = core
        self.stock[:, self.layout.core] = held-core[:, :, None]
        self.cash[:, self.layout.core] = cash-cc*core
        self.check_cash()
        return filled

    def build_extra_stock(self, targets):
        # The legacy operations action is a total production target. Only its excess
        # over already manufactured quantities is eligible for additional inventory.
        wanted = np.maximum(0., targets-self.made_orders)
        extra = np.zeros_like(wanted)
        extra[:, self.layout.middle] = np.minimum(wanted[:, self.layout.middle], np.minimum(
            self.stock[:, self.layout.middle, 0], self.cash[:, self.layout.middle]/self.cost[self.layout.middle]))
        extra[:, self.layout.source] = np.minimum(wanted[:, self.layout.source], self.cash[:, self.layout.source]/self.cost[self.layout.source])
        np.maximum(extra, 0., out=extra)
        self.stock[:, self.layout.middle, 0] -= extra[:, self.layout.middle]
        self.stock[:, self.layout.middle, 1] += extra[:, self.layout.middle]
        self.stock[:, self.layout.source, 0] += extra[:, self.layout.source]
        self.cash -= extra*self.cost
        self.check_cash()
        if (self.stock < -TOL).any():
            raise ArithmeticError("Negative goods balance")
        np.maximum(self.stock, 0., out=self.stock)
        return extra


    def trade(self, view):
        k, middle, source = self.k, self.layout.middle, self.layout.source
        block, n = self.layout.block, self.n
        actions, terms = view.choose("core")
        for buyer in range(k):
            edges = slice(2*k*buyer, 2*k*(buyer+1))
            self.offer(edges, actions[buyer].reshape(n, 2*k, 5), terms[buyer])
        assembly, _ = view.choose("assembly")
        target = assembly[:, :, 0].T*self.cfg["assembly_capacity"]
        intent, _ = view.choose("intent")
        wished = self.offers[:, :block, Q].reshape(n, k, 2*k)*intent[:, :, ::2].transpose(1,2,0)
        self.early_accept[:, :block] = intent[:, :, 1::2].transpose(1,2,0).reshape(n, block)
        self.protect(wished)
        held = self.locked[:, middle].copy()
        free_initial = (self.cash[:, middle]-held).copy()
        actions, terms = view.choose("middle")
        for buyer in range(2*k):
            edges = slice(block+k*buyer, block+k*(buyer+1))
            self.offer(edges, actions[buyer, :, 2*k:].reshape(n,k,5), terms[buyer])
        actions, _ = view.choose("source")
        orders = self.offers[:, block:, Q].reshape(n, 2*k, k)
        raw_willing = orders*actions[:, :, ::2].transpose(1,2,0)
        self.early_accept[:, block:] = actions[:, :, 1::2].transpose(1,2,0).reshape(n,block)
        early, due_early = self.settle_early_from_free_cash()
        free_buy = np.maximum(0, self.cash[:, middle]-held)
        raw_start_capacity = self.stock[:, source, 0]+self.cash[:, source]/self.cost[source]
        unit_cash = (self.offers[:, block:, PRICE]*self.offers[:, block:, UPFRONT]).reshape(n,2*k,k)
        raw_bill = (raw_willing*unit_cash).sum(2)
        raw = self.clear_raw(raw_willing)
        self.accept[:, block:] = safe_ratio(raw.reshape(n,block), self.offers[:, block:,Q])
        view.refresh_private(self)
        confirm, _ = view.choose("confirm")
        willing = self.intent*confirm.transpose(1,2,0)
        parts = self.clear_parts(willing, target)
        self.accept[:, :block] = safe_ratio(parts.reshape(n,block), self.offers[:, :block,Q])
        view.refresh_private(self)
        actions, _ = view.choose("operations")
        goals = actions[:, :, 1].T.copy()
        goals[:, source] *= 2
        extra = self.build_extra_stock(goals)
        delivered = np.concatenate((parts.reshape(n,block),raw.reshape(n,block)),axis=1)
        produced = self.made_orders+extra
        face = delivered*self.offers[:, :, PRICE]*(1-self.offers[:, :, UPFRONT])
        issued = face[:, :, None]*(self.offers[:, :, TERM, None] == self.terms)
        info = dict(preaccepted=self.intent.reshape(n,block).copy(),raw_willing=raw_willing.reshape(n,block),
                    parts_willing=willing.reshape(n,block),locked_at_intent=held,free_at_intent=free_initial,
                    free_at_purchase=free_buy,raw_willing_cash=raw_bill,raw_capacity=raw_start_capacity,
                    extra_produced=extra,made_for_orders=self.made_orders.copy(),issued=face)
        return early, due_early, produced, delivered, issued, info

    def step(self, policy, price):
        opening_cash = self.cash.copy()
        opening_face = self.ledger.sum(2)+self.estate_trade
        opening_bank = self.principal+self.estate_p
        due = self.ledger[:, :, 0].copy()
        equity_open = self.equity()
        gap = self.principal*(1+self.old_rate)+due@self.layout.buyers-opening_cash-due@self.layout.sellers
        for a in (self.offers,self.accept,self.early_accept,self.rate,self.line,self.divcap,self.current_price,
                  self.intent,self.received_raw,self.made_orders):
            a.fill(0.)
        if np.any(self.locked):
            raise ArithmeticError("Processing reserve carried across a period")
        view = Observation(self, policy)
        a, _ = view.choose("bank")
        self.bank_quotes(a[0])
        eligible = self.trading.copy()
        external = np.zeros_like(eligible)
        if self.external_exit_pending:
            external[:, 2] = eligible[:, 2]
            eligible[:, 2] = False
            self.external_exit_pending = False
            self.disable_future_core()
        a, _ = view.choose("exit", eligible)
        voluntary = eligible & (a[:, :, 0].T > .5)
        leaving = voluntary | external
        self.trading &= ~leaving
        self.line *= self.trading
        a, _ = view.choose("finance")
        draws = np.clip(a[:, :, 0].T, 0., 1.)*self.line
        self.cash += draws
        view.refresh_private(self)

        early, due_early, produced, delivered, issued, info = self.trade(view)
        sales = produced[:, self.layout.core]*price[:, None]
        self.cash[:, self.layout.core] += sales
        self.current_price[:] = price
        flows = self.settle(leaving, draws, issued)
        flows["external_exit"] = external
        next_due = self.ledger[:, :, 0]
        loan = self.principal*(1+self.old_rate)
        reserve = np.maximum(0., loan+next_due@self.layout.buyers-self.cfg["next_receivables_reserve_credit"]*(next_due@self.layout.sellers))
        earned = self.cash+self.inventory_values()+self.ledger.sum(2)@(self.layout.sellers-self.layout.buyers)-loan-self.initial
        self.divcap[:] = np.maximum(0., np.minimum(self.cash-reserve, earned))*self.trading
        a, _ = view.choose("dividends")
        dividends = a[:, :, 0].T*self.divcap
        self.cash -= dividends
        payout = dividends+flows["surplus"]
        equity_close = self.equity()
        gain = payout+equity_close-equity_open
        bank = (flows["paid_interest"]-flows["bank_loss"]).sum(1)-self.cfg["funding_cost"]*(opening_bank+draws).sum(1)
        cod = delivered*self.offers[:, :, PRICE]*self.offers[:, :, UPFRONT]
        trade_cash = cod+early*(1-self.offers[:, :, DISCOUNT])+flows["paid_trade"]
        received = trade_cash@self.layout.sellers+flows["inventory_sale"]
        received[:, self.layout.core] += sales
        purchase = trade_cash@self.layout.buyers
        processing = produced*self.cost
        ocf = received-purchase-processing
        ce = (self.cash-opening_cash-draws-ocf-flows["fixed_sale"]-flows["floor"]
              +flows["paid_principal"]+flows["paid_interest"]+payout)
        te = opening_face+issued.sum(2)-early-flows["paid_trade"]-flows["writeoff"]-self.ledger.sum(2)-self.estate_trade
        be = opening_bank+draws-flows["paid_principal"]-flows["bank_loss"]-self.principal-self.estate_p
        accepted = self.offers[:, :, Q]*self.accept
        err = max(np.abs(x).max() for x in (ce,te,be,accepted-delivered))
        if not np.isfinite(err) or err >= 1e-6 or not np.isfinite(gain).all():
            raise ArithmeticError(f"Spot ledger residual {err}")
        hist = np.stack((self.offers[:, :, Q],self.offers[:, :, PRICE],self.offers[:, :, UPFRONT],
                         self.offers[:, :, TERM],accepted,delivered,due,due_early+flows["due_paid"]),axis=2)
        credit = np.stack((draws,flows["paid_principal"],flows["bank_loss"]),axis=2)
        for record, values in ((self.history,hist),(self.credit_history,credit),(self.prices,price)):
            record[:, 1:] = record[:, :-1].copy()
            record[:, 0] = values
        self.prior[:] = np.stack((received,purchase,processing,ocf,produced),axis=2)
        self.age += 1
        terminal = np.column_stack((self.resolved.all(1),self.resolved))
        after_interest = ocf-flows["paid_interest"]
        reward = np.column_stack((bank, payout if self.config["objective"] == "payout" else after_interest))
        flows.update(info, ocf=ocf, ocf_after_interest=after_interest, trade_cash=trade_cash,
                     early_face=early, early_cash=early*(1-self.offers[:, :, DISCOUNT]), voluntary=voluntary,eligible=eligible,opening_gap=gap,dividends=dividends,payout=payout,
                     gain=gain,bank=bank,draws=draws,equity_open=equity_open,equity_close=equity_close,
                     produced=produced,delivered=delivered,accepted=accepted,ordered=self.offers[:, :, Q].copy(),
                     cash_on_delivery=cod,accounting_error=float(err))
        return reward, terminal, flows
