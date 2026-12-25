"""Same-period D45 contracts with per-customer intent and protected processing cash."""
import numpy as np

from market import DISCOUNT, EARLY, EPS, PRICE, Q, TERM, UPFRONT, proportional_scale
from market_factorial.economy import BUYERS, LAYERS, SELLERS, TOL, ration, safe_ratio
from market_factorial.model import BOOK_SCALE, LOCAL, Decision
from market_factorial.opening_finance import OpeningMarket


# Appended to the original private observation; middle-firm order columns are bilateral.
EXTRA_FIELDS = ("locked_cash", "free_cash", "intent_C1", "intent_C2",
                "raw_from_X1", "raw_from_X2", "made_for_orders")
ROLE_BASE = {"intent": "middle", "confirm": "middle", "assembly": "operations",
             "finance": "operations"}


class PhaseView:
    """Adapt the archived role-specific information set to each real decision."""
    def __init__(self, market, policy):
        self.policy = policy
        self.needs_obs = getattr(policy, "needs_obs", False)
        self.decision = Decision(market, self)
        self.phase = None

    def choose(self, phase, eligible=None):
        self.phase = phase
        return self.decision.act(ROLE_BASE.get(phase, phase), eligible)

    def refresh_private(self, market):
        # Public disclosures stay at the opening date. Update only each firm's own book.
        if self.decision.base is None:
            return
        start = market.shared_width
        book_end = start + len(BOOK_SCALE)
        own = self.decision.base[1:]
        own[:, :, start:book_end] = np.arcsinh((market.book()/BOOK_SCALE).transpose(1, 0, 2))
        own[:, :, book_end:book_end+2] = np.arcsinh(market.stock.transpose(1, 0, 2)/2)
        local_debt = market.ledger[:, LOCAL[1:], :].transpose(1, 0, 2, 3)
        own[:, :, -12:] = np.arcsinh(local_debt.reshape(8, market.n, 12)/8)

    def act(self, base, market, ids, obs, mask):
        phase = self.phase
        if obs is not None:
            obs = np.concatenate((obs, market.private_extension(ids)), axis=-1)
        if phase in ("intent", "confirm", "assembly"):
            if phase == "assembly":
                rows, columns = slice(0, 2), [1]
            else:
                rows = slice(None)
                columns = [0, 1, 2, 3] if phase == "intent" else [0, 2]
            valid = mask[rows][:, :, columns].copy()
            if phase == "confirm":
                sellable = market.stock[:, 2:6, 1] + np.minimum(
                    market.stock[:, 2:6, 0], market.locked[:, 2:6]/market.cost[2:6])
                valid &= (market.intent.transpose(2, 0, 1) > EPS) & (sellable.T[:, :, None] > EPS)
            action, _ = self.policy.act(phase, market, ids[rows],
                                        None if obs is None else obs[rows], valid)
            width = 14 if base == "middle" else 2
            full = np.zeros((len(ids), market.n, width))
            full[rows][:, :, columns] = action * valid
            return full, np.zeros((len(ids), market.n, 2 if base == "middle" else 0), int)
        if phase in ("middle", "finance", "operations"):
            mask = mask.copy()
            if phase == "middle":
                mask[:, :, :4] = False
            elif phase == "finance":
                mask[:, :, 1] = False
            else:
                mask[:, :, 0] = False
                mask[:2, :, 1] = False
        actions, terms = self.policy.act(phase, market, ids, obs, mask)
        return actions * mask[:, :, :actions.shape[-1]], terms


class SpotMarket(OpeningMarket):
    def __init__(self, cfg, count):
        super().__init__(cfg, count)
        self.locked = np.zeros_like(self.cash)
        self.intent = np.zeros((count, 2, 4))
        self.received_raw = np.zeros((count, 4, 2))
        self.made_orders = np.zeros_like(self.cash)

    def private_extension(self, ids):
        firms = np.maximum(0, np.asarray(ids)-1)
        out = np.zeros((len(ids), self.n, len(EXTRA_FIELDS)), dtype=np.float32)
        if ids[0] == 0:
            return out
        out[:, :, 0] = self.locked[:, firms].T/6
        out[:, :, 1] = (self.cash[:, firms]-self.locked[:, firms]).T/6
        out[:, :, 6] = self.made_orders[:, firms].T/2
        middle = (firms >= 2) & (firms < 6)
        if middle.any():
            which = firms[middle]-2
            out[middle, :, 2:4] = self.intent[:, :, which].transpose(2, 0, 1)/2
            out[middle, :, 4:6] = self.received_raw[:, which, :].transpose(1, 0, 2)/2
        return np.arcsinh(out)

    def protect(self, wished):
        """Scale both customers together before committing any of the same cash twice."""
        finished = self.stock[:, 2:6, 1]
        cost = self.cost[2:6]
        capacity = finished + self.cash[:, 2:6]/cost
        self.intent[:] = ration(wished, capacity)
        self.locked[:, 2:6] = np.maximum(0, self.intent.sum(1)-finished)*cost
        self.check_cash()

    def check_cash(self):
        if (self.locked < -TOL).any() or (self.cash-self.locked < -TOL).any():
            raise ArithmeticError("Protected or free cash became negative")

    def settle_early_from_free_cash(self):
        discount = 1-self.offers[:, :, DISCOUNT]
        proposed = self.ledger.sum(2)*self.offers[:, :, EARLY]*self.early_accept
        face = np.zeros_like(proposed)
        for i, j, k, l, s, e in LAYERS[:-1]:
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
        unit_cash = (self.offers[:, 8:, PRICE]*self.offers[:, 8:, UPFRONT]).reshape(self.n, 4, 2)
        supply = self.stock[:, 6:, 0] + self.cash[:, 6:]/self.cost[6:]
        budget = np.maximum(0, self.cash[:, 2:6]-self.locked[:, 2:6])
        filled = np.zeros_like(willing)
        # Each round exhausts a buyer's budget, a seller's stock/capacity or an order.
        for _ in range(8):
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
        make = np.maximum(0, outgoing-self.stock[:, 6:, 0])
        self.made_orders[:, 6:] = make
        self.cash[:, 6:] -= make*self.cost[6:]
        self.stock[:, 6:, 0] += make-outgoing
        money = filled*unit_cash
        self.cash[:, 2:6] -= money.sum(2)
        self.cash[:, 6:] += money.sum(1)
        self.stock[:, 2:6, 0] += filled.sum(2)
        self.received_raw[:] = filled
        self.check_cash()
        return filled

    def clear_parts(self, willing, assembly_target):
        """Reserve affordable paired A/B inputs and assembly cost as in the D45 market."""
        unit_cash = (self.offers[:, :8, PRICE]*self.offers[:, :8, UPFRONT]).reshape(self.n, 2, 4)
        finished = self.stock[:, 2:6, 1]
        available = finished + np.minimum(self.stock[:, 2:6, 0], self.locked[:, 2:6]/self.cost[2:6])
        supply = available.copy()
        cash = self.cash[:, :2].copy()
        held = self.stock[:, :2].copy()
        cc = self.cost[0]
        filled = np.zeros_like(willing)
        for _ in range(8):
            rest = np.minimum(np.maximum(0, willing-filled), supply[:, None, :])
            by_type = rest.reshape(self.n, 2, 2, 2)
            totals = by_type.sum(3)
            prices = safe_ratio((rest*unit_cash).reshape(self.n, 2, 2, 2).sum(3), totals)
            feasible = np.minimum(assembly_target, (held+totals).min(2))
            feasible = np.minimum(feasible, cash/cc)
            feasible = np.minimum(feasible, ((cash[:, :, None]+prices*held)/(cc+prices)).min(2))
            feasible = np.maximum(0., np.minimum(feasible, (cash+(prices*held).sum(2))/(cc+prices.sum(2))))
            need = np.maximum(0, feasible[:, :, None]-held)
            priority = (by_type*safe_ratio(need, totals)[:, :, :, None]).reshape(self.n, 2, 4)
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
            held += part.reshape(self.n, 2, 2, 2).sum(3)
            if not ((rest-part > EPS) & (supply[:, None, :] > EPS)
                    & ((cash[:, :, None] > EPS) | (unit_cash == 0))).any():
                break
        outgoing = filled.sum(1)
        make = np.maximum(0., outgoing-finished)
        expense = make*self.cost[2:6]
        if (expense-self.locked[:, 2:6] > TOL).any():
            raise ArithmeticError("Confirmed manufacturing exceeded protected cash")
        self.made_orders[:, 2:6] = make
        self.stock[:, 2:6, 0] -= make
        finished += make-outgoing
        self.cash[:, 2:6] -= expense
        self.locked[:, 2:6] -= expense
        self.check_cash()
        self.locked.fill(0.)
        self.cash[:, 2:6] += (filled*unit_cash).sum(1)
        core = np.maximum(0., np.minimum(assembly_target, np.minimum(held.min(2), cash/cc)))
        self.made_orders[:, :2] = core
        self.stock[:, :2] = held-core[:, :, None]
        self.cash[:, :2] = cash-cc*core
        self.check_cash()
        return filled

    def build_extra_stock(self, targets):
        # The legacy operations action is a total production target. Only its excess
        # over already manufactured quantities is eligible for additional inventory.
        wanted = np.maximum(0., targets-self.made_orders)
        extra = np.zeros_like(wanted)
        extra[:, 2:6] = np.minimum(wanted[:, 2:6], np.minimum(
            self.stock[:, 2:6, 0], self.cash[:, 2:6]/self.cost[2:6]))
        extra[:, 6:] = np.minimum(wanted[:, 6:], self.cash[:, 6:]/self.cost[6:])
        np.maximum(extra, 0., out=extra)
        self.stock[:, 2:6, 0] -= extra[:, 2:6]
        self.stock[:, 2:6, 1] += extra[:, 2:6]
        self.stock[:, 6:, 0] += extra[:, 6:]
        self.cash -= extra*self.cost
        self.check_cash()
        if (self.stock < -TOL).any():
            raise ArithmeticError("Negative goods balance")
        np.maximum(self.stock, 0., out=self.stock)
        return extra

    def trade(self, view):
        actions, terms = view.choose("core")
        for c in range(2):
            self.offer(slice(4*c, 4*c+4), actions[c].reshape(self.n, 4, 5), terms[c])
        plan, _ = view.choose("assembly")
        target = plan[:2, :, 1].T*self.cfg["assembly_capacity"]

        a, _ = view.choose("intent")
        wished = self.offers[:, :8, Q].reshape(self.n, 2, 4)*a[:, :, :4:2].transpose(1, 2, 0)
        self.early_accept[:, :8] = a[:, :, 1:4:2].transpose(1, 2, 0).reshape(self.n, 8)
        self.protect(wished)
        held = self.locked[:, 2:6].copy()
        free_initial = (self.cash[:, 2:6]-held).copy()
        a, terms = view.choose("middle")
        for j in range(4):
            self.offer(slice(8+2*j, 10+2*j), a[j, :, 4:14].reshape(self.n, 2, 5), terms[j])
        a, _ = view.choose("source")
        raw_order = self.offers[:, 8:, Q].reshape(self.n, 4, 2)
        raw_willing = raw_order*a[:, :, ::2].transpose(1, 2, 0)
        self.early_accept[:, 8:] = a[:, :, 1::2].transpose(1, 2, 0).reshape(self.n, 8)
        early, due_early = self.settle_early_from_free_cash()
        free_buy = np.maximum(0, self.cash[:, 2:6]-held)
        raw_start_capacity = self.stock[:, 6:, 0]+self.cash[:, 6:]/self.cost[6:]
        unit_cash = (self.offers[:, 8:, PRICE]*self.offers[:, 8:, UPFRONT]).reshape(self.n, 4, 2)
        raw_bill = (raw_willing*unit_cash).sum(2)
        raw = self.clear_raw(raw_willing)
        self.accept[:, 8:] = safe_ratio(raw.reshape(self.n, 8), self.offers[:, 8:, Q])
        view.refresh_private(self)
        a, _ = view.choose("confirm")
        willing = self.intent*a[:, :, :4:2].transpose(1, 2, 0)
        parts = self.clear_parts(willing, target)
        self.accept[:, :8] = safe_ratio(parts.reshape(self.n, 8), self.offers[:, :8, Q])
        view.refresh_private(self)
        a, _ = view.choose("operations")
        goals = a[:, :, 1].T.copy()
        goals[:, 6:] *= 2
        extra = self.build_extra_stock(goals)
        delivered = np.concatenate((parts.reshape(self.n, 8), raw.reshape(self.n, 8)), axis=1)
        produced = self.made_orders+extra
        face = delivered*self.offers[:, :, PRICE]*(1-self.offers[:, :, UPFRONT])
        issued = face[:, :, None]*(self.offers[:, :, TERM, None] == self.terms)
        info = dict(preaccepted=self.intent.reshape(self.n, 8).copy(), raw_willing=raw_willing.reshape(self.n, 8),
                    parts_willing=willing.reshape(self.n, 8), locked_at_intent=held, free_at_intent=free_initial,
                    free_at_purchase=free_buy, raw_willing_cash=raw_bill, raw_capacity=raw_start_capacity,
                    extra_produced=extra, made_for_orders=self.made_orders.copy(), issued=face)
        return early, due_early, produced, delivered, issued, info

    def step(self, policy, price):
        opening_cash = self.cash.copy()
        opening_face = self.ledger.sum(2)+self.estate_trade
        opening_bank = self.principal+self.estate_p
        due = self.ledger[:, :, 0].copy()
        equity_open = self.equity()
        gap = self.principal*(1+self.old_rate)+due@BUYERS-opening_cash-due@SELLERS
        for a in (self.offers,self.accept,self.early_accept,self.rate,self.line,self.divcap,self.current_price,
                  self.intent,self.received_raw,self.made_orders):
            a.fill(0.)
        if np.any(self.locked):
            raise ArithmeticError("Processing reserve carried across a period")
        view = PhaseView(self, policy)
        a, _ = view.choose("bank")
        self.bank_quotes(a[0])
        eligible = self.trading.copy()
        a, _ = view.choose("exit", eligible)
        voluntary = eligible & (a[:, :, 0].T > .5)
        self.trading &= ~voluntary
        self.line *= self.trading
        a, _ = view.choose("finance")
        draws = np.clip(a[:, :, 0].T, 0., 1.)*self.line
        self.cash += draws
        view.refresh_private(self)

        early, due_early, produced, delivered, issued, info = self.trade(view)
        sales = produced[:, :2]*price[:, None]
        self.cash[:, :2] += sales
        self.current_price[:] = price
        flows = self.settle(voluntary, draws, issued)
        next_due = self.ledger[:, :, 0]
        loan = self.principal*(1+self.old_rate)
        reserve = np.maximum(0., loan+next_due@BUYERS-self.cfg["next_receivables_reserve_credit"]*(next_due@SELLERS))
        earned = self.cash+self.inventory_values()+self.ledger.sum(2)@(SELLERS-BUYERS)-loan-self.initial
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
        received = trade_cash@SELLERS+flows["inventory_sale"]
        received[:, :2] += sales
        purchase = trade_cash@BUYERS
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
        reward = np.column_stack((bank,gain))
        flows.update(info, voluntary=voluntary,eligible=eligible,opening_gap=gap,dividends=dividends,payout=payout,
                     gain=gain,bank=bank,draws=draws,equity_open=equity_open,equity_close=equity_close,
                     produced=produced,delivered=delivered,accepted=accepted,ordered=self.offers[:, :, Q].copy(),
                     cash_on_delivery=cod,accounting_error=float(err))
        return reward, terminal, flows
