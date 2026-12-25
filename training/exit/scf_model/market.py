"""Vectorized five-player supply-chain market. All accounting uses float64."""
from __future__ import annotations

import numpy as np

FIRMS = ("C", "S1", "S2", "S3")
ROLES = ("Bank",) + FIRMS
BUY = np.array([0, 0, 1, 2])
SELL = np.array([1, 2, 3, 3])
BUYERS = np.eye(4)[BUY]
SELLERS = np.eye(4)[SELL]
STOCK_OWNER = np.eye(4)[[0, 0, 1, 2, 1, 2, 3]]
Q, PRICE, UPFRONT, TERM, EARLY, DISCOUNT = range(6)
EPS = 1e-10


def proportional_scale(budget, requested_cost):
    return np.minimum(1.0, np.maximum(0.0, budget) / np.maximum(requested_cost, EPS))


class Market:
    def __init__(self, cfg, count):
        self.cfg = cfg
        self.n = count
        self.terms = np.asarray(cfg["trade_terms"], dtype=int)
        if np.any(self.terms < 1) or np.unique(self.terms).size != self.terms.size:
            raise ValueError("Invoice maturities must be distinct positive operating periods")
        self.horizon = int(self.terms.max())
        self.window = int(cfg["history_window"])
        self.cost = np.asarray(cfg["unit_cost"])
        self.fixed = np.asarray(cfg["fixed_assets"])
        self.initial = np.asarray(cfg["initial_cash"])
        self.price_caps = np.asarray(cfg["price_caps"])
        self.stock_unit = np.asarray(cfg["stock_values"])
        self.cash = np.empty((count, 4))
        self.stock = np.zeros((count, 7))
        self.ledger = np.zeros((count, 4, self.horizon))
        self.principal = np.zeros((count, 4))
        self.old_rate = np.zeros((count, 4))
        self.history = np.zeros((count, self.window, 4, 8))
        self.credit_history = np.zeros((count, self.window, 4, 3))
        self.prices = np.zeros((count, self.window))
        self.history_valid = np.zeros((count, self.window))
        self.offers = np.zeros((count, 4, 6))
        self.accept = np.zeros((count, 4))
        self.accept_early = np.zeros((count, 4))
        self.line = np.zeros((count, 4))
        self.rate = np.zeros((count, 4))
        self.divcap = np.zeros((count, 4))
        self.current_price = np.zeros(count)
        self.reset(np.ones(count, dtype=bool))

    def reset(self, rows):
        self.cash[rows] = self.initial
        for x in (self.stock, self.ledger, self.principal, self.old_rate, self.history,
                  self.credit_history, self.prices, self.history_valid):
            x[rows] = 0

    def inventory_values(self):
        return (self.stock * self.stock_unit) @ STOCK_OWNER

    def borrowing_base(self):
        c = self.cfg
        bills = self.ledger.sum(axis=2)
        return np.maximum(0, c["collateral_cash"] * self.cash
                          + c["collateral_inventory"] * self.inventory_values()
                          + c["collateral_receivables"] * (bills @ SELLERS)
                          + c["collateral_fixed"] * self.fixed
                          - c["payables_deduction"] * (bills @ BUYERS) - self.principal)

    def bank_quotes(self, action):
        free = np.maximum(0, self.cfg["bank_principal_cap"] - self.principal.sum(axis=1))
        requested = action[:, 4:8] * self.borrowing_base()
        self.line[:] = requested * proportional_scale(free, requested.sum(axis=1))[:, None]
        self.rate[:] = action[:, :4] * self.cfg["max_contract_rate"]

    def put_offer(self, edge, a, term):
        o = self.offers[:, edge]
        o[:, Q] = a[:, 0]
        o[:, PRICE] = a[:, 1] * self.price_caps[edge]
        o[:, UPFRONT] = a[:, 2]
        o[:, TERM] = self.terms[term]
        o[:, EARLY] = a[:, 3]
        o[:, DISCOUNT] = a[:, 4] * self.cfg["max_early_discount"]

    def early_settlement(self):
        """Retire accepted old face values nearest maturity first. Buyers pay downstream first."""
        proposed = self.ledger.sum(axis=2) * self.offers[:, :, EARLY] * self.accept_early
        face = np.zeros_like(proposed)
        for edges in ([0, 1], [2, 3]):
            buyer = BUY[edges]
            seller = SELL[edges]
            discount_factor = 1 - self.offers[:, edges, DISCOUNT]
            desired_cash = proposed[:, edges] * discount_factor
            if edges[0] == 0:
                scale = proportional_scale(self.cash[:, 0], desired_cash.sum(axis=1))[:, None]
            else:
                scale = proportional_scale(self.cash[:, buyer], desired_cash)
            face[:, edges] = proposed[:, edges] * scale
            payment = face[:, edges] * discount_factor
            self.cash += payment @ (SELLERS[edges] - BUYERS[edges])
        remain = face.copy()
        due_retired = np.minimum(face, self.ledger[:, :, 0])
        for k in range(self.horizon):
            used = np.minimum(remain, self.ledger[:, :, k])
            self.ledger[:, :, k] -= used
            remain -= used
        return face, due_retired

    def goods(self, target):
        """Cash-on-delivery prepayments; finished sales revenues arrive after assembly."""
        n = self.n
        delivered = np.zeros((n, 4))
        produced = np.zeros((n, 4))
        accepted = self.offers[:, :, Q] * self.accept
        deposit = self.offers[:, :, PRICE] * self.offers[:, :, UPFRONT]
        # S3 purchases external material/processing services with its own available funds.
        produced[:, 3] = np.minimum(target[:, 3], self.cash[:, 3] / self.cost[3])
        self.cash[:, 3] -= self.cost[3] * produced[:, 3]
        self.stock[:, 6] += produced[:, 3]
        # Each intermediate keeps enough cash to process the inputs it can afford.
        raw = self.stock[:, 2:4]
        cost = self.cost[1:3]
        raw_pre = deposit[:, 2:4]
        middle_cash = self.cash[:, 1:3]
        make = np.minimum.reduce([target[:, 1:3], raw + accepted[:, 2:4],
                                  middle_cash / cost, (middle_cash + raw_pre * raw) / (cost + raw_pre)])
        budget = np.maximum(0.0, middle_cash - cost * make)
        raw_wanted = np.where(raw_pre > EPS, np.minimum(accepted[:, 2:4],
                              budget / np.maximum(raw_pre, EPS)), accepted[:, 2:4])
        raw_goods = raw_wanted * proportional_scale(self.stock[:, 6], raw_wanted.sum(axis=1))[:, None]
        delivered[:, 2:4] = raw_goods
        self.stock[:, 6] -= raw_goods.sum(axis=1)
        self.stock[:, 2:4] += raw_goods
        money = raw_goods * raw_pre
        self.cash[:, 1:3] -= money
        self.cash[:, 3] += money.sum(axis=1)
        produced[:, 1:3] = np.minimum.reduce([target[:, 1:3], self.stock[:, 2:4],
                                              np.maximum(self.cash[:, 1:3], 0) / cost])
        self.cash[:, 1:3] -= produced[:, 1:3] * cost
        self.stock[:, 2:4] -= produced[:, 1:3]
        self.stock[:, 4:6] += produced[:, 1:3]
        # Feasible matched assembly with old parts. The maximum of four affine costs
        # equals c*q + sum(pre_i * max(q - on_hand_i, 0)).
        available = np.minimum(accepted[:, :2], self.stock[:, 4:6])
        core_stock = self.stock[:, :2]
        core_pre = deposit[:, :2]
        cash = self.cash[:, 0]
        cc = self.cost[0]
        material_limit = (core_stock + available).min(axis=1)
        funded = np.minimum(cash / cc, ((cash[:, None] + core_pre * core_stock) /
                                        (cc + core_pre)).min(axis=1))
        funded = np.minimum(funded, (cash + (core_pre * core_stock).sum(axis=1)) /
                            (cc + core_pre.sum(axis=1)))
        assembly = np.maximum(0, np.minimum.reduce([target[:, 0], material_limit, funded]))
        priority = np.maximum(0.0, assembly[:, None] - core_stock)
        extra = np.maximum(0.0, available - priority)
        residual = np.maximum(0.0, cash - cc * assembly - (priority * core_pre).sum(axis=1))
        scale = proportional_scale(residual, (extra * core_pre).sum(axis=1))
        delivered[:, :2] = priority + extra * np.where(core_pre > EPS, scale[:, None], 1)
        payment = delivered[:, :2] * core_pre
        self.cash[:, 0] -= payment.sum(axis=1) + cc * assembly
        self.cash[:, 1:3] += payment
        self.stock[:, 4:6] -= delivered[:, :2]
        self.stock[:, :2] += delivered[:, :2] - assembly[:, None]
        produced[:, 0] = assembly
        self.stock[:] = np.maximum(self.stock, 0)
        new_face = delivered * self.offers[:, :, PRICE] * (1 - self.offers[:, :, UPFRONT])
        new_bills = new_face[:, :, None] * (self.offers[:, :, TERM, None] ==
                                             np.arange(1, self.horizon + 1))
        return produced, delivered, new_bills, material_limit, funded

    def liquidate(self, pending, claims, principal):
        c = self.cfg
        resources = self.cash + self.inventory_values() * c["inventory_recovery"] + self.fixed * c["fixed_recovery"]
        resources = np.maximum(resources, 0)
        external_pool = resources.sum(axis=1)
        bank = np.zeros_like(self.cash)
        remaining = np.zeros_like(self.cash)
        trade = np.zeros_like(pending)
        for firm in range(4):  # C first, intermediates next, S3 last.
            bank[:, firm] = np.minimum(resources[:, firm], claims[:, firm])
            amount = resources[:, firm] - bank[:, firm]
            edges = np.flatnonzero(BUY == firm)
            if edges.size:
                share = proportional_scale(amount, pending[:, edges].sum(axis=1))
                trade[:, edges] = pending[:, edges] * share[:, None]
                amount -= trade[:, edges].sum(axis=1)
                resources += trade[:, edges] @ SELLERS[edges]
            remaining[:, firm] = np.maximum(0, amount)
        principal_paid = np.minimum(principal, bank)
        return principal_paid, bank - principal_paid, remaining, trade, external_pool

    def step(self, policy, price):
        from features import decision
        cash_open = self.cash.sum(axis=1).copy()
        old_p, old_r = self.principal.copy(), self.old_rate.copy()
        due_open = self.ledger[:, :, 0].copy()
        self.offers.fill(0)
        self.accept.fill(0)
        self.accept_early.fill(0)
        self.line.fill(0)
        self.rate.fill(0)
        self.divcap.fill(0)
        self.current_price.fill(0)

        def act(stage):
            ids, obs, active = decision(self, stage)
            return policy.act(stage, self, ids, obs, active)

        a, _ = act("bank")
        self.bank_quotes(a[0])
        a, term = act("core")
        for edge in (0, 1):
            self.put_offer(edge, a[0, :, edge*5:edge*5+5], term[0, :, edge])
        a, term = act("middle")
        for j in (0, 1):
            self.accept[:, j], self.accept_early[:, j] = a[j, :, 0], a[j, :, 1]
            self.put_offer(j + 2, a[j, :, 2:7], term[j, :, 0])
        a, _ = act("source")
        for j in (0, 1):
            self.accept[:, j+2] = a[0, :, j*2]
            self.accept_early[:, j+2] = a[0, :, j*2+1]
        a, _ = act("operations")
        draws = a[:, :, 0].T * self.line
        targets = a[:, :, 1].T.copy()
        targets[:, 0] *= self.cfg["assembly_capacity"]
        targets[:, 3] *= 2  # unit scale for the unbounded source target
        self.cash += draws
        early, due_early = self.early_settlement()
        produced, delivered, issued, material_limit, funded = self.goods(targets)
        self.cash[:, 0] += price * produced[:, 0]
        self.current_price[:] = price
        due = self.ledger[:, :, 0].copy()
        post = self.cash + due @ (SELLERS - BUYERS) - old_p * (1 + old_r)
        short = post < -1e-8
        done = short.any(axis=1)
        pending = self.ledger.sum(axis=2) + issued.sum(axis=2)
        all_p = old_p + draws
        actual_p, actual_i = old_p.copy(), old_p * old_r
        residual_equity = np.zeros_like(old_p)
        liq_trade = np.zeros_like(due)
        liq_res = np.zeros(self.n)
        if done.any():
            lp, li, surplus, paid_trade, pool = self.liquidate(pending, old_p * (1 + old_r) + draws, all_p)
            actual_p[done], actual_i[done], residual_equity[done] = lp[done], li[done], surplus[done]
            liq_trade[done] = paid_trade[done]
            liq_res[done] = (pool - (lp + li + surplus).sum(axis=1))[done]
        loss = np.where(done[:, None], all_p - actual_p, 0)
        funding = self.cfg["funding_cost"] * all_p.sum(axis=1)
        bank_reward = actual_i.sum(axis=1) - funding - loss.sum(axis=1)
        # Roll invoice buckets exactly once, after settling old due amounts.
        future = issued.copy()
        future[:, :, :-1] += self.ledger[:, :, 1:]
        self.ledger[:] = future
        self.principal[:] = draws
        self.old_rate[:] = self.rate
        self.cash[:] = np.maximum(post, 0)
        balance = future.sum(axis=2)
        next_due = future[:, :, 0]
        loan_due = draws * (1 + self.rate)
        reserve = np.maximum(0, loan_due + next_due @ BUYERS -
                             self.cfg["next_receivables_reserve_credit"] * (next_due @ SELLERS))
        earned = self.cash + self.inventory_values() + balance @ (SELLERS-BUYERS) - loan_due - self.initial
        self.divcap[:] = np.maximum(0, np.minimum(self.cash - reserve, earned))
        self.divcap[done] = 0
        a, _ = act("dividends")
        div = a[:, :, 0].T * self.divcap
        self.cash -= div
        cash_res = self.cash.sum(axis=1) - cash_open - draws.sum(axis=1) + produced @ self.cost - price * produced[:, 0]
        cash_res += (old_p * (1+old_r)).sum(axis=1) + div.sum(axis=1)
        rewards = np.column_stack([bank_reward, div + residual_equity])
        paid_due = np.where(done[:, None], due * np.divide(liq_trade, np.maximum(pending, EPS)), due) + due_early
        hist = np.stack([self.offers[:, :, Q], self.offers[:, :, PRICE], self.offers[:, :, UPFRONT],
                         self.offers[:, :, TERM], self.offers[:, :, Q] * self.accept, delivered, due_open, paid_due], axis=2)
        credit = np.stack([draws, actual_p, loss], axis=2)
        for record, item in ((self.history, hist), (self.credit_history, credit),
                             (self.prices, price), (self.history_valid, np.ones(self.n))):
            record[:, 1:] = record[:, :-1].copy()
            record[:, 0] = item
        metrics = dict(output=produced[:, 0], draw=draws.sum(axis=1), repaid=actual_p.sum(axis=1),
                       principal_exposed=np.where(done, all_p.sum(axis=1),old_p.sum(axis=1)),
                       interest=actual_i.sum(axis=1), loss=loss.sum(axis=1), funding=funding,
                       bank_profit=bank_reward, dividends=div, liquidation_equity=residual_equity,
                       draw_by_firm=draws, short=short, target=targets[:, 0],
                       core_order=self.offers[:, :2, Q].mean(axis=1).copy(),
                       core_accepted=(self.offers[:, :2, Q]*self.accept[:, :2]).mean(axis=1),
                       raw_order=self.offers[:, 2:, Q].mean(axis=1).copy(),
                       raw_delivered=delivered[:, 2:].mean(axis=1), parts_delivered=delivered[:, :2].mean(axis=1),
                       core_material=material_limit, core_funded=funded, rate_draw=(self.rate*draws).sum(axis=1),
                       early=early.sum(axis=1), new_face=issued.sum(axis=(1,2)),
                       accounting_error=np.abs(np.where(done, liq_res, cash_res)),
                       core_line=self.line[:, 0].copy(), end_stock=self.stock.copy(),
                       core_cash_shortfall=np.maximum(-post[:,0],0), firm_shortfall=np.maximum(-post,0),
                       offered_qty=self.offers[:, :, Q].copy(), accepted_qty=self.offers[:, :, Q]*self.accept,
                       delivered_qty=delivered, targets=targets, produced_qty=produced,
                       rates=self.rate.copy(), lines=self.line.copy(), draw_terms=old_r,
                       portfolio_end=np.where(done,0,draws.sum(axis=1)))
        if done.any():
            self.reset(done)
        return rewards, done, metrics
