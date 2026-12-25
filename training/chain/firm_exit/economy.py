"""Individual firm liquidation with bankruptcy estates and contractual invoice maturities."""
import numpy as np

from features import central as legacy_central, N_CONT, N_CAT
from initial_state_study.full_from_50.observations import decision
from market import BUY, SELL, BUYERS, SELLERS, STOCK_OWNER, PRICE, Q, TERM, UPFRONT, DISCOUNT, EPS, Market, proportional_scale
from operating_cashflow.disclosure_model import StatementMarket

ARMS = ("cashflow", "dividend", "option")
OWNER = STOCK_OWNER.argmax(axis=1)
TOL = 1e-8


class IndividualMarket(StatementMarket):
    """A closed estate can collect cash for former shareholders after its last action."""

    def __init__(self, cfg, count, arm):
        if arm not in ARMS:
            raise ValueError(f"Unknown individual-exit arm {arm}")
        self.arm = arm
        self.trading = np.ones((count, 4), bool)
        self.resolved = np.zeros((count, 4), bool)
        self.estate_principal = np.zeros((count, 4))
        self.estate_interest = np.zeros((count, 4))
        self.estate_trade = np.zeros((count, 4))
        self.age = np.zeros(count, dtype=int)
        super().__init__(cfg, count, "public")
        self.fixed = np.broadcast_to(self.fixed, self.cash.shape).copy()

    def reset(self, rows):
        super().reset(rows)
        self.trading[rows] = True
        self.resolved[rows] = False
        self.age[rows] = 0
        for array in (self.estate_principal, self.estate_interest, self.estate_trade):
            array[rows] = 0
        if self.fixed.ndim == 2:
            self.fixed[rows] = self.cfg["fixed_assets"]

    def estate_state(self):
        return np.concatenate((self.trading, self.resolved, self.estate_principal / 4,
                               self.estate_interest / 4, self.estate_trade / 8), axis=1).astype(np.float32)

    def state(self):
        return np.concatenate((legacy_central(self), self.encoded_statement, self.estate_state()), axis=1)

    def bank_quotes(self, action):
        self.rate[:] = action[:, :4] * self.cfg["max_contract_rate"]
        free = np.maximum(0., self.cfg["bank_principal_cap"] -
                          (self.principal + self.estate_principal).sum(axis=1))
        requested = action[:, 4:8] * self.borrowing_base()
        self.line[:] = requested * proportional_scale(free, requested.sum(axis=1))[:, None]

    def borrowing_base(self):
        return super().borrowing_base() * self.trading

    def act_stage(self, policy, stage, eligible=None):
        ids, obs, mask = decision(self, "operations" if stage == "exit" else stage)
        if stage == "exit":
            mask.fill(False)
            mask[:, :, 0] = (eligible & (self.arm == "option")).T
        elif stage == "bank":
            opened = ((self.principal + self.estate_principal).sum(axis=1) <
                      self.cfg["bank_principal_cap"] - EPS)
            mask[0] &= opened[:, None]
        else:
            mask &= self.trading[:, np.asarray(ids)-1].T[:, :, None]
            edge_live = self.trading[:, BUY] & self.trading[:, SELL]
            for edge in (0, 1):
                if stage == "core":
                    mask[0, :, 5*edge:5*edge+5] &= edge_live[:, edge, None]
                    mask[0, :, N_CONT+edge] &= edge_live[:, edge]
                elif stage == "middle":
                    mask[edge, :, :2] &= edge_live[:, edge, None]
                    mask[edge, :, 2:7] &= edge_live[:, edge+2, None]
                    mask[edge, :, N_CONT] &= edge_live[:, edge+2]
                elif stage == "source":
                    mask[0, :, 2*edge:2*edge+2] &= edge_live[:, edge+2, None]
        extra = np.broadcast_to(self.estate_state(), (len(ids), self.n, 20))
        obs = np.concatenate((obs, self.actor_statements[list(ids)], extra), axis=2)
        actions, terms = policy.act(stage, self, ids, obs, mask)
        return np.where(mask[:, :, :N_CONT], actions, 0.), np.where(mask[:, :, N_CONT:], terms, 0)

    def execute(self, policy, price):
        a, term = self.act_stage(policy, "core")
        for j in (0, 1):
            self.put_offer(j, a[0, :, 5*j:5*j+5], term[0, :, j])
        a, term = self.act_stage(policy, "middle")
        for j in (0, 1):
            self.accept[:, j], self.accept_early[:, j] = a[j, :, 0], a[j, :, 1]
            self.put_offer(j+2, a[j, :, 2:7], term[j, :, 0])
        a, _ = self.act_stage(policy, "source")
        for j in (0, 1):
            self.accept[:, j+2], self.accept_early[:, j+2] = a[0, :, 2*j], a[0, :, 2*j+1]
        a, _ = self.act_stage(policy, "operations")
        draws = a[:, :, 0].T * self.line
        target = a[:, :, 1].T.copy()
        target[:, 0] *= self.cfg["assembly_capacity"]
        target[:, 3] *= 2
        self.cash += draws
        early, due_early = Market.early_settlement(self)
        produced, delivered, issued, _, _ = self.goods(target)
        self.cash[:, 0] += price * produced[:, 0]
        self.current_price[:] = price
        return draws, early, due_early, produced, delivered, issued

    def settle(self, voluntary, draws, issued):
        """Payments flow C -> intermediates -> S3, including simultaneous insolvencies."""
        due = self.ledger[:, :, 0].copy()
        pending = self.ledger.sum(axis=2) + issued.sum(axis=2)
        future = issued.copy()
        future[:, :, :-1] += self.ledger[:, :, 1:]
        old = self.principal.copy()
        old_interest = old * self.old_rate
        inventory = self.inventory_values() * self.cfg["inventory_recovery"]
        forced = np.zeros_like(self.trading)
        paid_p, paid_i, loss, surplus, sold_stock, sold_fixed, floor = (np.zeros_like(self.cash) for _ in range(7))
        paid_trade, due_paid, writeoff = (np.zeros_like(due) for _ in range(3))
        for firm in range(4):
            outgoing = np.flatnonzero(BUY == firm)
            incoming = np.flatnonzero(SELL == firm)
            cash = self.cash[:, firm]
            old_due = old[:, firm] + old_interest[:, firm]
            forced[:, firm] = self.trading[:, firm] & (cash + TOL < old_due + due[:, outgoing].sum(1))
            new = voluntary[:, firm] | forced[:, firm]
            self.trading[new, firm] = False
            operating = self.trading[:, firm]
            estate = ~operating & ~self.resolved[:, firm]
            sold_stock[:, firm] = np.where(new, inventory[:, firm], 0.)
            sold_fixed[:, firm] = np.where(new, self.fixed[:, firm] * self.cfg["fixed_recovery"], 0.)
            cash += sold_stock[:, firm] + sold_fixed[:, firm]
            self.stock[np.ix_(new, OWNER == firm)] = 0
            self.fixed[new, firm] = 0
            floor[:, firm] = np.where(new, np.maximum(-cash, 0.), 0.)
            cash += floor[:, firm]
            self.estate_principal[new, firm] += old[new, firm] + draws[new, firm]
            self.estate_interest[new, firm] += old_interest[new, firm]
            self.estate_trade[np.ix_(new, outgoing)] += pending[np.ix_(new, outgoing)]
            future[np.ix_(new, outgoing)] = 0

            bank_p = np.minimum(np.maximum(cash, 0.), self.estate_principal[:, firm])
            self.estate_principal[:, firm] -= bank_p
            paid_p[:, firm] = np.where(operating, old[:, firm], bank_p)
            cash -= paid_p[:, firm]
            bank_i = np.minimum(np.maximum(cash, 0.), self.estate_interest[:, firm])
            self.estate_interest[:, firm] -= bank_i
            paid_i[:, firm] = np.where(operating, old_interest[:, firm], bank_i)
            cash -= paid_i[:, firm]

            claims = self.estate_trade[:, outgoing]
            total = claims.sum(1)
            fraction = np.minimum(1., np.divide(np.maximum(cash, 0.), total, out=np.zeros_like(total), where=total>0))
            estate_payment = claims * fraction[:, None]
            payments = np.where(operating[:, None], due[:, outgoing], estate_payment)
            paid_trade[:, outgoing] = payments
            due_paid[:, outgoing] = np.where(operating[:, None], due[:, outgoing], due[:, outgoing]*fraction[:, None])
            self.estate_trade[:, outgoing] -= estate_payment
            cash -= payments.sum(1)
            self.cash += payments @ SELLERS[outgoing]
            # A still-solvent buyer's payable to this estate keeps its maturity date.
            pending_in = future[:, incoming, :].sum(axis=(1, 2)) + self.estate_trade[:, incoming].sum(1)
            finished = estate & (pending_in <= EPS)
            loss[finished, firm] = self.estate_principal[finished, firm]
            self.estate_principal[finished, firm] = 0
            self.estate_interest[finished, firm] = 0
            writeoff[np.ix_(finished, outgoing)] = self.estate_trade[np.ix_(finished, outgoing)]
            self.estate_trade[np.ix_(finished, outgoing)] = 0
            self.resolved[finished, firm] = True
            surplus[:, firm] = np.where(estate, np.maximum(cash, 0.), 0.)
            cash -= surplus[:, firm]
        self.ledger[:] = future
        self.principal[:] = draws * self.trading
        self.old_rate[:] = self.rate * self.trading
        # Tiny settlement round-off is tolerated by the same solvency threshold as the legacy ledger.
        self.cash[:] = np.maximum(0., self.cash)
        return dict(forced=forced, paid_principal=paid_p, paid_interest=paid_i, bank_loss=loss,
                    surplus=surplus, paid_trade=paid_trade, due_paid=due_paid, trade_writeoff=writeoff,
                    inventory_sale=sold_stock, fixed_sale=sold_fixed, external_shortage=floor)

    def step(self, policy, price):
        opening_cash = self.cash.sum(1)
        opening_face = self.ledger.sum(axis=2) + self.estate_trade
        opening_bank = self.principal + self.estate_principal
        opening_live = self.trading.copy()
        due_open = self.ledger[:, :, 0].copy()
        for field in (self.offers, self.accept, self.accept_early, self.line, self.rate, self.divcap, self.current_price):
            field.fill(0.)
        a, _ = self.act_stage(policy, "bank")
        self.bank_quotes(a[0])
        gap = (self.principal * (1+self.old_rate) + due_open @ BUYERS -
               self.cash - due_open @ SELLERS)
        eligible = self.trading & (gap > TOL)
        a, _ = self.act_stage(policy, "exit", eligible)
        voluntary = eligible & (a[:, :, 0].T > .5)
        self.trading &= ~voluntary
        self.line *= self.trading
        draws, early, due_early, produced, delivered, issued = self.execute(policy, price)
        f = self.settle(voluntary, draws, issued)
        due_next = self.ledger[:, :, 0]
        face = self.ledger.sum(axis=2)
        loan_due = self.principal * (1+self.old_rate)
        reserve = np.maximum(0., loan_due + due_next @ BUYERS -
                             self.cfg["next_receivables_reserve_credit"]*(due_next @ SELLERS))
        earned = self.cash + self.inventory_values() + face @ (SELLERS-BUYERS) - loan_due - self.initial
        self.divcap[:] = np.maximum(0., np.minimum(self.cash-reserve, earned))*self.trading*(self.arm!="cashflow")
        a, _ = self.act_stage(policy, "dividends")
        div = a[:, :, 0].T * self.divcap
        self.cash -= div
        funding = self.cfg["funding_cost"]*(opening_bank + draws).sum(axis=1)
        bank = (f["paid_interest"]-f["bank_loss"]).sum(1) - funding
        upfront = delivered * self.offers[:, :, PRICE] * self.offers[:, :, UPFRONT]
        trade = upfront + early*(1-self.offers[:, :, DISCOUNT]) + f["paid_trade"]
        receipts = trade @ SELLERS + f["inventory_sale"]
        receipts[:, 0] += price * produced[:, 0]
        purchases, spend = trade @ BUYERS, produced * self.cost
        ocf = receipts - purchases - spend
        reward = np.column_stack((bank, ocf if self.arm=="cashflow" else div+f["surplus"]))
        cash_delta = (draws - spend + f["inventory_sale"] + f["fixed_sale"] + f["external_shortage"]
                      - f["paid_principal"] - f["paid_interest"] - div - f["surplus"]).sum(1) + price*produced[:, 0]
        face_err = opening_face + issued.sum(2) - early - f["paid_trade"] - f["trade_writeoff"] - face - self.estate_trade
        bank_err = opening_bank + draws - f["paid_principal"] - f["bank_loss"] - self.principal - self.estate_principal
        err = max(np.abs(self.cash.sum(1)-opening_cash-cash_delta).max(), np.abs(face_err).max(), np.abs(bank_err).max())
        if not np.isfinite(err) or err > 1e-6 or not np.isfinite(reward).all():
            raise ArithmeticError(f"Individual settlement does not reconcile ({err})")

        hist = np.stack((self.offers[:,:,Q], self.offers[:,:,PRICE], self.offers[:,:,UPFRONT],
                         self.offers[:,:,TERM], self.offers[:,:,Q]*self.accept, delivered, due_open, due_early+f["due_paid"]), axis=2)
        for record, item in ((self.history,hist), (self.credit_history,np.stack((draws,f["paid_principal"],f["bank_loss"]),axis=2)),
                             (self.prices,price), (self.history_valid,np.ones(self.n))):
            record[:,1:] = record[:,:-1].copy()
            record[:,0] = item
        self.report_valid.fill(True)
        self.opening_statement[:,:,11:16] = np.stack((receipts,purchases,spend,ocf,produced), axis=2)
        self.seal_opening_balances()
        self.age += 1
        terminal = np.column_stack((self.resolved.all(1),self.resolved))
        return reward, terminal, dict(**f, voluntary=voluntary, eligible=eligible,
                                     opening_live=opening_live, output=produced[:,0], draw=draws.sum(1),
                                     dividends=div, bank_profit=bank, ocf=ocf, accounting_error=float(err),
                                     delivered=delivered, offered_price=self.offers[:,:,PRICE].copy())
