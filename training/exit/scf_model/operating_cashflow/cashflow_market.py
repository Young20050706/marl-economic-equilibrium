"""Five-party ledger with full cash retention and separate operating cash rewards."""
import numpy as np

from market import BUYERS, SELLERS, DISCOUNT, PRICE, UPFRONT, Market


class RetainCash:
    def __init__(self, policy):
        self.policy = policy

    def act(self, stage, market, ids, obs, active):
        if stage == "dividends":
            # Keep the archived actor shape and sampling stream. Every dividend column
            # is inactive in both the sampled and recomputed PPO log likelihood.
            market.divcap.fill(0)
            active = np.zeros_like(active)
        return self.policy.act(stage, market, ids, obs, active)


class OperatingCashMarket(Market):
    def early_settlement(self):
        face, retired_due = super().early_settlement()
        self.early_cash = face * (1 - self.offers[:, :, DISCOUNT])
        self.trade_due_after_early = self.ledger[:, :, 0].copy()
        return face, retired_due

    def liquidate(self, pending, claims, principal):
        result = super().liquidate(pending, claims, principal)
        self.bank_cash_at_exit = result[0] + result[1]
        self.trade_cash_at_exit = result[3]
        self.inventory_cash_at_exit = self.inventory_values() * self.cfg["inventory_recovery"]
        # The underlying waterfall floors each firm's external resources at zero.
        self.insolvency_floor = np.maximum(-(self.cash + self.inventory_cash_at_exit +
                                              self.fixed * self.cfg["fixed_recovery"]), 0.)
        return result

    def step(self, policy, price):
        opening_cash = self.cash.copy()
        bank_payment = self.principal * (1 + self.old_rate)
        reward, done, flows = super().step(RetainCash(policy), price)
        settled = self.trade_due_after_early
        inventory_sale = np.zeros_like(opening_cash)
        closing = self.cash.copy()
        if done.any():
            settled[done] = self.trade_cash_at_exit[done]
            inventory_sale[done] = self.inventory_cash_at_exit[done]
            bank_payment[done] = self.bank_cash_at_exit[done]
            # super().step already reset these rows. The actual terminal shareholder
            # balance is used only in the independent reconciliation below.
            closing[done] = (flows["liquidation_equity"][done] - self.fixed * self.cfg["fixed_recovery"]
                             - self.insolvency_floor[done])

        upfront = flows["delivered_qty"] * self.offers[:, :, PRICE] * self.offers[:, :, UPFRONT]
        trade_cash = self.early_cash + upfront + settled
        operating = trade_cash @ (SELLERS - BUYERS) + inventory_sale - flows["produced_qty"] * self.cost
        operating[:, 0] += price * flows["output"]
        reward[:, 1:] = operating

        discrepancy = closing - opening_cash - flows["draw_by_firm"] + bank_payment - operating
        residual = np.abs(discrepancy).max(axis=1)
        if not np.isfinite(operating).all() or residual.max() > 1e-6 or np.any(flows["dividends"] != 0):
            raise ArithmeticError(f"Operating cash, actual balances or zero payout do not reconcile: {residual.max()}")
        flows["accounting_error"] = np.maximum(flows["accounting_error"], residual)
        flows["operating_cash_by_firm"] = operating
        flows["actual_trade_cash_by_edge"] = trade_cash
        flows["inventory_sale_at_exit"] = inventory_sale
        return reward, done, flows
