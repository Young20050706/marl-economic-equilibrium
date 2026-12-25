"""D45 with opening liquidation and a credit draw before this period's offers."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from market import PRICE, Q, UPFRONT, TERM, DISCOUNT
from market_factorial import learning, run, uncapped
from market_factorial.economy import BUYERS, SELLERS, TOL, Market, OUT
from market_factorial.model import BOOK_SCALE, CATS, STAGES, WIDTH, Decision, public
from train import sha, write_json


CELL, SEED = uncapped.CELL, uncapped.SEED
EXPERIMENT = OUT.parent / "market_factorial_opening_finance"
TRIAL = EXPERIMENT / f"{CELL}_{SEED}"
BASELINE = uncapped.TRIAL
FINANCE = "finance"
EXIT_PRIOR = 0.0002
PPO_STAGES = {**STAGES, FINANCE: STAGES["operations"]}
PPO_WIDTH = {**WIDTH, FINANCE: WIDTH["operations"]}


def config(cell):
    cfg = uncapped.config(cell)
    cfg["opening_finance"] = {
        "voluntary_exit": "every_trading_firm",
        "draw_timing": "after_exit_before_offers",
        "initial_exit_probability": EXIT_PRIOR,
    }
    return cfg


class PhasePolicy:
    """Split the old two-output action across opening funding and post-order production."""
    def __init__(self, policy):
        self.policy = policy
        self.needs_obs = getattr(policy, "needs_obs", False)
        self.funding = True

    def act(self, stage, market, ids, obs, mask):
        if stage == "operations":
            mask = mask.copy()
            mask[:, :, 1 if self.funding else 0] = False
            stage = FINANCE if self.funding else stage
        return self.policy.act(stage, market, ids, obs, mask)


class OpeningMarket(Market):
    def __init__(self, cfg, count):
        super().__init__(cfg, count)
        self.shared_width = public(self).shape[1]

    def trade_decisions(self, decision):
        actions, terms = decision.act("core")
        for i in range(2):
            self.offer(slice(4*i, 4*i+4), actions[i].reshape(self.n, 4, 5), terms[i])

        actions, terms = decision.act("middle")
        for i in range(4):
            self.accept[:, [i, i+4]] = actions[i, :, 0:4:2]
            self.early_accept[:, [i, i+4]] = actions[i, :, 1:4:2]
            self.offer(slice(8+2*i, 10+2*i), actions[i, :, 4:14].reshape(self.n, 2, 5), terms[i])

        actions, _ = decision.act("source")
        for i in range(2):
            self.accept[:, 8+i::2] = actions[i, :, ::2]
            self.early_accept[:, 8+i::2] = actions[i, :, 1::2]

    def step(self, policy, price):
        opening_cash = self.cash.copy()
        opening_face = self.ledger.sum(axis=2) + self.estate_trade
        opening_bank = self.principal + self.estate_p
        due = self.ledger[:, :, 0].copy()
        equity_open = self.equity()
        gap = self.principal * (1 + self.old_rate) + due @ BUYERS - opening_cash - due @ SELLERS

        for field in (self.offers, self.accept, self.early_accept, self.rate, self.line,
                      self.divcap, self.current_price):
            field.fill(0)
        phased = PhasePolicy(policy)
        decision = Decision(self, phased)
        actions, _ = decision.act("bank")
        self.bank_quotes(actions[0])

        eligible = self.trading.copy()
        actions, _ = decision.act("exit", eligible)
        voluntary = eligible & (actions[:, :, 0].T > .5)
        self.trading &= ~voluntary
        self.line *= self.trading

        actions, _ = decision.act("operations")
        draws = np.clip(actions[:, :, 0].T, 0., 1.) * self.line
        self.cash += draws
        phased.funding = False
        if decision.base is not None:
            # The public opening report stays dated at the start of the period.
            # Each borrower observes its own cash credit before quoting.
            decision.base[1:, :, self.shared_width] = np.arcsinh(self.cash.T / BOOK_SCALE[0])

        self.trade_decisions(decision)
        actions, _ = decision.act("operations")
        targets = actions[:, :, 1].T.copy()
        targets[:, :2] *= self.cfg["assembly_capacity"]
        targets[:, 6:] *= 2
        early, due_early = self.early_settlement()
        produced, delivered, issued = self.goods(targets)
        sales = produced[:, :2] * price[:, None]
        self.cash[:, :2] += sales
        self.current_price[:] = price
        flows = self.settle(voluntary, draws, issued)

        next_due = self.ledger[:, :, 0]
        loan = self.principal * (1 + self.old_rate)
        receivable_credit = self.cfg["next_receivables_reserve_credit"]
        reserve = np.maximum(0, loan + next_due @ BUYERS - receivable_credit * (next_due @ SELLERS))
        earned = self.cash + self.inventory_values() + self.ledger.sum(2) @ (SELLERS - BUYERS) - loan - self.initial
        self.divcap[:] = np.maximum(0, np.minimum(self.cash - reserve, earned)) * self.trading
        actions, _ = decision.act("dividends")
        dividends = actions[:, :, 0].T * self.divcap
        self.cash -= dividends
        payout = dividends + flows["surplus"]
        equity_close = self.equity()
        gain = payout + equity_close - equity_open

        bank = (flows["paid_interest"] - flows["bank_loss"]).sum(1)
        bank -= self.cfg["funding_cost"] * (opening_bank + draws).sum(1)
        upfront = delivered * self.offers[:, :, PRICE] * self.offers[:, :, UPFRONT]
        trade = upfront + early * (1 - self.offers[:, :, DISCOUNT]) + flows["paid_trade"]
        received = trade @ SELLERS + flows["inventory_sale"]
        received[:, :2] += sales
        purchase = trade @ BUYERS
        processing = produced * self.cost
        ocf = received - purchase - processing

        cash_error = (self.cash - opening_cash - draws - ocf - flows["fixed_sale"] - flows["floor"]
                      + flows["paid_principal"] + flows["paid_interest"] + payout)
        trade_error = (opening_face + issued.sum(2) - early - flows["paid_trade"] - flows["writeoff"]
                       - self.ledger.sum(2) - self.estate_trade)
        bank_error = opening_bank + draws - flows["paid_principal"] - flows["bank_loss"] - self.principal - self.estate_p
        error = max(np.abs(cash_error).max(), np.abs(trade_error).max(), np.abs(bank_error).max())
        if not np.isfinite(error) or error >= 1e-6 or not np.isfinite(gain).all():
            raise ArithmeticError(f"Ledger residual {error}")

        accepted = self.offers[:, :, Q] * self.accept
        hist = np.stack((self.offers[:, :, Q], self.offers[:, :, PRICE], self.offers[:, :, UPFRONT],
                         self.offers[:, :, TERM], accepted, delivered, due, due_early + flows["due_paid"]), axis=2)
        credit_history = np.stack((draws, flows["paid_principal"], flows["bank_loss"]), axis=2)
        for record, values in ((self.history, hist), (self.credit_history, credit_history), (self.prices, price)):
            record[:, 1:] = record[:, :-1].copy()
            record[:, 0] = values
        self.prior[:] = np.stack((received, purchase, processing, ocf, produced), axis=2)
        self.age += 1
        terminal = np.column_stack((self.resolved.all(1), self.resolved))
        reward = np.column_stack((bank, gain if self.config["objective"] == "equity" else payout))
        flows.update(voluntary=voluntary, eligible=eligible, opening_gap=gap, dividends=dividends,
                     payout=payout, gain=gain, bank=bank, draws=draws, equity_open=equity_open,
                     equity_close=equity_close, produced=produced, delivered=delivered,
                     ordered=self.offers[:, :, Q].copy(), accepted=accepted, accounting_error=float(error))
        return reward, terminal, flows


class OpeningActor(learning.Actor):
    def action(self, stage, obs, mask, saved=None):
        original = "operations" if stage == FINANCE else stage
        return super().action(original, obs, mask, saved=saved)


class OpeningTrainer(uncapped.UncappedTrainer):
    def __init__(self, cfg, seed, device="cpu"):
        with patch.multiple(learning, Market=OpeningMarket, Actor=OpeningActor):
            super().__init__(cfg, seed, device)
        initial_logit = math.log(EXIT_PRIOR / (1. - EXIT_PRIOR))
        with torch.no_grad():
            self.actor.location["exit"].fill_(initial_logit)
            self.roll_actor.location["exit"].fill_(initial_logit)

    def update(self):
        # PPO records both decisions with their own observations and masks.
        # Its usual per-firm log-probability sum includes the additional stage.
        with patch.multiple(learning, STAGES=PPO_STAGES, WIDTH=PPO_WIDTH):
            return super().update()


class TestPolicy:
    """Exercise simultaneous entry/exit and observe spendable cash before placing orders."""
    def __init__(self):
        self.stages = []
        self.quote_cash = None
        self.exit_mask = None

    def act(self, stage, market, ids, obs, mask):
        self.stages.append(stage)
        actions = np.zeros((len(ids), market.n, PPO_WIDTH[stage]))
        terms = np.zeros((len(ids), market.n, CATS.get(stage, 0)), dtype=int)
        if stage == "bank":
            actions[0, :, :2] = 1.
            actions[0, :, 8:10] = .5
        elif stage == "exit":
            self.exit_mask = mask.copy()
            actions[1, :, 0] = 1.
        elif stage == FINANCE:
            assert not mask[:, :, 1].any()
            actions[0, :, 0] = [.5, 1.]
            actions[1, :, 0] = 1.
        elif stage == "core":
            self.quote_cash = market.cash.copy()
        elif stage == "operations":
            assert not mask[:, :, 0].any()
            actions[:, :, 0] = 1.
        return actions, terms


def sources():
    return {**uncapped.sources(), "opening_finance": sha(Path(__file__))}


def audit():
    torch.set_num_threads(1)
    original_audit = json.loads((OUT / "audit.json").read_text(encoding="utf8"))
    baseline = json.loads((BASELINE / "finished.json").read_text(encoding="utf8"))
    if baseline["sources"] != uncapped.sources() or baseline["common_init"] != sha(learning.INIT):
        raise ValueError("The archived uncapped D45 comparator changed")

    cfg = config(CELL)
    env = OpeningMarket(cfg, 2)
    policy = TestPolicy()
    reward, terminal, flows = env.step(policy, np.array([24., 24.]))
    assert policy.stages == ["bank", "exit", FINANCE, "core", "middle", "source", "operations", "dividends"]
    assert policy.exit_mask.all() and terminal[:, 2].all() and not terminal[:, 0].any()
    assert not flows["forced"].any()
    np.testing.assert_array_equal(flows["voluntary"][:, 1], True)
    np.testing.assert_allclose(flows["opening_gap"][:, :2], -8.)
    np.testing.assert_allclose(policy.quote_cash[:, :2], [[15., 8.], [22., 8.]])
    np.testing.assert_allclose(flows["draws"][:, :2], [[7., 0.], [14., 0.]])
    np.testing.assert_allclose(env.principal[:, :2], [[7., 0.], [14., 0.]])
    np.testing.assert_allclose(flows["payout"][:, 1], 14.)
    np.testing.assert_allclose(reward[:, 2], 0.)
    np.testing.assert_allclose(env.principal[:, 0]*(1+env.old_rate[:, 0]), [7.28, 14.56])

    small = config(CELL)
    small["training"]["parallel_markets"] = 4
    small["training"]["rollout_periods"] = 4
    trainer = OpeningTrainer(small, SEED, "cpu")
    smoke = trainer.update()
    assert smoke["update"] == 1 and np.isfinite(smoke["ledger_error"])
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    write_json(EXPERIMENT / "audit.json", dict(
        common_init=sha(learning.INIT), sources={**original_audit["sources"],
                  "uncapped": baseline["sources"]["uncapped"], "opening_finance": sha(Path(__file__))},
        stages=policy.stages, healthy_draws=flows["draws"][:, 0].tolist(),
        healthy_voluntary_exit_payout=flows["payout"][:, 1].tolist(),
        healthy_voluntary_exit_equity_gain=reward[:, 2].tolist(),
        cash_visible_at_core_quote=policy.quote_cash[:, 0].tolist(),
        ledger_error=flows["accounting_error"], ppo_smoke=smoke,
    ))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args.add_argument("--resume", action="store_true")
    opts = args.parse_args()
    audit()
    print("Opening finance and voluntary liquidation audit passed. Starting D45.", flush=True)
    with patch.multiple(run, OUT=EXPERIMENT, setup=config, Trainer=OpeningTrainer, sources=sources):
        run.execute(CELL, SEED, opts.device, opts.resume)


if __name__ == "__main__":
    main()
