"""Opening statements for the local/public operating-cash-flow experiment."""
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import training
from features import central as legacy_central
from market import BUYERS, SELLERS, FIRMS
from operating_cashflow.cashflow_market import OperatingCashMarket


SCHEMA = "opening_financial_statements_v1"
MODES = ("local", "public")
FIELDS = ("cash", "inventory_book", "fixed_assets", "receivable_due_now", "receivable_due_next",
          "receivable_due_in_two", "payable_due_now", "payable_due_next", "payable_due_in_two",
          "old_principal", "bank_due_now", "prior_operating_receipts", "prior_supplier_payments",
          "prior_processing_spend", "prior_operating_net_cash", "prior_production", "unit_processing_cost")
SCALES = np.array([12, 8, 12, 8, 8, 8, 8, 8, 8, 4, 4, 12, 12, 4, 12, 2, 4], dtype=float)
N_BOOK = len(FIRMS) * len(FIELDS)
N_EXTRA = N_BOOK + len(FIRMS)
LEGACY_BUILD = training.build


def specification(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown disclosure mode {mode}")
    return {"mode": mode, "schema": SCHEMA, "firms": list(FIRMS), "fields": list(FIELDS),
            "scales_before_asinh": SCALES.tolist(), "actor_input": 362, "critic_input": 307,
            "layout": "legacy 290, four row-major 17-field statements, four visibility flags",
            "prior_period_valid": "existing history_valid[:,0] in the legacy input",
            "publication": "after prior settlement, before bank quotes; frozen for the whole period"}


class WithStatements:
    def __init__(self, policy):
        self.policy = policy

    def act(self, stage, market, ids, obs, mask):
        extra = market.actor_statements[ids[0]:ids[-1]+1]
        return self.policy.act(stage, market, ids, np.concatenate((obs, extra), axis=2), mask)


class StatementMarket(OperatingCashMarket):
    def __init__(self, cfg, count, mode, recorder=None):
        if mode not in MODES or list(cfg["trade_terms"]) != [1, 2, 3]:
            raise ValueError("The statement schema requires a declared mode and three ordered maturity buckets")
        self.mode = mode
        self.recorder = recorder
        self.visibility = (np.ones((5, 4), dtype=np.float32) if mode == "public" else
                           np.vstack((np.zeros((1, 4)), np.eye(4))).astype(np.float32))
        self.initial_statement = np.zeros((4, len(FIELDS)))
        self.initial_statement[:, 0] = cfg["initial_cash"]
        self.initial_statement[:, 2] = cfg["fixed_assets"]
        self.initial_statement[:, 16] = cfg["unit_cost"]
        self.opening_statement = np.empty((count, 4, len(FIELDS)))
        self.report_valid = np.zeros(count, dtype=bool)
        self.encoded_statement = np.empty((count, N_BOOK), dtype=np.float32)
        self.actor_statements = np.empty((5, count, N_EXTRA), dtype=np.float32)
        self.actor_statements[:, :, N_BOOK:] = self.visibility[:, None, :]
        encoded = np.arcsinh(self.initial_statement / SCALES).astype(np.float32)
        self.initial_encoding = encoded.ravel()
        self.initial_visible = (self.visibility[:, :, None] * encoded).reshape(5, N_BOOK)
        super().__init__(cfg, count)  # The parent calls reset on the opening rows.

    def reset(self, rows):
        super().reset(rows)
        self.opening_statement[rows] = self.initial_statement
        self.report_valid[rows] = False
        self.encoded_statement[rows] = self.initial_encoding
        self.actor_statements[:, rows, :N_BOOK] = self.initial_visible[:, None, :]

    def encode_statement(self):
        encoded = np.arcsinh(self.opening_statement / SCALES).astype(np.float32)
        self.encoded_statement[:] = encoded.reshape(self.n, N_BOOK)
        visible = self.actor_statements[:, :, :N_BOOK].reshape(5, self.n, 4, len(FIELDS))
        np.multiply(self.visibility[:, None, :, None], encoded[None], out=visible)

    def seal_opening_balances(self):
        s = self.opening_statement
        s[:, :, 0] = self.cash
        s[:, :, 1] = self.inventory_values()
        s[:, :, 2] = self.fixed
        s[:, :, 3:6] = SELLERS.T @ self.ledger
        s[:, :, 6:9] = BUYERS.T @ self.ledger
        s[:, :, 9] = self.principal
        s[:, :, 10] = self.principal * (1 + self.old_rate)
        s[:, :, 16] = self.cost
        self.encode_statement()

    def step(self, policy, price):
        reward, done, flows = super().step(WithStatements(policy), price)
        paid = flows["actual_trade_cash_by_edge"]
        received = paid @ SELLERS + flows["inventory_sale_at_exit"]
        received[:, 0] += price * flows["output"]
        purchases = paid @ BUYERS
        spend = flows["produced_qty"] * self.cost
        discrepancy = np.abs(received - purchases - spend - reward[:, 1:]).max()
        if not np.isfinite(discrepancy) or discrepancy > 1e-6:
            raise ArithmeticError(f"Reported cash flow differs from the operating ledger: {discrepancy}")
        # At this point the parent has reset liquidated rows. Their terminal flows are
        # valid evaluation observations, but never become the new market's prior period.
        s = self.opening_statement
        s[:, :, 11] = received
        s[:, :, 12] = purchases
        s[:, :, 13] = spend
        s[:, :, 14] = reward[:, 1:]
        s[:, :, 15] = flows["produced_qty"]
        s[done, :, 11:16] = 0
        self.report_valid[:] = ~done
        self.seal_opening_balances()
        if self.recorder is not None:
            self.recorder.observe(self, flows, done)
        return reward, done, flows


def statement_central(env):
    return np.concatenate((legacy_central(env), env.encoded_statement), axis=1)


def build_models(cfg, device):
    actors, critic = LEGACY_BUILD(cfg, device)
    first = actors.first
    if first.weight.shape[1] != 290 or critic.net[0].in_features != 239:
        raise ValueError("Legacy observation schema differs from the audited warm start")
    first.weight = nn.Parameter(torch.cat((first.weight.detach(), first.weight.new_zeros(5, N_EXTRA, first.weight.shape[-1])), dim=1))
    layer = critic.net[0]
    layer.weight = nn.Parameter(torch.cat((layer.weight.detach(), layer.weight.new_zeros(layer.out_features, N_BOOK)), dim=1))
    layer.in_features += N_BOOK
    return actors, critic


def load_clone(model, state, key):
    widened = model.state_dict()[key].new_zeros(model.state_dict()[key].shape)
    old = state[key]
    widened[:, :old.shape[1]] = old
    model.load_state_dict(dict(state, **{key: widened}))


class StatementLearner(training.Learner):
    """Use the original rollout, GAE, PPO and optimizer code in each isolated worker."""
    def __init__(self, cfg, seed, clone):
        mode = cfg["disclosure"]["mode"]
        if cfg["disclosure"] != specification(mode):
            raise ValueError("Incompatible disclosure schema")
        with patch.object(training, "build", build_models):
            super().__init__(cfg, "cpu", seed)
        self.env = StatementMarket(cfg["market"], self.env.n, mode)
        load_clone(self.actors, clone["actors"], "first.weight")
        load_clone(self.critic, clone["initial_critic"], "net.0.weight")

    def update(self, guard=lambda: None):
        with patch.object(training, "central", statement_central):
            return super().update(guard)

    def resume_state(self):
        s = super().resume_state()
        s["disclosure"] = self.cfg["disclosure"]
        s["env"].update(opening_statement=self.env.opening_statement, report_valid=self.env.report_valid)
        return s

    def restore(self, state):
        if state["disclosure"] != self.cfg["disclosure"]:
            raise ValueError("Resume disclosure mode or schema differs")
        super().restore(state)
        if not np.array_equal(self.env.report_valid, self.env.history_valid[:, 0] != 0):
            raise ValueError("Report history validity differs from restored market history")
        self.env.encode_statement()
