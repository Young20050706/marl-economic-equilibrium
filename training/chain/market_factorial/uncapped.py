"""One matched D45 retrain with nonnegative, uncapped C1/C2 production requests."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from market_factorial import run
from market_factorial.economy import Market, OUT, setup
from market_factorial.learning import INIT, Trainer, models
from market_factorial.model import CATS, WIDTH
from train import sha, write_json


CELL = "D"
SEED = 45
EXPERIMENT = OUT.parent / "market_factorial_uncapped"
BASELINE = OUT / f"{CELL}_{SEED}"
TRIAL = EXPERIMENT / f"{CELL}_{SEED}"
UNCAPPED = {"core_fixed_production_cap": None, "core_action_unit": 2.0}
archived_sources = run.sources


def config(cell):
    cfg = setup(cell)
    cfg["capacity_experiment"] = dict(UNCAPPED)
    if cfg["market"]["assembly_capacity"] != UNCAPPED["core_action_unit"]:
        raise ValueError("The original action quantity unit changed")
    return cfg


def use_uncapped_requests(actor):
    # The existing nonnegative action branch has no upper clipping and uses
    # the continuous density above 1.  The ledger's multiplier remains a unit.
    actor.positive_operations[:2, :, 1] = True


def check_request_mask(actor, uncapped):
    expected = torch.zeros_like(actor.positive_operations)
    expected[2:, :, 1] = True
    if uncapped:
        expected[:2, :, 1] = True
    torch.testing.assert_close(actor.positive_operations, expected)


class UncappedTrainer(Trainer):
    def __init__(self, cfg, seed, device="cpu"):
        if cfg.get("capacity_experiment") != UNCAPPED:
            raise ValueError("Missing uncapped production configuration")
        super().__init__(cfg, seed, device)
        use_uncapped_requests(self.actor)
        use_uncapped_requests(self.roll_actor)

    def restore(self, snapshot):
        super().restore(snapshot)
        check_request_mask(self.actor, True)
        check_request_mask(self.roll_actor, True)


class ProductionAuditPolicy:
    def act(self, stage, market, ids, obs, mask):
        actions = np.zeros((len(ids), market.n, WIDTH[stage]))
        terms = np.zeros((len(ids), market.n, CATS.get(stage, 0)), dtype=int)
        if stage == "operations":
            actions[:2, :, 1] = 1.5
        return actions, terms


def audit():
    torch.set_num_threads(1)
    baseline = json.loads((BASELINE / "finished.json").read_text(encoding="utf8"))
    original_audit = json.loads((OUT / "audit.json").read_text(encoding="utf8"))
    original_sources = archived_sources()
    init_hash = sha(INIT)
    if baseline["sources"] != original_sources:
        raise ValueError("Capped D45 training sources have changed")
    if baseline["common_init"] != init_hash or original_audit["common_init"] != init_hash:
        raise ValueError("The shared initialization differs from the capped run")

    cfg = config(CELL)
    base_actor, _ = models(cfg)
    trial = UncappedTrainer(cfg, SEED)
    init = torch.load(INIT, map_location="cpu", weights_only=True)
    base_actor.load_state_dict(init["actor"])
    for name, param in base_actor.named_parameters():
        torch.testing.assert_close(param, dict(trial.actor.named_parameters())[name], rtol=0, atol=0)
    check_request_mask(base_actor, False)
    check_request_mask(trial.actor, True)
    for name, param in trial.critic.state_dict().items():
        torch.testing.assert_close(param, init["critic"][name], rtol=0, atol=0)

    # Exercise the optimizer's action representation and the roll-out log-probability.
    obs = torch.zeros(8, 6, base_actor.first.weight.shape[1])
    valid = torch.ones(8, 6, 2, dtype=torch.bool)
    sampled = []
    with torch.no_grad():
        for actor in (base_actor, trial.roll_actor):
            actor.head["operations"].weight.zero_()
            actor.head["operations"].bias.zero_()
            actor.location["operations"].fill_(1.5)
            torch.manual_seed(92145)
            action, logp = actor.action("operations", obs, valid)
            repeated, repeated_logp = actor.action("operations", obs, valid, saved=action)
            torch.testing.assert_close(action, repeated)
            torch.testing.assert_close(logp, repeated_logp)
            assert logp.isfinite().all() and (action[:, :, 0] == 1).all()
            sampled.append(action[:2, :, 1].clone())
    assert (sampled[0] == 1).all() and (sampled[1] > 1).all()

    market = Market(cfg, 3)
    market.cash[:, :2] = [[40.0, 40.0], [10.0, 10.0], [40.0, 40.0]]
    market.stock[:, :2] = 5.0
    market.stock[2, :2, 1] = 1.25
    _, _, flows = market.step(ProductionAuditPolicy(), np.full(3, 24.0))
    expected = np.array([[3.0, 3.0], [2.5, 2.5], [1.25, 1.25]])
    np.testing.assert_allclose(flows["produced"][:, :2], expected)
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    document = dict(original_audit_sha256=sha(OUT / "audit.json"), common_init=init_hash,
                    sources={**original_audit["sources"], "uncapped": sha(Path(__file__))},
                    production_in_funded_cash_limited_material_limited_cases=expected.tolist(),
                    uncapped_action_and_log_probabilities_verified=True,
                    matched_trainable_parameters_and_critic=True, ledger_error=flows["accounting_error"])
    write_json(EXPERIMENT / "audit.json", document)


def sources():
    return {**archived_sources(), "uncapped": sha(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    audit()
    print("Uncapped production audit passed. Starting matched D45.", flush=True)
    # Use the published trainer and fixed-budget runner. Redirect the new
    # config and output only in this command's execution context.
    with (patch.object(run, "OUT", EXPERIMENT), patch.object(run, "setup", config),
          patch.object(run, "Trainer", UncappedTrainer), patch.object(run, "sources", sources)):
        run.execute(CELL, SEED, args.device, args.resume)


if __name__ == "__main__":
    main()
