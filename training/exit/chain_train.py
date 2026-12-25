"""Train one independent seed or fork its complete update-2500 state."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scf_model"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np
import torch
from firm_exit.run import exclusive_worker
from market_factorial.long_layout import config
from market_factorial.long_policy import Trainer
from train import save_torch, sha, stamp, write_json

ARMS = ("stem", "three", "two", "exit")
SEEDS = tuple(range(101, 107))
FOLD = 2500
END = 5000
FIELDS = ("cash", "fixed", "stock", "ledger", "principal", "old_rate", "estate_p",
          "estate_i", "estate_trade", "trading", "resolved", "history", "credit_history",
          "prices", "prior", "age")


def market_digest(env):
    h = hashlib.sha256()
    for name in FIELDS:
        h.update(np.ascontiguousarray(getattr(env, name)).tobytes())
    return h.hexdigest()


def start_trace(env, retire):
    original_step = env.step
    trace = {"periods": []}
    def traced(policy, price):
        day = len(trace["periods"]) + 1
        if day == 17:
            trace["pre_event"] = market_digest(env)
            trace["eligible_paths"] = int(env.trading[:, 2].sum())
            if retire:
                env.schedule_core_exit()
        reward, done, flow = original_step(policy, price)
        if day <= 16:
            trace["periods"].append(market_digest(env))
        else:
            trace["triggered_paths"] = int(flow.get("external_exit", np.zeros((1, 1), bool)).sum())
            trace["periods"].append("event")
            env.step = original_step
        return reward, done, flow
    env.step = traced
    return trace


def training(root, arm, seed, device):
    if any("onedrive" in part.lower() for part in root.resolve().parts):
        raise ValueError("Use a runtime directory outside OneDrive")
    folder = root / arm / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive_worker(folder / "run.lock"):
        return _train(root, arm, seed, device, folder)


def _train(root, arm, seed, device, folder):
    torch.set_num_threads(1)
    cfg = config(3, "ocf_after_interest")
    if arm == "two":
        cfg["active_cores"] = 2
    initial = (root / "warm_two" / f"n3_s{seed}" / "initial.pt" if arm == "two"
               else root / "warm" / f"n3_s{seed}" / "initial.pt")
    spec = {"arm": arm, "seed": seed, "cfg": cfg, "initial_sha256": sha(initial),
            "device": device, "target": FOLD if arm == "stem" else END}
    fork_path = root / "stem" / str(seed) / "fork_2500.pt"
    if arm in ("three", "exit"):
        spec["fork_sha256"] = sha(fork_path)
    final_file = folder / "finished.json"
    if final_file.exists():
        final = json.loads(final_file.read_text(encoding="utf8"))
        if final["spec"] != spec or any(sha(folder / k) != v for k,v in final["files"].items()):
            raise ValueError(f"Completed run has incompatible inputs or files: {folder}")
        return final
    trainer = Trainer(cfg, seed, device, torch.load(initial, map_location="cpu", weights_only=True))
    recovery = folder / "recovery.pt"
    curve = []
    if recovery.exists():
        previous = torch.load(recovery, map_location="cpu", weights_only=False)
        if previous["spec"] != spec:
            raise ValueError("Incompatible recovery file")
        trainer.restore(previous["trainer"])
        curve = previous["curve"]
        if arm == "exit" and trainer.updates > FOLD:
            trainer.env.disable_future_core()
    elif arm in ("three","exit"):
        previous = torch.load(fork_path, map_location="cpu", weights_only=False)
        trainer.restore(previous["trainer"])
        if trainer.updates != FOLD:
            raise ValueError("Invalid fork time")
    write_json(folder / "launch.json", spec)
    first = trainer.updates
    begin = time.monotonic()
    for step in range(first + 1, spec["target"] + 1):
        trace = None
        if step == FOLD + 1 and arm in ("three","exit"):
            trace = start_trace(trainer.env, arm == "exit")
        curve.append(trainer.update())
        if trace is not None:
            write_json(folder / "event.json", trace)
        if arm == "two" and step == FOLD:
            save_torch(folder / "step_2500.pt", trainer.weights())
        if step % 50 == 0 or step == spec["target"]:
            snap = dict(spec=spec, trainer=trainer.checkpoint(), curve=curve)
            save_torch(recovery, snap)
            if arm == "stem" and step == FOLD:
                save_torch(folder / "fork_2500.pt", snap)
        if step == first + 1 or step % 25 == 0:
            write_json(folder / "status.json", dict(arm=arm,seed=seed,update=step,
                       target=spec["target"],seconds_per_update=(time.monotonic()-begin)/(step-first+1),when=stamp()))
    filename = "fork_2500.pt" if arm == "stem" else "step_5000.pt"
    if arm != "stem":
        save_torch(folder / filename, trainer.weights())
    elif not (folder / filename).exists():
        save_torch(folder / filename, dict(spec=spec,trainer=trainer.checkpoint(),curve=curve))
    write_json(folder / "curve.json", curve)
    outputs = [filename, "curve.json"]
    if arm == "two":
        outputs.append("step_2500.pt")
    if arm in ("three","exit"):
        outputs.append("event.json")
    final = dict(spec=spec,finished=stamp(),files={f:sha(folder / f) for f in outputs},
                 max_ledger=max(c["ledger_error"] for c in curve),max_equity=max(c["equity_error"] for c in curve))
    write_json(final_file, final)
    return final


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    args = p.parse_args()
    training(args.work.resolve(), args.arm, args.seed, args.device)
