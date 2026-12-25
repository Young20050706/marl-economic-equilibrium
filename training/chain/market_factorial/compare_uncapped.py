"""Replay the capped D45 and its uncapped retrain on identical held-out paths."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from market_factorial import evaluation
from market_factorial.compare import interval
from market_factorial.economy import Market
from market_factorial.run import STEPS
from market_factorial.uncapped import BASELINE, EXPERIMENT, TRIAL, UNCAPPED, check_request_mask, sources
from train import sha, write_json


FORMER_CAP = UNCAPPED["core_action_unit"]
EPS = 1e-8


class ProductionReplay(Market):
    """Measure requests, feasible assembly from acquired inputs, and actual output."""
    def __init__(self, cfg, count):
        super().__init__(cfg, count)
        shape = (count, 2)
        self.max_requested = np.zeros(shape)
        self.max_produced = np.zeros(shape)
        self.request_above = np.zeros(shape, dtype=int)
        self.input_feasible_above = np.zeros_like(self.request_above)
        self.produced_above = np.zeros_like(self.request_above)
        self.late_produced_above = np.zeros_like(self.request_above)
        self.in_operation = np.zeros_like(self.request_above)
        self.first_8 = np.zeros(shape)

    def goods(self, targets):
        result = super().goods(targets)
        produced = result[0][:, :2]
        requested = targets[:, :2]
        active = self.trading[:, :2]
        # Add assembly back to the balances left by goods(). This recovers the
        # available pair count and the cash after procurement but before assembly.
        paired_parts = self.stock[:, :2].min(axis=2) + produced
        funded = self.cash[:, :2] / self.cost[:2] + produced
        feasible = np.minimum(paired_parts, funded)
        expected = np.maximum(0., np.minimum(requested, feasible))
        np.testing.assert_allclose(produced, expected, atol=EPS)
        np.maximum(self.max_requested, requested, out=self.max_requested)
        np.maximum(self.max_produced, produced, out=self.max_produced)
        self.in_operation += active
        self.request_above += (requested > FORMER_CAP + EPS) & active
        self.input_feasible_above += (feasible > FORMER_CAP + EPS) & active
        self.produced_above += (produced > FORMER_CAP + EPS) & active
        self.late_produced_above += (produced > FORMER_CAP + EPS) & (self.age[:, None] >= 256)
        self.first_8 += produced * (self.age[:, None] < 8)
        return result

    def details(self):
        return {name: getattr(self, name) for name in (
            "max_requested", "max_produced", "request_above", "input_feasible_above",
            "produced_above", "late_produced_above", "in_operation", "first_8")}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def checkpoint(run, step, finished, uncapped):
    weights = run / f"step_{step:04}.pt"
    version = sha(weights)
    if version != finished["weights"][str(step)]:
        raise ValueError(f"Unexpected training checkpoint: {weights}")
    cfg, actor = evaluation.load_weight(weights)
    check_request_mask(actor, uncapped)
    if uncapped != (cfg.get("capacity_experiment") == UNCAPPED):
        raise ValueError(f"Incorrect experiment configuration: {weights}")
    market = ProductionReplay(cfg, evaluation.DESIGN["paths"])
    with patch.object(evaluation, "Market", return_value=market):
        summary, records = evaluation.assess(cfg, evaluation.Sampler(actor))
    capacity_unit = summary["capacity"]
    summary["output_33_to_64"] = summary.pop("short_util") * capacity_unit
    summary.pop("utilization")
    summary["fixed_core_capacity_units"] = None if uncapped else FORMER_CAP
    summary.pop("capacity")
    records["q_33_to_64"] = records.pop("short_util") * capacity_unit
    records.pop("utilization")
    if not uncapped:
        archive = read(run / f"eval_{step:04}_native.json")
        arrays = run / f"eval_{step:04}_native.npz"
        if (archive["design"] != evaluation.DESIGN or archive["weights"] != version
                or archive["path_hash"] != sha(arrays) or archive["summary"]["trace"] != summary["trace"]):
            raise ValueError(f"Capped replay differs from its original archive: {weights}")
        with np.load(arrays) as saved:
            for key in ("exit_dates", "core_late", "late_q", "q", "payout", "gain", "loans"):
                np.testing.assert_array_equal(records[key], saved[key])
    extra = market.details()
    records.update(extra)
    summary.update(
        peak_request_per_core=extra["max_requested"].max(axis=0).tolist(),
        peak_output_per_core=extra["max_produced"].max(axis=0).tolist(),
        requests_above_two_per_core=extra["request_above"].sum(axis=0).tolist(),
        feasible_above_two_per_core=extra["input_feasible_above"].sum(axis=0).tolist(),
        production_above_two_per_core=extra["produced_above"].sum(axis=0).tolist(),
        production_above_two_late_per_core=extra["late_produced_above"].sum(axis=0).tolist(),
        paths_with_production_above_two=int((extra["produced_above"] > 0).any(axis=1).sum()),
        output_first_8=float(extra["first_8"].sum(axis=1).mean() / 8),
    )
    return summary, records


def paired(capped, uncapped, indices):
    diffs = {}
    for name in ("q", "q_33_to_64", "late_q", "loans", "bank_loss"):
        diffs[name] = interval(uncapped[name] - capped[name], indices)
    all_types_1 = uncapped["type_live"].all(axis=1).astype(float)
    all_types_0 = capped["type_live"].all(axis=1).astype(float)
    diffs["all_types_survive"] = interval(all_types_1 - all_types_0, indices)
    for key in ("core_late", "payout", "gain"):
        delta = uncapped[key][:, :2] - capped[key][:, :2]
        diffs[key] = [interval(delta[:, i], indices) for i in (0, 1)]
    return diffs


def amt(value):
    if value == 0.:
        return "0"
    return f"{value:.4g}"


def write_report(result):
    rows = []
    for step in STEPS:
        pair = result["checkpoints"][str(step)]
        capped, uncapped = pair["capped"], pair["uncapped"]
        ci = ", ".join(amt(x) for x in pair["uncapped_minus_capped"]["late_q"]["ci95"])
        rows.append(f"| {step:,} | {amt(capped['q'])} | {amt(uncapped['q'])} | "
                    f"{amt(capped['late_q'])} | {amt(uncapped['late_q'])} | [{ci}] |")
    end = result["checkpoints"]["1000"]
    a, b = end["capped"], end["uncapped"]
    peak = "/".join(amt(x) for x in b["peak_output_per_core"])
    counts = "/".join(map(str, b["production_above_two_per_core"]))
    late_counts = "/".join(map(str, b["production_above_two_late_per_core"]))
    asks = "/".join(map(str, b["requests_above_two_per_core"]))
    possible = "/".join(map(str, b["feasible_above_two_per_core"]))
    core_late = "/".join(amt(x) for x in b["core_late"])
    report = [
        "# 去掉 C1、C2 固定装配上限",
        "采用双家市场、净权益增益目标的 D 组种子 45。两组使用相同初始权重、1,000 轮 PPO、原来的价格和资金参数。"
        "新组的装配动作只有非负下界，按一个动作单位对应 2 件换算。"
        "实产继续取排产目标、可用 A、B 和付过采购首付后可用装配现金所允许数量的最小值。",
        "## 共同路径的生产结果",
        "每个检查点用同一批 192 条、每条 512 期的价格和动作随机数评估。成品单位为每条市场路径平均每期件数。"
        "后段为第 257–512 期，测试期间持续跟踪退出和供货。区间用 4,000 次配对路径重抽样。",
        "\n".join(["| PPO 更新 | 有上限全程 | 无上限全程 | 有上限后段 | 无上限后段 | 后段差值的 95% 配对区间 |",
                   "| ---: | ---: | ---: | ---: | ---: | ---: |", *rows]),
        f"终点无上限组的 C1/C2 后段分别生产 {core_late} 件每期。期末四类都有企业在营的路径，"
        f"有上限为 {a['all_types']}/192，无上限为 {b['all_types']}/192。"
        f"每市场期提款从 {amt(a['loans_per_period'])} 变为 {amt(b['loans_per_period'])}。",
        "## 原 2 件门槛",
        f"以 C1/C2 顺序列示终点数据。每家最高实产为 {peak}。排产请求超过 2 件的企业期数为 {asks}。"
        f"以实际取得的配料和装配前现金衡量，可装配超过 2 件的企业期数为 {possible}。"
        f"全程实产超过 2 件的企业期数为 {counts}，第 257–512 期为 {late_counts}。",
        "## 核验",
        "相同资产和充足配料的账本中，两家 C 各能生产 3 件。分别降低现金和配料后，各自输出 2.5 和 1.25 件。"
        "有上限策略的四个检查点均复现原归档轨迹。无上限终点重复加载后逐路径结果一致。",
        "[训练账本验收](audit.json) · [对照数据与路径区间](comparison.json)",
    ]
    (EXPERIMENT / "实验结果.md").write_text("\n\n".join(report) + "\n", encoding="utf8")


def compare():
    torch.set_num_threads(1)
    with np.errstate(invalid="raise"):
        base = read(BASELINE / "finished.json")
        trial = read(TRIAL / "finished.json")
        if base["common_init"] != trial["common_init"] or trial["sources"] != sources():
            raise ValueError("Training provenance differs from the current comparison")
        if base["updates"] != trial["updates"] or trial["updates"] != 1000:
            raise ValueError("A matched 1,000-update pair is required")
        indices = np.random.default_rng(2026120213).integers(192, size=(4000, 192))
        result = dict(design=evaluation.DESIGN, baseline=base, trial=trial,
                      evaluator_sha256=sha(Path(__file__)), checkpoints={})
        for step in STEPS:
            old_summary, old_paths = checkpoint(BASELINE, step, base, False)
            new_summary, new_paths = checkpoint(TRIAL, step, trial, True)
            result["checkpoints"][str(step)] = dict(capped=old_summary, uncapped=new_summary,
                                                    uncapped_minus_capped=paired(old_paths, new_paths, indices))
            print(f"{step:4} capped late={old_summary['late_q']:.7g} uncapped late={new_summary['late_q']:.7g}",
                  flush=True)
        again, again_paths = checkpoint(TRIAL, STEPS[-1], trial, True)
        if again != new_summary:
            raise ValueError("Uncapped terminal replay changed its summaries")
        for name in new_paths:
            np.testing.assert_array_equal(again_paths[name], new_paths[name])
        result["uncapped_terminal_path_arrays_equal_after_reload"] = True
        dest = EXPERIMENT / "terminal_paths.npz"
        temp = dest.with_suffix(".npz.tmp")
        with temp.open("wb") as file:
            np.savez_compressed(file, **{f"capped_{key}": val for key, val in old_paths.items()},
                                **{f"uncapped_{key}": val for key, val in new_paths.items()})
        temp.replace(dest)
        result["terminal_paths_sha256"] = sha(dest)
        write_json(EXPERIMENT / "comparison.json", result)
        write_report(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true",
                        help="Wait for the launched training job to write its final manifest")
    args = parser.parse_args()
    if args.wait:
        while not (TRIAL / "finished.json").is_file():
            time.sleep(5)
    compare()


if __name__ == "__main__":
    main()
