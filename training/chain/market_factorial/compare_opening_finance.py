"""Matched held-out replays of D45 with opening finance and unrestricted voluntary exit."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from market_factorial import evaluation
from market_factorial.compare_uncapped import ProductionReplay, amt, checkpoint as previous_checkpoint, paired
from market_factorial.economy import NAMES, TOL
from market_factorial.opening_finance import BASELINE, CELL, EXIT_PRIOR, EXPERIMENT, FINANCE, OpeningMarket, TRIAL, sources
from market_factorial.run import STEPS
from market_factorial.uncapped import EXPERIMENT as PREVIOUS_EXPERIMENT, check_request_mask
from train import sha, write_json


class OpeningSampler(evaluation.Sampler):
    def __init__(self, actor, greedy_exit=False):
        super().__init__(actor)
        self.greedy_exit = greedy_exit
        self.finance_random = torch.Generator().manual_seed(evaluation.DESIGN["action_seed"] + 17).get_state()
        self.exit_probability = None

    @torch.no_grad()
    def act(self, stage, market, ids, obs, mask):
        if stage == FINANCE:
            # Use a separate stream for the additional decision so the other
            # stages keep the archived path-aligned action draws.
            shared_random = torch.get_rng_state()
            try:
                torch.set_rng_state(self.finance_random)
                result = super().act("operations", market, ids, obs, mask)
                self.finance_random = torch.get_rng_state()
            finally:
                torch.set_rng_state(shared_random)
            return result
        if stage == "exit":
            logits, _, _ = self.actor.parameters_at("exit", torch.from_numpy(obs))
            probability = logits.sigmoid()
            random_exit = torch.rand_like(probability) < probability
            chosen = (probability >= .5) if self.greedy_exit else random_exit
            self.exit_probability = probability[:, :, 0].T.numpy().copy()
            return (chosen & torch.from_numpy(mask)).numpy().astype(float), np.empty((len(ids), market.n, 0), int)
        return super().act(stage, market, ids, obs, mask)


class OpeningReplay(ProductionReplay, OpeningMarket):
    def __init__(self, cfg, count):
        super().__init__(cfg, count)
        shape = (count, len(NAMES))
        self.free_exit = np.zeros(shape, bool)
        self.gap_exit = np.zeros(shape, bool)
        self.free_decisions = np.zeros(shape, int)
        self.free_exit_prob = np.zeros(shape)
        self.free_prob_at_least_half = np.zeros(shape, int)
        self.free_draw_count = np.zeros(shape, int)
        self.free_draw_amount = np.zeros(shape)
        self.late_output = np.zeros(shape)
        self.late_supplies = np.zeros((count, 4))

    def step(self, policy, price):
        result = super().step(policy, price)
        f = result[2]
        no_gap = f["eligible"] & (f["opening_gap"] <= TOL)
        self.free_exit |= no_gap & f["voluntary"]
        self.gap_exit |= ~no_gap & f["voluntary"]
        self.free_decisions += no_gap
        self.free_exit_prob += policy.exit_probability * no_gap
        self.free_prob_at_least_half += (policy.exit_probability >= .5) & no_gap
        self.free_draw_count += (f["draws"] > TOL) & no_gap
        self.free_draw_amount += f["draws"] * no_gap
        if self.age[0] > evaluation.DESIGN["periods"] // 2:
            self.late_output += f["produced"]
            self.late_supplies += np.column_stack((f["accepted"][:, :8].sum(axis=1),
                f["delivered"][:, :8].sum(axis=1), f["accepted"][:, 8:].sum(axis=1),
                f["delivered"][:, 8:].sum(axis=1)))
        return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def role_totals(records, key):
    return dict(zip(NAMES, records[key].sum(axis=0).tolist()))


def opening_checkpoint(step, greedy=False):
    cfg, actor = evaluation.load_weight(TRIAL / f"step_{step:04}.pt")
    if (cfg["cell"] != CELL or cfg["opening_finance"]["initial_exit_probability"] != EXIT_PRIOR
            or cfg["opening_finance"]["draw_timing"] != "after_exit_before_offers"):
        raise ValueError("Unexpected finance configuration")
    check_request_mask(actor, True)
    market = OpeningReplay(cfg, evaluation.DESIGN["paths"])
    policy = OpeningSampler(actor, greedy)
    with patch.object(evaluation, "Market", return_value=market):
        summary, records = evaluation.assess(cfg, policy)
    for key in ("free_exit", "gap_exit", "free_decisions", "free_exit_prob", "free_prob_at_least_half",
                "free_draw_count", "free_draw_amount", "late_output", "late_supplies"):
        records[key] = getattr(market, key)
    np.testing.assert_array_equal(records["voluntary"], records["free_exit"] | records["gap_exit"])
    records["q_33_to_64"] = records.pop("short_util") * summary["capacity"]
    records.pop("utilization")
    summary["output_33_to_64"] = summary.pop("short_util") * summary.pop("capacity")
    summary.pop("utilization")
    summary["output_first_8"] = float(market.first_8.sum(axis=1).mean() / 8)
    summary["peaks_per_core"] = market.max_produced.max(axis=0).tolist()
    summary["paths_above_two_units"] = int((market.produced_above > 0).any(axis=1).sum())
    for key in ("free_exit", "gap_exit", "free_decisions", "free_prob_at_least_half",
                "free_draw_count", "free_draw_amount"):
        summary[key] = role_totals(records, key)
    open_count = market.free_decisions.sum(axis=0)
    p_mean = np.divide(market.free_exit_prob.sum(axis=0), open_count,
                       out=np.zeros(len(NAMES)), where=open_count > 0)
    summary["mean_exit_probability_without_gap"] = dict(zip(NAMES, p_mean.tolist()))
    days = records["exit_dates"][records["free_exit"]]
    summary["median_exit_period_without_gap"] = float(np.median(days)) if days.size else None
    summary["paths_with_any_exit_without_gap"] = int(records["free_exit"].any(axis=1).sum())
    summary["paths_all_four_types_inactive_output"] = int(
        (records["type_live"].all(axis=1) & (records["late_q"] <= TOL)).sum())
    late_days = evaluation.DESIGN["periods"] // 2
    summary["late_actual_produced_by_firm"] = dict(zip(NAMES, (market.late_output.mean(axis=0)/late_days).tolist()))
    summary["late_supply_chain"] = dict(zip(
        ("components_accepted", "components_delivered", "raw_accepted", "raw_delivered"),
        (market.late_supplies.mean(axis=0) / late_days).tolist()))
    return summary, records


def report(result):
    h = result["design"]["paths"]
    pairs = result["checkpoints"]
    rows = []
    for step in STEPS:
        y = pairs[str(step)]
        old, new = y["previous"], y["opening"]
        n = sum(new["free_exit"].values())
        rows.append(f"| {step:,} | {amt(old['late_q'])} | {amt(new['late_q'])} | "
                    f"{old['all_types']}/{h} | {new['all_types']}/{h} | {n} |")
    end = pairs["1000"]
    old, new = end["previous"], end["opening"]
    greedy = result["greedy_exit_at_terminal"]
    exit_total = sum(new["voluntary"].values())
    forced = sum(new["forced"].values())
    no_gap = sum(new["free_exit"].values())
    dict_rows = []
    for nm in NAMES:
        dict_rows.append(f"| {nm} | {new['free_exit'][nm]} | {new['gap_exit'][nm]} | "
                         f"{new['forced'][nm]} | {new['free_draw_count'][nm]} | "
                         f"{amt(100*new['mean_exit_probability_without_gap'][nm])}% |")
    sections = [
        "# D45 期初融资与自由清算",
        "银行授信后，每家在营企业可以宣布清算或继续。选择继续的企业在看到新订单前确定提款额，并在报价前收到资金。"
        "无上限 D45 的共同初始权重用于 PPO。由于清算动作现在每期都开放，初始退出概率设为每家每期 0.02%。"
        "正式训练为种子 45、1,000 轮，共 3,072,000 个市场经营期。对照同时包含退出资格和提款时点两处改动。",
        "## 生产与存续",
        "同一组 192 条价格路径各观察 512 期。成品按两家 C 合计的每市场期件数计算，后半段为第 257–512 期。"
        "提款阶段使用独立的测试随机数流，其余阶段的随机数与旧组按路径及日期对应。",
        "\n".join(["| 训练轮数 | 旧版后半段成品 | 新版后半段成品 | 旧版四类在营 | 新版四类在营 | 新版无缺口主动退出 |",
                   "| ---: | ---: | ---: | ---: | ---: | ---: |", *rows]),
        f"终点每市场期提款由 {amt(old['loans_per_period'])} 变为 {amt(new['loans_per_period'])}。"
        f"两家 C 全程每市场期成品由 {amt(old['q'])} 变为 {amt(new['q'])}。"
        f"新版有 {new['paths_all_four_types_inactive_output']} 条路径期末四类均在营，后半段成品均值至多为 10⁻⁸ 件。",
        "## 期初清算与提款",
        f"终点在 192 条市场路径上共观察主动清算 {exit_total} 次、被动清算 {forced} 次。"
        f"其中 {no_gap} 次主动清算发生在没有期初到期支付缺口时。下表中的概率是在无缺口且仍在营的实际到达状态上取均值，"
        "提款次数仅统计这些状态中的正提款。",
        "\n".join(["| 企业 | 无缺口主动清算 | 有缺口主动清算 | 被动清算 | 无缺口提款次数 | 无缺口状态平均清算概率 |",
                   "| --- | ---: | ---: | ---: | ---: | ---: |", *dict_rows]),
        f"补充回放把退出动作固定为策略概率至少 50% 才执行，其他动作照常抽样。"
        f"这一回放共有 {sum(greedy['voluntary'].values())} 次主动清算，"
        f"{sum(greedy['free_exit'].values())} 次发生在无缺口时，"
        f"第 257–512 期每市场期成品为 {amt(greedy['late_q'])} 件。",
        "## 验证与数据",
        "验收用例中，无旧债的 C1 在开局提款 7 或 14，并在下单前看到现金增加。"
        "无缺口的 C2 选择清算，无法提款，股东取得 14，计入净权益变化后的当期奖励为 0。"
        "PPO 的新融资阶段通过训练试跑，终点权重重新加载后的逐路径结果一致。",
        "[验收](audit.json) · [对照数据、路径置信区间与清算明细](comparison.json)",
    ]
    (EXPERIMENT / "实验结果.md").write_text("\n\n".join(sections) + "\n", encoding="utf8")


def compare(wait):
    torch.set_num_threads(1)
    reference = read_json(PREVIOUS_EXPERIMENT / "comparison.json")
    previous = read_json(BASELINE / "finished.json")
    design = evaluation.DESIGN
    n = design["paths"]
    indices = np.random.default_rng(2026120213).integers(n, size=(4000, n))
    result = dict(design=design, note="Seed 45, paired paths. Treatment changes exit eligibility and draw timing.",
                  finance_action_seed=design["action_seed"] + 17, bootstrap_seed=2026120213,
                  checkpoints={})
    for step in STEPS:
        path = TRIAL / f"step_{step:04}.pt"
        if wait:
            while not path.is_file():
                time.sleep(5)
        new, new_records = opening_checkpoint(step)
        old, old_records = previous_checkpoint(BASELINE, step, previous, True)
        if old["trace"] != reference["checkpoints"][str(step)]["uncapped"]["trace"]:
            raise ValueError("The comparator replay does not match the original")
        result["checkpoints"][str(step)] = dict(previous=old, opening=new, weight_sha256=sha(path),
                                               opening_minus_previous=paired(old_records, new_records, indices))
        print(f"{step:4} late output {old['late_q']:.7g} -> {new['late_q']:.7g}; "
              f"no-gap voluntary exits {sum(new['free_exit'].values())}", flush=True)
    if wait:
        while not (TRIAL / "finished.json").is_file():
            time.sleep(2)
    finished = read_json(TRIAL / "finished.json")
    if (finished["sources"] != sources() or finished["updates"] != 1000
            or finished["common_init"] != previous["common_init"]):
        raise ValueError("Unexpected training provenance")
    for step, entry in result["checkpoints"].items():
        if entry["weight_sha256"] != finished["weights"][step]:
            raise ValueError(f"Wrong checkpoint at {step}")
    repeated, repeated_paths = opening_checkpoint(STEPS[-1])
    if repeated != new:
        raise ValueError("Nonreproducible terminal summary")
    for key, val in new_records.items():
        np.testing.assert_array_equal(repeated_paths[key], val)
    result["uncapped_opening_terminal_arrays_equal_after_reload"] = True
    result["greedy_exit_at_terminal"], _ = opening_checkpoint(STEPS[-1], greedy=True)
    archive = EXPERIMENT / "terminal_paths.npz"
    temp = archive.with_suffix(".npz.tmp")
    with temp.open("wb") as file:
        np.savez_compressed(file, **{f"previous_{k}": v for k, v in old_records.items()},
                             **{f"opening_{k}": v for k, v in new_records.items()})
    temp.replace(archive)
    result["path_sha256"] = sha(archive)
    result["evaluator_sha256"] = sha(Path(__file__))
    result["training"] = finished
    result["comparator_training"] = previous
    write_json(EXPERIMENT / "comparison.json", result)
    report(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait", action="store_true")
    compare(p.parse_args().wait)
