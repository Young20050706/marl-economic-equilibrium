"""Paired factorial estimates, actual rerouting and the timing of C shareholder distributions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from market_factorial.economy import CELLS,OUT,NAMES,SELL,ROOT,setup
from market_factorial.model import Rule
from market_factorial.evaluation import DESIGN,WINDOW,PAIR_NAMES,SOURCING,assess,probes
from market_factorial.run import STEPS,sources
from train import sha,write_json


def read(p): return json.loads(p.read_text(encoding="utf8"))


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def mean(x):
    return float(np.mean(x)) if np.size(x) else None


def interval(x,indices):
    a,b=np.quantile(x[indices].mean(1),[.025,.975])
    return dict(mean=float(x.mean()),ci95=[float(a),float(b)])


def sample(folder,step,name="native",final=None):
    stem=folder/f"eval_{step:04}_{name}"
    meta=read(stem.with_suffix(".json"));data=stem.with_suffix(".npz")
    if meta["design"]!=DESIGN or meta["weights"]!=sha(folder/f"step_{step:04}.pt") or meta["path_hash"]!=sha(data):
        raise ValueError(f"Sample no longer matches {stem}")
    if final is not None and meta["weights"]!=final["weights"][str(step)]:raise ValueError("Training/evaluation weight mismatch")
    if meta["evaluator"]!=sha(ROOT/"market_factorial/evaluation.py"):raise ValueError("Evaluator changed")
    with np.load(data) as arr: records={k:arr[k] for k in arr}
    return meta["summary"],records


def diagnose(low,high,core,targets,h,gamma,indices):
    """All differences are lower quote minus higher quote, including positive-shift tests."""
    tl,th=low["exit_dates"],high["exit_dates"];ml=tl[:,core];mh=th[:,core]
    support=np.zeros(len(tl),bool);sequence=support.copy();switched=support.copy()
    for j in targets:
        earlier=(tl[:,j]<th[:,j]) & low["forced"][:,j]
        support|=earlier
        chain=earlier&(tl[:,j]<ml)&(ml<mh)&(ml<=h)
        sequence|=chain
        slot=core*2+(j-2)//2
        transferred=(low["switch_lost"][:,slot]==j)&(low["switch_matched_extra_delivery"][:,slot]>1e-8)
        switched|=earlier&transferred
    both=(ml<=h)&(mh<=h)
    dd=low["div"][:,core]-high["div"][:,core];dl=low["liq"][:,core]-high["liq"][:,core]
    cash=dd+dl
    eq=low["gain"][:,core]-high["gain"][:,core]
    equal=dd+gamma**(np.maximum(ml,mh)-1)*(low["face"][:,core]-high["face"][:,core])
    time=cash-equal
    decisive=both&sequence&(cash>1e-7)&(equal<-1e-7)
    return dict(target_forced_earlier=int(support.sum()),target_earlier_and_actual_replacement=int(switched.sum()),
                target_then_core_both_earlier=int(sequence.sum()),sequence_C_voluntary=int((sequence&low["voluntary"][:,core]).sum()),
                sequence_C_forced=int((sequence&low["forced"][:,core]).sum()),core_earlier=int((ml<mh).sum()),
                sequence_both_C_exits=int((sequence&both).sum()),sequence_timing_decisive=int(decisive.sum()),
                both_C_exits=int(both.sum()),lower_only=int(((ml<=h)&(mh>h)).sum()),
                higher_only=int(((mh<=h)&(ml>h)).sum()),both_survive=int(((mh>h)&(ml>h)).sum()),
                actual_payout=interval(cash,indices),delta_dividends=interval(dd,indices),delta_residual=interval(dl,indices),
                delta_equity_gain=interval(eq,indices),delta_trained=interval(low["trained"][:,core]-high["trained"][:,core],indices),
                utilization=interval(low["utilization"]-high["utilization"],indices),
                both_exit_actual_payout_change=mean(cash[both]),both_exit_same_date_change=mean(equal[both]),
                both_exit_timing=mean(time[both]),decisive_path_ids=np.flatnonzero(decisive).tolist())


def substitution(r):
    result={}
    for desc,picks in (("parts_to_cores",[0,1,2,3]),("raw_to_middle",[4,5,6,7]),("all",list(range(8)))):
        vals={k.removeprefix("switch_"):float(v[:,picks].sum()) for k,v in r.items() if k.startswith("switch_") and k!="switch_lost"}
        result[desc]=vals
    return result


def selected_example(cell,seed,r):
    for pair,(b,g,edges) in enumerate(SOURCING[:4]):
        for idx in np.flatnonzero(r["switch_transferred_delivery"][:,pair]>1e-8):
            lost=int(r["switch_lost"][idx,pair]); peer=next(j for j in SELL[list(edges)] if j!=lost)
            return dict(cell=cell,seed=seed,path=int(idx),buyer=NAMES[b],lost=NAMES[lost],survivor=NAMES[peer],
                        exit_period=int(r["exit_dates"][idx,lost]),next_8_peer_deliveries=float(r["switch_alternative_delivered"][idx,pair]),
                        additional_attributable_units=float(r["switch_transferred_delivery"][idx,pair]),
                        additional_order=float(r["switch_transferred_order"][idx,pair]))
    return None


def compare():
    torch.set_num_threads(1)
    n,h=DESIGN["paths"],DESIGN["periods"];idx=np.random.default_rng(2026120213).integers(n,size=(4000,n))
    gamma=.98;actual_sources=sources()
    results=dict(design=DESIGN,common_init=sha(OUT/"common_init.pt"),sources=actual_sources,
                 checkpoints={},cell_metrics={},contrasts={},pressure={},rule={},switch_examples={},
                 amounts="lower quote minus higher quote for every probe; mean across all held-out paths unless restricted")
    rows=[];diffrows=[];switchrows=[];proberows=[]
    for cell in ("A","C"):
        r,_=assess(setup(cell),Rule());results["rule"][cell]=r
    total_periods=0
    init_tensors=None
    baseline_paths={}
    for seed in (45,46,47,48):
        paths={}
        for cell,(copies,mode) in CELLS.items():
            key=f"{cell}_{seed}";folder=OUT/key;end=read(folder/"finished.json");verified=read(folder/"verified.json")
            if not (end["updates"]==1000 and end["sources"]==actual_sources and end["common_init"]==results["common_init"]
                    and verified["all_path_arrays_equal"] and verified["weight"]==end["weights"]["1000"]):raise ValueError(key)
            w=torch.load(folder/"step_0000.pt",map_location="cpu",weights_only=True)
            if init_tensors is None:init_tensors=(w["actor"],w["critic"])
            if not all(torch.equal(v,init_tensors[i][k]) for i,name in enumerate(("actor","critic")) for k,v in w[name].items()):
                raise ValueError("Unmatched initialization")
            total_periods+=end["market_periods"]
            stage={}
            for step in STEPS:
                s,r=sample(folder,step,final=end);stage[str(step)]=s
                if step==0:
                    if copies in baseline_paths:
                        for j in ("payout","gain","core_q","exit_dates","bank_pv"):
                            np.testing.assert_array_equal(baseline_paths[copies][j],r[j])
                    else:baseline_paths[copies]={j:r[j] for j in ("payout","gain","core_q","exit_dates","bank_pv")}
                rows.append(dict(cell=cell,seed=seed,step=step,capacity=s["capacity"],late_util=s["utilization"],
                      late_total_q=s["late_q"],late_C1=s["core_late"][0],late_C2=s["core_late"][1] if copies==2 else "",
                      per_period_q=s["q"],per_period_loans=s["loans_per_period"],bank_loss=s["bank_loss_per_path"],
                      live_C=s["types_alive"]["C"],live_A=s["types_alive"]["A"],live_B=s["types_alive"]["B"],
                      live_X=s["types_alive"]["X"],all_types=s["all_types"],all_individuals=s["all_original_live"],
                      PV_C1_payout=s["payout"][0],PV_C1_gain=s["net_equity_gain"][0]))
            if verified["trace"]!=s["trace"]:raise ValueError("Reload trace mismatch")
            paths[cell]=r
            results["checkpoints"][key]=stage
            results["cell_metrics"][key]=dict(train_periods=end["market_periods"],max_train_ledger_error=end["max_ledger_error"],
                    max_train_equity_error=end["max_equity_error"],reload_exact=True,
                    utilization=interval(r["utilization"],idx),all_types=s["all_types"],
                    paths_with_late_utilization_over_5pct=int((r["utilization"]>.05).sum()),
                    active_silent=int(((r["type_live"].all(1))&(r["late_q"]<1e-8)).sum()),switch=substitution(r))
            if copies==2:
                example=selected_example(cell,seed,r)
                if example:results["switch_examples"][key]=example
                for group,data in substitution(r).items(): switchrows.append(dict(cell=cell,seed=seed,group=group,**data))
            results["pressure"][key]={}
            for probe,core,shift,supplier in probes(copies):
                sm,pr=sample(folder,1000,probe,final=end)
                targets=[j for j in range(2,6) if s["firms_present"][NAMES[j]]] if supplier is None else [supplier]
                low,high=(pr,r) if shift<0 else (r,pr)
                measure=diagnose(low,high,core,targets,h,gamma,idx)
                measure.update(shift=shift,adjusted_core=NAMES[core],affected_offer_count=sm["changes"])
                direction=1. if shift<0 else -1.
                measure["probe_minus_native"]={k:dict(mean=direction*measure[k]["mean"],
                         ci95=sorted(direction*x for x in measure[k]["ci95"])) for k in
                         ("actual_payout","delta_dividends","delta_residual","delta_equity_gain","delta_trained","utilization")}
                results["pressure"][key][probe]=measure
                proberows.append(dict(cell=cell,seed=seed,probe=probe,shift_vs_native=shift,offers_changed=sm["changes"],
                     probe_minus_native_payout=direction*measure["actual_payout"]["mean"],
                     probe_minus_native_gain=direction*measure["delta_equity_gain"]["mean"],
                     probe_minus_native_trained=direction*measure["delta_trained"]["mean"],
                     probe_minus_native_utilization=direction*measure["utilization"]["mean"],
                     delta_payout_low_minus_high=measure["actual_payout"]["mean"],delta_div=measure["delta_dividends"]["mean"],
                     delta_liq=measure["delta_residual"]["mean"],delta_net_equity=measure["delta_equity_gain"]["mean"],
                     delta_training_reward=measure["delta_trained"]["mean"],delta_util=measure["utilization"]["mean"],
                     **{k:measure[k] for k in ("target_forced_earlier","target_earlier_and_actual_replacement",
                       "target_then_core_both_earlier","sequence_C_voluntary","sequence_C_forced","sequence_both_C_exits",
                       "sequence_timing_decisive","both_C_exits","lower_only","higher_only","both_survive",
                       "both_exit_actual_payout_change","both_exit_same_date_change","both_exit_timing")}))
        ops={"B-A":{"B":1,"A":-1},"D-C":{"D":1,"C":-1},"C-A":{"C":1,"A":-1},
             "D-B":{"D":1,"B":-1},"interaction":{"D":1,"C":-1,"B":-1,"A":1}}
        effects={}
        for k,coeff in ops.items():
            estimates={}
            for metric in ("utilization","late_q","q","loans","bank_loss","all_types","payout_per_core","gain_per_core"):
                def get(c):
                    a=paths[c]
                    if metric=="all_types": return a["type_live"].all(1).astype(float)
                    if metric in ("payout_per_core","gain_per_core"):
                        return a[metric.split("_")[0]][:,:CELLS[c][0]].mean(1)
                    return a[metric]
                estimates[metric]=interval(sum(v*get(c) for c,v in coeff.items()),idx)
            effects[k]=estimates
            diffrows.append(dict(seed=seed,contrast=k,**estimates["utilization"]))
        results["contrasts"][str(seed)]=effects
    results["equal_seed_contrasts"]={k:{metric:float(np.mean([z[k][metric]["mean"] for z in results["contrasts"].values()]))
                     for metric in next(iter(results["contrasts"].values()))[k]} for k in ops}
    results["total_training_market_periods"]=total_periods
    write_json(OUT/"comparison.json",results)
    write_csv(OUT/"checkpoint_summary.csv",rows);write_csv(OUT/"factorial_contrasts.csv",diffrows)
    write_csv(OUT/"actual_switching.csv",switchrows);write_csv(OUT/"pressure_tests.csv",proberows)
    return results


if __name__=="__main__":
    result=compare()
    print(json.dumps(result["equal_seed_contrasts"],indent=1),flush=True)
