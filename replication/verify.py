"""Recalculate the appendix evidence using only the Python standard library."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def group(rows, *fields):
    out = defaultdict(list)
    for row in rows:
        key = tuple(row[f] for f in fields)
        out[key[0] if len(key) == 1 else key].append(row)
    return dict(out)


def avg(rows, col):
    return mean(float(r[col]) for r in rows)


def check(actual, target, tol=1e-8):
    if isinstance(target, (int, float)) and isinstance(actual, (int, float)):
        ok = math.isclose(actual, target, abs_tol=tol, rel_tol=0)
    else:
        ok = actual == target
    if not ok:
        raise ValueError(f"Mismatch: calculated {actual}, expected {target}")


def verify_files():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, rel = line.split("  ", 1)
        data = (ROOT / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"File changed: {rel}")
    print(f"SHA-256 OK   {len(lines)} files")


def pricing():
    ref = read("A/benchmark")
    check(len(ref), 1000)
    check(len({r["seed"] for r in ref}), 1000)
    check(avg(ref, "profit_gain"), .851062845)
    check(sum(r["cycle"] == "1" for r in ref), 635)
    print(f"A1  Benchmark: delta {avg(ref,'profit_gain'):.2%}; 635/1000 fixed")
    markets = group(read("A/pricing"), "algo", "market")
    results = {}
    for (alg, market), rows in markets.items():
        n = (32 if market == "重复" else 128) if alg in ("Q-learning","Dyna-Q") else 12
        check(len(rows), n)
        check(len(group(rows, "seed")), n)
        if market != "重复":
            continue
        results[alg] = {k:avg(rows,k) for k in ("price","delta","gain","cut_pv","cut_now","rival_next")}
        print(f"    {alg:11} n={n} | delta {avg(rows,'delta'):6.2%} | one cut PV {avg(rows,'cut_pv'):+.5f} | gain/period {avg(rows,'gain'):.5f}")
    check(results["Dyna-Q"]["cut_pv"], -.14552, .000005)
    fixed = group([r for r in read("A/memory") if r["role"]=="fixed"], "market","algorithm","memory")
    effects = {}
    for x in read("A/memory_intervals"):
        k, j = x["comparison"].split("-")
        def lookup(label):
            g = fixed[x["market"],x["algorithm"],label]
            return {v["seed"]:float(v[x["metric"]]) for v in g}
        a, b = lookup(k), lookup(j)
        check(a.keys(),b.keys())
        check(len(a),12)
        ds = [a[s]-b[s] for s in a]
        check(mean(ds), float(x["mean"]))
        if x["market"]=="price" and x["comparison"]=="K8-K1" and x["metric"]=="delta":
            effects[x["algorithm"]] = mean(ds)
    print("A2  Price-only K8 - K1 (pp):", {k:round(v*100,2) for k,v in effects.items()})
    seeds = {(r["memory"],r["seed"]):r for r in read("A/opening_seeds")}
    # Every path is paired. Count the 12 trained models, not the 6,144 paths, as replications.
    paths = group(read("A/opening_paths"), "memory","seed")
    check(len(paths), 24)
    check(paths.keys(), seeds.keys())
    for key, g in paths.items():
        check(len(g), 512)
        check(len(group(g,"path")),512)
        r = seeds[key]
        for k, col in [("cold_low","init1"),("cold_high","init2"),("base","overall")]:
            check(avg(g,k),float(r[col]))
        check(mean(float(t["base"]) > 1.75 for t in g),float(r["high"]))
        for k, col in [("earlier_swap","early_switch"),("noise_swap","noise_switch")]:
            switched = [(float(t["base"])>1.75)!=(float(t[k])>1.75) for t in g]
            check(mean(switched),float(r[col]))
    openings = {}
    for k,g in group(seeds.values(),"memory").items():
        openings[k] = {c:avg(g,c) for c in ("init1","init2","high","early_switch","noise_switch")}
        print(f"A3  {k} | low {avg(g,'init1'):.4f} | high {avg(g,'init2'):.4f} | random high paths {avg(g,'high'):.2%}")
    check(openings["K8"]["init1"],1.4854,.00005)
    check(openings["K8"]["init2"],1.9999,.00005)
    return dict(reference=avg(ref,"profit_gain"),pricing=results,delta_change=effects,openings=openings)


def credit():
    panel = group(read("B/competition"),"algorithm","market","stage")
    market = {}
    for algo in ("qlearning","dyna","reinforce","mappo"):
        on, off = [panel[algo,"repeated",stage] for stage in ("open","closed")]
        check(set(group(on,"seed")),set(group(off,"seed")))
        market[algo] = {k:avg(on,k)-avg(off,k) for k in ("profit","price","sales")}
        print(f"B1  {algo:11} | purchases {market[algo]['sales']*100:+.2f} pp | profit {market[algo]['profit']:+.4f}")
    diag = read("B/coordination")
    check(Counter(r["kind"] for r in diag),Counter(fixed=7,rotate=5))
    check(sum(int(r["full_stable"]) for r in diag),3)
    check(sum(int(r["sample_stable"]) for r in diag),10)
    check(avg(panel["mappo","repeated","open"],"one"),.9996614456)
    print("B2  MAPPO: 7 fixed, 5 alternating; stability 10/12 on sample, 3/12 on full probes")
    grid = group(read("B/funding_grid"),"market_id")
    check(len(grid),121)
    # Only asymmetric environments admitting both pure role assignments.
    chosen = set()
    for name,pair in grid.items():
        check(len(pair),2)
        check(pair[0]["pure_profiles"],pair[1]["pure_profiles"])
        if pair[0]["pure_profiles"]=="A|B" and float(pair[0]["pv_A"])!=float(pair[0]["pv_B"]):
            chosen.add(name)
    check(len(chosen),30)
    sample = read("B/funding")
    check(len(sample),240)
    check(set(group(sample,"market_id")),chosen)
    groups = group(sample,"market_id","algorithm")
    check(len(groups),60)
    for (name,algo),g in groups.items():
        check(len(group(g,"seed")),4)
        ref = next(r for r in grid[name] if r["algorithm"]==algo)
        for key in ("pv_A","pv_B","pA","pB","a_only","b_only"):
            check(avg(g,key),float(ref[key]))
    funding = {}
    for algo,g in group(sample,"algorithm").items():
        aligned = sum((float(r["pv_A"])-float(r["pv_B"]))*(float(r["pA"])-float(r["pB"]))>0 for r in g)
        check(aligned,120)
        funding[algo] = dict(aligned=aligned,matches=sum(int(r["match"]) for r in g))
        print(f"B3  {algo:11} | lower cost opens more often {aligned}/120 | equilibrium matches {funding[algo]['matches']}/120")
    for alg in ("reinforce","mappo"):
        val = [r for r in read("B/validation") if r["market_id"]=="T01_S200" and r["algorithm"]==alg]
        check(len(val),12)
        print(f"    {alg} | independent static validation: mean opening {(avg(val,'pA')+avg(val,'pB'))/2:.2%}")
    return dict(open_minus_closed=market,funding=funding)


def chain():
    warm = read("C/paired_warm")
    check(len(group(warm,"seed")),6)
    check(avg(warm,"score_after"),avg([r for r in read("C/warm") if r["copies"]=="3"],"test_macro"))
    print(f"C1  Training score: {avg(warm,'score_before'):.2%} -> {avg(warm,'score_after'):.2%}")
    rewards = group(read("C/rewards"),"copies","objective")
    sizes = {}
    for n in "123":
        aa, bb = [rewards[n,obj] for obj in ("payout","ocf_after_interest")]
        check(len(aa),6)
        check(len(bb),6)
        for g in (aa,bb):
            check(len(group(g,"seed")),6)
            for r in g:
                check(float(r["sustained"]),int(r["sustained_paths"])/192)
        sizes[n] = [sum(int(t["sustained_paths"]) for t in g) for g in (aa,bb)]
        print(f"C1  {n} firms/type | sustained paths {sizes[n][0]} -> {sizes[n][1]} / 1152")
    check(sizes["3"],[307,830])
    for r in read("C/reward_intervals"):
        a,b = [avg(rewards[r["copies"],obj], r["metric"]) for obj in ("payout","ocf_after_interest")]
        check(b-a,float(r["mean"]))
    coord = read("C/coordination")
    check(len(coord),144)
    check(len(group(coord,"test","seed","firm")),144)
    intervals = {(r["test"],r["case"]):r for r in read("C/coordination_intervals")}
    matrices = {}
    for test,g in group(coord,"test").items():
        by_seed = group([r for r in g if r["firm"].startswith("C")],"seed")
        check(len(by_seed),6)
        for t in by_seed.values():
            check({r["firm"] for r in t},{"C1","C2","C3"})
        m = {key:mean(avg(t,key) for t in by_seed.values()) for key in ("base","alone","others","all")}
        for k,v in m.items():
            check(v,float(intervals[test,k]["mean"]))
        matrices[test] = m
        print(f"C2  {test:6} | C, alone {m['alone']-m['base']:+.2f} | all {m['all']-m['base']:+.2f} | follow {m['all']-m['others']:+.2f}")
    for r in read("C/coordination_effects"):
        a, b = {"alone":("alone","base"),"all":("all","base"),"follow":("all","others")}[r["contrast"]]
        g = [t for t in coord if t["firm"].startswith(r["firm"]) and t["test"]==r["test"]]
        diff = [avg(t,a)-avg(t,b) for t in group(g,"seed").values()]
        check(mean(diff),float(r["mean"]))
        check(sum(v>0 for v in diff),int(r["positive"]))
    ex = group(read("C/exit"),"冲击后期数","指标")
    first = {}
    for r in read("C/exit_intervals"):
        t,col = r["冲击后期数"],r["指标"]
        g = ex[t,col]
        check(len(group(g,"种子")),6)
        diff = mean(float(x["退出"])-float(x["对照"]) for x in g)
        check(diff,float(r["差值"]))
        if t=="1":
            first["remaining" if col.startswith("C1") else "market"] = diff
    print(f"C3  First period | remaining {first['remaining']:+.3f} | market {first['market']:+.3f}")
    resources = {k:avg(g,"profit_per_firm") for k,g in group(read("C/resources"),"condition").items()}
    for r in read("C/resource_intervals"):
        check(resources[r["first"]]-resources[r["second"]],float(r["mean"]))
    print("    Opening design, C profit per 100 periods:", [round(x,2) for x in resources.values()])
    return dict(sustained_counts=sizes,cashflow=matrices,exit_first=first,resources=resources)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json",type=Path,help="Write calculated estimates to a JSON file")
    p.add_argument("--skip-hashes",action="store_true",help="For a modified local research copy only")
    args = p.parse_args()
    if not args.skip_hashes:
        verify_files()
    result = {"A":pricing(),"B":credit(),"C":chain()}
    if args.json:
        args.json.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("All numeric checks passed.")
