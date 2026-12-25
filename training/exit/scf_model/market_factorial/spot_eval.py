"""Paired original-D45 and spot-delivery evaluation on the published 192 price paths."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from market import DISCOUNT, EARLY, PRICE, Q, TERM, UPFRONT
from market_factorial import evaluation as ev, opening_finance as original
from market_factorial.compare_opening_finance import OpeningSampler
from market_factorial.economy import BUY, NAMES
from market_factorial.spot_market import SpotMarket
from market_factorial.spot_train import SPECIAL, load_checkpoint
from train import sha, write_json


N = ev.DESIGN["paths"]
H = ev.DESIGN["periods"]
POSITIVE = 1e-6
BASE_METRICS = ("output","parts_order","parts_accepted","parts_delivered","raw_order","raw_response",
                "raw_delivered","raw_order_value","raw_order_above_cost","raw_deal_value",
                "raw_output","parts_output","middle_closing_input","middle_closing_finished",
                "active_middle","active_source","new_bank_draw")
NEW_METRICS = ("intent_requested","preaccepted","parts_possible","parts_chosen_possible",
               "locked","free_after_intent","free_at_buy","reserve_used","reserve_released",
               "raw_wanted_cod","raw_source_capacity_gap","raw_units_if_unlocked","extra_raw","extra_parts",
               "cash_binding_middle","cash_binding_with_lock","raw_actual_cod","parts_actual_cod")
METRICS = BASE_METRICS+NEW_METRICS


class PairedSampler(OpeningSampler):
    """Keep the old action stream and financing stream. New decisions use separate streams."""
    def __init__(self,actor,is_new,example=False):
        super().__init__(actor)
        self.is_new = is_new
        seed = ev.DESIGN["action_seed"]
        self.generators = {s:torch.Generator().manual_seed(seed+100+j) for j,s in enumerate(SPECIAL)}
        self.example = example
        self.samples = {}

    @torch.no_grad()
    def act(self,s,m,ids,obs,mask):
        if s in SPECIAL:
            x = torch.from_numpy(obs)
            mean,sd,_ = self.actor.parameters_at(s,x)
            raw = mean+sd*torch.randn(mean.shape,generator=self.generators[s])
            action = torch.where(getattr(self.actor,"positive_"+s),raw.clamp_min(0),raw.clamp(0,1))
            a = (action*torch.from_numpy(mask)).numpy().astype(float)
            terms = np.empty((len(ids),m.n,0),int)
        else:
            a,terms = super().act(s,m,ids,obs,mask)
        if self.is_new and s=="intent":
            self.wished = (m.offers[:,:8,Q].reshape(m.n,2,4)*a[:,:,:4:2].transpose(1,2,0)).sum((1,2))
        if self.is_new and s=="confirm":
            self.sellable = m.stock[:,2:6,1]+np.minimum(m.stock[:,2:6,0],m.locked[:,2:6]/m.cost[2:6])
        if self.example and (m.age[0]<8 or m.age[0] in (255,256,511)):
            data = self.samples.setdefault(s,dict(period=[],role_ids=[],observation=[],valid=[],action=[],term=[]))
            for k,v in (("period",int(m.age[0]+1)),("role_ids",ids),("observation",obs[:,0]),
                        ("valid",mask[:,0]),("action",a[:,0]),("term",terms[:,0])):
                data[k].append(np.array(v,copy=True))
        return a,terms


def same_stage_raw(shadow,market,wanted,supply,budget):
    # Same orders, fixed willingness, supply and invoices. This shadow only clears raw goods.
    shadow.stock.fill(0.)
    shadow.cash.fill(0.)
    shadow.locked.fill(0.)
    shadow.offers[:,8:] = market.offers[:,8:]
    shadow.stock[:,6:,0] = supply
    shadow.cash[:,2:6] = budget
    return shadow.clear_raw(wanted)


def period_metrics(m,f,sampler,shadow):
    order = f["ordered"]
    parts = f["delivered"][:,:8]
    raw = f["delivered"][:,8:]
    raw_order = order[:,8:]
    price = m.offers[:,8:,PRICE]
    active = f["eligible"] & ~f["voluntary"]
    chosen = f["raw_willing"] if shadow is not None else f["accepted"][:,8:]
    v = dict(output=f["produced"][:,:2].sum(1),parts_order=order[:,:8].sum(1),
             parts_accepted=f["accepted"][:,:8].sum(1),parts_delivered=parts.sum(1),
             raw_order=raw_order.sum(1),raw_response=chosen.sum(1),raw_delivered=raw.sum(1),
             raw_order_value=(raw_order*price).sum(1),
             raw_order_above_cost=(raw_order*(price>=m.cost[6])).sum(1),
             raw_deal_value=(raw*price).sum(1),raw_output=f["produced"][:,6:].sum(1),
             parts_output=f["produced"][:,2:6].sum(1),middle_closing_input=m.stock[:,2:6,0].sum(1),
             middle_closing_finished=m.stock[:,2:6,1].sum(1),active_middle=active[:,2:6].sum(1),
             active_source=active[:,6:].sum(1),new_bank_draw=f["draws"].sum(1))
    if shadow is None:
        return np.stack([v[k] if k in v else np.zeros(m.n) for k in METRICS],axis=1)
    wanted = chosen.reshape(m.n,4,2)
    free = f["free_at_purchase"]
    locked = f["locked_at_intent"]
    short = f["raw_willing_cash"] > free+1e-8
    unblocked = raw.sum(1)
    if (short & (locked>1e-8)).any():
        actual = same_stage_raw(shadow,m,wanted,f["raw_capacity"],free).reshape(m.n,8)
        np.testing.assert_allclose(actual,raw,rtol=1e-10,atol=1e-8)
        unblocked = same_stage_raw(shadow,m,wanted,f["raw_capacity"],free+locked).sum((1,2))
    pre = f["preaccepted"].reshape(m.n,2,4).sum(1)
    chosen_parts = f["parts_willing"].reshape(m.n,2,4).sum(1)
    used = f["made_for_orders"][:,2:6]*m.cost[2:6]
    if (used-locked>1e-8).any() or (parts-f["preaccepted"]>1e-8).any() or np.any(m.locked):
        raise ArithmeticError("Reservation or customer cap failed on a held-out trade")
    v.update(intent_requested=sampler.wished,preaccepted=pre.sum(1),
             parts_possible=np.minimum(pre,sampler.sellable).sum(1),
             parts_chosen_possible=np.minimum(chosen_parts,sampler.sellable).sum(1),
             locked=locked.sum(1),free_after_intent=(f["free_at_intent"]*active[:,2:6]).sum(1),
             free_at_buy=(free*active[:,2:6]).sum(1),reserve_used=used.sum(1),
             reserve_released=(locked-used).sum(1),raw_wanted_cod=f["raw_willing_cash"].sum(1),
             raw_source_capacity_gap=np.maximum(0,wanted.sum(1)-f["raw_capacity"]).sum(1),
             raw_units_if_unlocked=unblocked,extra_raw=f["extra_produced"][:,6:].sum(1),
             extra_parts=f["extra_produced"][:,2:6].sum(1),cash_binding_middle=short.sum(1),
             cash_binding_with_lock=(short & (locked>1e-8)).sum(1),
             raw_actual_cod=f["cash_on_delivery"][:,8:].sum(1),parts_actual_cod=f["cash_on_delivery"][:,:8].sum(1))
    return np.stack([v[k] for k in METRICS],axis=1)


def metrics_summary(values,is_new):
    keys = METRICS if is_new else BASE_METRICS
    result = {name:float(v) for name,v in zip(keys,values)}
    volume = result["raw_order"]
    result["raw_weighted_offer"] = result["raw_order_value"]/volume if volume>0 else None
    result["raw_share_at_cost"] = result["raw_order_above_cost"]/volume if volume>0 else None
    quantity = result["raw_delivered"]
    result["raw_weighted_sale_price"] = result["raw_deal_value"]/quantity if quantity>0 else None
    return result


def reconcile_step(m,f,opening_stock,opening_cash,opening_ledger,is_new):
    """Independently reconstruct physical stocks and every outstanding maturity bucket."""
    raw = f["delivered"][:,8:].reshape(m.n,4,2)
    parts = f["delivered"][:,:8].reshape(m.n,2,4)
    production = f["produced"]
    goods = opening_stock
    goods[:,6:,0] += production[:,6:]-raw.sum(1)
    goods[:,2:6,0] += raw.sum(2)-production[:,2:6]
    goods[:,2:6,1] += production[:,2:6]-parts.sum(1)
    goods[:,:2] += parts.reshape(m.n,2,2,2).sum(3)-production[:,:2,None]
    exited = f["voluntary"] | f["forced"]
    below_zero = max(0., -float(goods.min()))
    goods[exited] = 0.
    goods_error = max(below_zero,float(np.abs(goods-m.stock).max()))

    budget = opening_cash + f["draws"]
    if is_new:
        budget[:,2:6] -= f["locked_at_intent"]
    early_face = opening_ledger.sum(2)*m.offers[:,:,EARLY]*m.early_accept
    cash_factor = 1-m.offers[:,:,DISCOUNT]
    for lo,hi,src,dst,customers,suppliers in ((0,8,0,2,2,4),(8,16,2,6,4,2)):
        face = early_face[:,lo:hi].reshape(m.n,customers,suppliers)
        discounted = (early_face[:,lo:hi]*cash_factor[:,lo:hi]).reshape(m.n,customers,suppliers)
        ratio = np.minimum(1.,np.maximum(0.,budget[:,src:src+customers])/np.maximum(1e-10,discounted.sum(2)))
        face *= ratio[:,:,None]
        paid = discounted*ratio[:,:,None]
        budget[:,src:src+customers] -= paid.sum(2)
        budget[:,dst:dst+suppliers] += paid.sum(1)
    remainder = early_face.copy()
    for bucket in range(opening_ledger.shape[2]):
        retired = np.minimum(remainder,opening_ledger[:,:,bucket])
        opening_ledger[:,:,bucket] -= retired
        remainder -= retired
    invoice = f["delivered"]*m.offers[:,:,PRICE]*(1-m.offers[:,:,UPFRONT])
    expected = invoice[:,:,None]*(m.offers[:,:,TERM,None]==m.terms)
    expected[:,:,:-1] += opening_ledger[:,:,1:]
    expected *= (~exited[:,BUY])[:,:,None]
    bills_error = float(np.abs(expected-m.ledger).max())
    if is_new:
        bills_error = max(bills_error,float(np.abs(f["issued"]-invoice).max()))
    if max(goods_error,bills_error)>=1e-6:
        raise ArithmeticError(f"Independent goods/invoice reconciliation failed: {goods_error}, {bills_error}")
    return goods_error,bills_error


def assess(weight,is_new,example=False):
    cfg,actor = load_checkpoint(weight) if is_new else ev.load_weight(weight)
    m = SpotMarket(cfg,N) if is_new else original.OpeningMarket(cfg,N)
    shadow = SpotMarket(cfg,N) if is_new else None
    policy = PairedSampler(actor,is_new,example)
    px = np.random.default_rng(ev.DESIGN["price_seed"]).normal(
        m.cfg["price_mean"],m.cfg["price_variance"]**.5,(H,N))
    torch.manual_seed(ev.DESIGN["action_seed"])
    sums = np.zeros((2,N,len(METRICS)))
    series = np.zeros((H,len(METRICS)))
    active_late = np.zeros(N,int)
    gain = np.zeros((N,8))
    payout = np.zeros_like(gain)
    cumulative_gain = np.zeros_like(gain)
    cumulative_payout = np.zeros_like(gain)
    bank = np.zeros(N)
    bank_loss = np.zeros(N)
    voluntary = np.zeros((N,8),bool)
    forced = np.zeros_like(voluntary)
    dates = np.full((N,8),H+1,int)
    initial_equity = m.equity()
    max_ledger,max_equity,max_goods,max_bills = 0.,0.,0.,0.
    trace = hashlib.sha256()
    for t in range(H):
        starting_stock,starting_cash,starting_ledger = m.stock.copy(),m.cash.copy(),m.ledger.copy()
        r,end,f = m.step(policy,px[t])
        ge,be = reconcile_step(m,f,starting_stock,starting_cash,starting_ledger,is_new)
        max_goods,max_bills = max(max_goods,ge),max(max_bills,be)
        vals = period_metrics(m,f,policy,shadow)
        sums[int(t>=H//2)] += vals
        series[t] = vals.mean(0)
        if t >= H//2:
            active_late += vals[:,0]>POSITIVE
        event = f["voluntary"]|f["forced"]
        dates[event] = t+1
        voluntary |= f["voluntary"]
        forced |= f["forced"]
        weight_t = cfg["training"]["discount"]**t
        gain += weight_t*f["gain"]
        payout += weight_t*f["payout"]
        cumulative_gain += f["gain"]
        cumulative_payout += f["payout"]
        bank += weight_t*f["bank"]
        bank_loss += f["bank_loss"].sum(1)
        max_ledger = max(max_ledger,f["accounting_error"])
        max_equity = max(max_equity,np.abs(cumulative_gain-cumulative_payout-f["equity_close"]+initial_equity).max())
        for v in (r,f["produced"][:,:2],event,f["surplus"],f["delivered"],m.trading):
            trace.update(np.ascontiguousarray(v).tobytes())
        if end[:,0].all():
            break
    if max(max_ledger,max_equity) >= 1e-6:
        raise ArithmeticError("Held-out ledger or equity failed")
    avg = sums/(H//2)
    type_live = m.trading.reshape(N,4,2).any(2)
    summary = dict(checkpoint_sha256=sha(weight),trace=trace.hexdigest(),first8=metrics_summary(series[:8].mean(0),is_new),
            first_half=metrics_summary(avg[0].mean(0),is_new),late=metrics_summary(avg[1].mean(0),is_new),
            full_q=float(avg[:,:,0].mean()),sustained_paths=int((active_late>=H//4).sum()),
            any_late_paths=int((active_late>0).sum()),active_late_periods_median=float(np.median(active_late)),
            output_path_median=float(np.median(avg[1,:,0])),
            live_by_type=dict(zip(("C","A","B","X"),type_live.sum(0).tolist())),
            live_all_types=int(type_live.all(1).sum()),voluntary=dict(zip(NAMES,voluntary.sum(0).tolist())),
            forced=dict(zip(NAMES,forced.sum(0).tolist())),gain=dict(zip(NAMES,gain.mean(0).tolist())),
            payout=dict(zip(NAMES,payout.mean(0).tolist())),bank_pv=float(bank.mean()),
            bank_loss_per_path=float(bank_loss.mean()),max_ledger_error=float(max_ledger),max_equity_error=float(max_equity),
            max_physical_inventory_error=max_goods,max_invoice_bucket_error=max_bills)
    records = dict(metric_names=np.array(METRICS),applicable_metrics=np.array(METRICS if is_new else BASE_METRICS),
                   first_half=avg[0],late=avg[1],daily_market_mean=series,late_producing_periods=active_late,
                   voluntary=voluntary,forced=forced,exit_period=dates,live=m.trading,discounted_gain=gain,
                   discounted_payout=payout,bank_pv=bank,bank_loss=bank_loss)
    samples = {s+"_"+k:np.asarray(x) for s,d in policy.samples.items() for k,x in d.items()}
    return summary,records,samples


def atomic_npz(path,**records):
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as out:
        np.savez_compressed(out,**records)
    tmp.replace(path)


def terminal_procurement(weight,expected_trace):
    """Measure whether a solvent middle firm actually submits a raw order while an upstream exists."""
    class ObserveProcurement(PairedSampler):
        def __init__(self,actor):
            super().__init__(actor,True)
            self.rows=np.zeros((N,4,7))

        def act(self,s,m,ids,obs,mask):
            a,t=super().act(s,m,ids,obs,mask)
            if s=="middle":
                available=mask[:,:,[4,9]].any(2).T
                order=a[:,:,[4,9]].sum(2).T
                cash=m.cash[:,2:6]-m.locked[:,2:6]
                needed=m.intent.sum(1)-m.stock[:,2:6,1]-m.stock[:,2:6,0]
                source_room=(m.stock[:,6:,0]+m.cash[:,6:]/m.cost[6:])*m.trading[:,6:]
                useful=available & (needed>1e-8) & (cash>1e-8) & (source_room.max(1)[:,None]>1e-8)
                ample=useful & (cash>=m.cost[6]) & (source_room.max(1)[:,None]>=1.)
                for j,v in enumerate((available,useful,ample,available&(order>1e-8),useful&(order>1e-8),
                                      ample&(order>1e-8),cash*useful)):
                    self.rows[:,:,j]+=v
            return a,t
    torch.set_num_threads(1)
    cfg,actor=load_checkpoint(weight)
    m=SpotMarket(cfg,N)
    policy=ObserveProcurement(actor)
    px=np.random.default_rng(ev.DESIGN["price_seed"]).normal(m.cfg["price_mean"],m.cfg["price_variance"]**.5,(H,N))
    torch.manual_seed(ev.DESIGN["action_seed"])
    trace=hashlib.sha256()
    for t in range(H):
        r,end,f=m.step(policy,px[t])
        for v in (r,f["produced"][:,:2],f["forced"]|f["voluntary"],f["surplus"],f["delivered"],m.trading):
            trace.update(np.ascontiguousarray(v).tobytes())
        if end[:,0].all():
            break
    if trace.hexdigest()!=expected_trace:
        raise ValueError("Instrumenting live procurement changed the terminal replay")
    total=policy.rows.sum((0,1))
    return dict(active_buyer_source_firm_periods=int(total[0]),positive_orders=int(total[3]),
                needs_input_free_cash_source_capacity=int(total[1]),orders_in_those_states=int(total[4]),
                enough_cash_for_one_at_cost_and_one_unit_source_capacity=int(total[2]),
                orders_in_these_ample_states=int(total[5]),mean_free_cash_in_needed_states=float(total[6]/total[1]) if total[1] else None,
                paths_with_ample_state=int((policy.rows[:,:,2].sum(1)>0).sum()))


def evaluate(out,steps):
    torch.set_num_threads(1)
    work = out/"evaluation"
    work.mkdir(parents=True,exist_ok=True)
    original_run = json.loads((original.TRIAL/"finished.json").read_text())
    archived = json.loads((original.EXPERIMENT/"comparison.json").read_text())["checkpoints"]
    for step in steps:
        result = {}
        for label,folder,is_new in (("original",original.TRIAL,False),("spot",out/"D_45",True)):
            weight = folder/f"step_{step:04}.pt"
            if not is_new and sha(weight)!=original_run["weights"][str(step)]:
                raise ValueError("Original D45 checkpoint hash mismatch")
            summary,records,samples = assess(weight,is_new,example=is_new and step==1000)
            if is_new and step==1000:
                again,rep,_ = assess(weight,True)
                if again!=summary:
                    raise ValueError("Terminal checkpoint failed independent reload")
                for k in records:
                    np.testing.assert_array_equal(records[k],rep[k])
                atomic_npz(work/"terminal_sample_actions.npz",**samples)
            if not is_new:
                saved = archived[str(step)]["opening"]
                summary["original_windows_cuda_archive"] = dict(late_q=saved["late_q"],trace=saved["trace"],
                                                                  late_supply_chain=saved["late_supply_chain"])
            path = work/f"{label}_{step:04}.npz"
            atomic_npz(path,**records)
            summary["records_sha256"] = sha(path)
            result[label] = summary
        with np.load(work/f"original_{step:04}.npz") as old,np.load(work/f"spot_{step:04}.npz") as new:
            diff = new["late"][:,0]-old["late"][:,0]
            ix = np.random.default_rng(2026120213).integers(N,size=(4000,N))
            ci = np.quantile(diff[ix].mean(1),[.025,.975])
            result["paired_late_output_delta"] = dict(mean=float(diff.mean()),ci95=ci.tolist())
        write_json(work/f"checkpoint_{step:04}.json",result)
        print(f"{step:4d} late output {result['original']['late']['output']:.7g} -> "
              f"{result['spot']['late']['output']:.7g}, sustained {result['spot']['sustained_paths']}/{N}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",nargs="+",type=int,default=[0,50,500,1000])
    opts=parser.parse_args()
    evaluate(opts.output.resolve(),opts.steps)
