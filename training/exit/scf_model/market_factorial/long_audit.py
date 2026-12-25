"""Compare the independent long-run environment to the archived D45 ledger."""
import numpy as np
import torch
from market_factorial import spot_train
from market_factorial.long_layout import Layout, PHASES, config
from market_factorial.long_market import Market
from market_factorial.long_policy import Policy, Trainer, models


class Tickets:
    needs_obs = False

    def __init__(self, layout):
        self.layout = layout
        self.period = 0

    def act(self, stage, m, ids, obs, mask):
        layout = self.layout
        k, w = layout.copies,layout.width[stage]
        rng = np.random.default_rng(np.random.SeedSequence([3701,self.period,PHASES.index(stage)]))
        a = rng.uniform(.15,.92,(*mask.shape[:2],w))
        terms = rng.integers(0,3,(*mask.shape[:2],layout.categories.get(stage,0)))
        if stage in ("core","middle"):
            start = 0 if stage=="core" else 2*k
            a[:,:,start::5] *= 2
        if stage=="exit":
            a.fill(0.)
            if self.period in (4,11):
                a[(self.period//4)%layout.firms,::3,0] = 1.
        return a,terms


def ledger_audit():
    k, count, periods = 2,19,30
    layout = Layout(k)
    old = spot_train.SpotMarket(spot_train.config(),count)
    new = Market(config(k),count)
    twin = Market(config(k,"ocf_after_interest"),count)
    actions = Tickets(layout)
    rng = np.random.default_rng(741630)
    worst = residual = 0.
    fields = ("cash","stock","fixed","ledger","principal","estate_p","estate_i","estate_trade","trading","resolved")
    for m in (old,new,twin):
        m.stock[:,layout.middle,0] = .35
        m.stock[:,layout.source,0] = .5
        m.ledger[:,:,1] = .40
        m.principal[:,layout.source] = .5
        m.old_rate[:,layout.source] = .04
    for day in range(periods):
        actions.period = day
        px = rng.normal(24.,(4/3)**.5,count)
        _,old_end,reference = old.step(actions,px)
        rd,ed,fd = new.step(actions,px)
        ro,eo,fo = twin.step(actions,px)
        np.testing.assert_array_equal(old_end,ed)
        np.testing.assert_array_equal(ed,eo)
        for field in fields:
            aa,bb = getattr(old,field),getattr(new,field)
            worst = max(worst,float(np.abs(aa.astype(float)-bb).max()))
            np.testing.assert_allclose(aa,bb,rtol=0,atol=1e-8)
            np.testing.assert_array_equal(bb,getattr(twin,field))
        for field in ("payout","bank","gain","produced","delivered","dividends","surplus","paid_interest","paid_principal","issued","paid_trade","writeoff"):
            np.testing.assert_allclose(reference[field],fd[field],atol=1e-8,rtol=0)
        np.testing.assert_allclose(rd[:,1:],fd["dividends"]+fd["surplus"])
        np.testing.assert_allclose(ro[:,1:],old.prior[:,:,3]-reference["paid_interest"],atol=1e-8,rtol=0)
        np.testing.assert_array_equal(rd[:,0],ro[:,0])
        residual = max(residual,fd["accounting_error"],fo["accounting_error"])
    return dict(paired_market_periods=count*periods,maximum_state_difference=worst,max_ledger_residual=residual)


def resume_audit(device="cpu", k=2):
    cfg = config(k)
    cfg["training"].update(parallel_markets=8,rollout_periods=4)
    actor,critic = models(cfg,93)
    init = dict(actor=actor.state_dict(),critic=critic.state_dict())
    first = Trainer(cfg,93,device,init)
    first.update()
    import copy
    recovery = copy.deepcopy(first.checkpoint())
    expected = first.update()
    second = Trainer(cfg,93,device,init)
    second.restore(recovery)
    actual = second.update()
    if expected != actual:
        raise AssertionError((expected,actual))
    for a,b in zip(first.actor.parameters(),second.actor.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    return dict(device=device,copies=k,updates=second.updates,exact=True)


if __name__=="__main__":
    import json
    torch.set_num_threads(1)
    print(json.dumps(ledger_audit()))
    print(json.dumps(resume_audit()))
