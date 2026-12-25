"""Executable deterministic audits of chronology, the ledger, observations and action support."""
import json
from pathlib import Path
import numpy as np

from features import decision
from market import Market, Q, TERM
from policies import Rule

HERE = Path(__file__).resolve().parent


def close(actual, expected, name):
    if not np.allclose(actual, expected, atol=1e-8):
        raise AssertionError(f"{name}: {actual!r} != {expected!r}")


class Partial(Rule):
    def act(self, stage, m, ids, obs, active):
        a, terms = super().act(stage, m, ids, obs, active)
        if stage == "middle":
            a[0, :, 0] = .37
            a[1, :, 0] = 0
        if stage == "core":
            terms[0, :, 0] = len(m.terms)-1
        return a, terms


class Reject(Rule):
    def act(self, stage, m, ids, obs, active):
        a, terms = super().act(stage, m, ids, obs, active)
        a.fill(0)
        return a, terms


def run(cfg):
    actual = cfg["market"]
    if actual["assembly_capacity"] <= 0 or min(actual["unit_cost"]) <= 0 or actual["price_variance"] < 0:
        raise ValueError("Capacity and unit costs must be positive; price variance must be nonnegative")
    if actual["history_window"] < 1 or len(actual["trade_terms"]) != len(cfg["training"]["initial_term_logits"]):
        raise ValueError("Use a positive window and one maturity logit per allowed term")
    if actual["rule_term"] not in actual["trade_terms"]:
        raise ValueError("The benchmark's payment term must belong to the configured term menu")
    # Fixed audited example; changing an experimental calibration should not change its expected answer.
    c = dict(actual, initial_cash=[8,6,6,4], fixed_assets=[12,0,0,0], unit_cost=[4,2,2,2],
             stock_values=[4,4,2,2,4,4,2], assembly_capacity=2., trade_terms=[1,2,3], history_window=4,
             bank_principal_cap=16., funding_cost=.005, fixed_recovery=.5, rule_prices=[8,8,4,4],
             price_caps=[16,16,8,8], max_contract_rate=.08, rule_down_payment=.5, rule_term=1, rule_target=1.,
             rule_rate=.03, collateral_cash=1., collateral_fixed=.5)
    one = np.array([24.0])
    result = {}
    for allowed, qty, draw in ((False,2/3,0),(True,1,4)):
        m = Market(c,1)
        reward, done, s = m.step(Rule(allowed),one)
        close(s["output"],qty,"reference output")
        close(s["draw_by_firm"][0,0],draw,"reference C loan")
        close(s["accounting_error"],0,"normal cash conservation")
        assert not done[0]
        result["credit" if allowed else "cash_only"] = {"output":float(s["output"][0]),"core_draw":float(s["draw_by_firm"][0,0])}
    m = Market(c,1)
    _,done,s = m.step(Partial(),one)
    close(m.stock[0,0],.37,"one accepted part stored")
    close(s["output"],0,"missing complementary part")
    close(m.ledger[0,0,-1],1.48,"third-period bill at face")
    _,_,_ = m.step(Reject(),one)
    close(m.ledger[0,0,-2],1.48,"maturity shifted after one period")
    m.step(Reject(),one)
    close(m.ledger[0,0,0],1.48,"bill in current due bucket")
    _,done,_ = m.step(Reject(),one)
    close(m.ledger.sum(),0,"old due settled even after refusing new contracts")
    assert not done[0]
    for maturity in c["trade_terms"]:
        mc = dict(c,rule_term=maturity)
        m=Market(mc,1)
        m.step(Rule(),one)
        assert m.ledger[0,0,maturity-1] > 0 and np.count_nonzero(m.ledger[0,0]) == 1

    m = Market(c,1)
    m.ledger[0,0,:2] = [4,4]
    m.offers[0,0,4:6] = [.5,.1]
    m.accept_early[0,0] = 1
    face, due_early = m.early_settlement()
    close(face[0,0],4,"early face")
    close(due_early[0,0],4,"earliest maturity")
    close(m.cash[0,:2],[4.4,9.6],"discounted transfer")
    close(m.ledger[0,0,:2],[0,4],"retirement on both books")

    m = Market(c,1)
    m.cash.fill(0)
    m.principal[0,0] = 8
    m.old_rate[0,0] = .03
    m.ledger[0,0,0] = 5
    _,done,s=m.step(Reject(),one)
    assert done[0]
    close(s["repaid"],6,"fixed collateral sold")
    close(s["loss"],2,"principal writeoff")
    close(s["interest"],0,"uncollected interest")
    close(s["bank_profit"],-2-.005*8,"bank accounting")
    close(s["liquidation_equity"],0,"insolvent shareholders")
    close(s["accounting_error"],0,"liquidation conservation")

    m=Market(c,2)
    _, base, _=decision(m,"bank")
    m.offers[0,1,Q]=3
    m.offers[0,1,TERM]=3
    _, mids, _=decision(m,"middle")
    close(mids[0,0],mids[0,1],"S1 cannot see S2's contract")
    assert np.any(mids[1,0]!=mids[1,1])
    m=Market(c,2)
    _,_,s=m.step(Rule(),np.array([22,26]))
    close(s["output"][0],s["output"][1],"current price hidden until sale")
    close(s["draw"][0],s["draw"][1],"loan chosen before price")
    rng=np.random.default_rng(120)
    m=Market(actual,16)
    class Explore:
        def act(self,stage,m,ids,obs,active):
            a=rng.uniform(0,1,(len(ids),m.n,10))
            return a,rng.integers(0,len(m.terms),(len(ids),m.n,2))
    max_error=0.
    for _ in range(80):
        rew,done,s=m.step(Explore(),rng.normal(actual["price_mean"],actual["price_variance"]**.5,16))
        assert np.isfinite(rew).all() and np.min(m.cash)>-1e-8 and np.min(m.stock)>-1e-8
        assert np.max(m.principal.sum(axis=1)) <= actual["bank_principal_cap"]+1e-8
        assert np.min(m.ledger)>-1e-8
        max_error=max(max_error,s["accounting_error"].max())
    close(max_error,0,"random conserved across normal and default paths")
    result.update(partial_stock=.37,invoice_terms=c["trade_terms"],early_face_retired=4,
                  recovery_on_principal_8=6,randomized_market_periods=1280,max_cash_residual=float(max_error))
    return result


if __name__ == "__main__":
    print(json.dumps(run(json.loads((HERE/"config.json").read_text(encoding="utf-8"))),indent=2))
