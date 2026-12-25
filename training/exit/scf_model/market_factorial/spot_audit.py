"""Deterministic cash, inventory, information, and optimizer regression cases for D45."""
import copy
import json
import numpy as np
import torch

from market_factorial import opening_finance
from market_factorial.spot_market import EXTRA_FIELDS, SpotMarket
from market_factorial.spot_train import START, WIDTHS, SpotTrainer, config
from train import sha


class Tickets:
    needs_obs = True

    def __init__(self,n):
        self.q = np.zeros((n,16))
        self.price = np.full((n,16),8.)
        self.price[:,8:] = 2.
        self.cash_share = np.full((n,16),.25)
        self.cash_share[:,8:] = 1.
        self.pre = np.ones((n,2,4))
        self.final = self.pre.copy()
        self.source = np.ones((n,4,2))
        self.old = np.zeros((n,16))
        self.target = np.zeros((n,8))
        self.views = {}

    def act(self,s,m,ids,obs,mask):
        self.views[s] = (m.cash.copy(),m.locked.copy(),m.stock.copy(),obs[:, :, -len(EXTRA_FIELDS):].copy())
        a = np.zeros((len(ids),m.n,WIDTHS[s]))
        t = np.zeros((len(ids),m.n,4 if s=="core" else 2 if s=="middle" else 0),int)
        if s in ("core","middle"):
            count,first,offset = (4,0,0) if s=="core" else (2,8,4)
            for seller in range(len(ids)):
                for j in range(count):
                    edge = first+seller*count+j
                    k = offset+5*j
                    a[seller,:,k] = self.q[:,edge]
                    a[seller,:,k+1] = self.price[:,edge]/m.price_caps[edge]
                    a[seller,:,k+2] = self.cash_share[:,edge]
                    a[seller,:,k+3] = self.old[:,edge]
        elif s=="intent":
            a[:,:,::2] = self.pre.transpose(2,0,1)
            a[:,:,1::2] = 1.
        elif s=="confirm":
            a[:] = self.final.transpose(2,0,1)
        elif s=="source":
            a[:,:,::2] = self.source.transpose(2,0,1)
            a[:,:,1::2] = 1.
        elif s=="assembly":
            a[:,:,0] = self.target[:,:2].T/2
        elif s=="operations":
            a[:,:,1] = self.target.T
            a[6:,:,1] /= 2
        return a,t


def market_cases():
    cfg = config()
    n = 9
    m = SpotMarket(cfg,n)
    p = Tickets(n)
    # Six units of opening cash, one finished component, and three provisional units.
    p.q[0,[0,4,8]] = [2,1,1]
    m.stock[0,2,1] = 1
    p.q[1,[0,4,8]] = [2,2,1]
    m.cash[1,2] = 1.8
    m.stock[1,2,1] = 1
    p.q[2,[0,8]] = [2,1]
    p.pre[2] = 0
    p.target[2,2] = 1
    p.q[3,[0,8]] = 1
    m.cash[3,2] = 1.8
    p.cash_share[3,[0,8]] = 0
    p.q[4,[0,8]] = [2,1]
    m.ledger[4,8,2] = 8
    p.old[4,8] = 1
    p.q[5,[8,10]] = 2
    m.cash[5,6] = 2
    m.stock[5,6,0] = 1
    p.q[6,0] = 2
    m.stock[6,2,1] = 2
    m.cash[6,2] = 0
    p.q[7,[0,4,8]] = [1,2,1]
    m.stock[7,2,1] = 1
    p.pre[7,0,0] = 0
    p.final[7,1,0] = 0
    p.q[8,[0,8]] = [3,3]
    m.cash[8,0] = 1
    p.cash_share[8,8] = 0
    p.cash_share[8,0] = 1
    m.cash[8,6] = 12
    start_stock = m.stock.copy()
    start_ledger = m.ledger.sum(2).copy()
    _,_,f = m.step(p,np.full(n,24.))
    eq = np.testing.assert_allclose
    assert not f["forced"].any() and not f["voluntary"].any()
    assert list(p.views)==["bank","exit","finance","core","assembly","intent","middle","source",
                           "confirm","operations","dividends"]
    eq(f["preaccepted"][0,[0,4]],[2,1])
    eq(f["locked_at_intent"][0,0],3.6)
    eq(f["free_at_intent"][0,0],2.4)
    mid_cash,locked,stock,seen = p.views["middle"]
    eq(mid_cash[0,2],6)
    eq(locked[0,2],3.6)
    eq(np.sinh(seen[0,0,:4])*[6,6,2,2],[3.6,2.4,2,1],rtol=1e-6)
    mc,ml,ms,seen_after = p.views["confirm"]
    eq([mc[0,2],ml[0,2],ms[0,2,0]],[4.,3.6,1])
    eq(np.sinh(seen_after[0,0,4])*2,1,rtol=1e-6)
    eq(f["delivered"][0,[0,4]],[4/3,2/3])
    eq(f["made_for_orders"][0,2]*1.8,1.8)
    eq(f["locked_at_intent"][0,0]-1.8,1.8)
    eq(f["cash_on_delivery"][0,[0,4]].sum(),4)
    eq(f["issued"][0,[0,4]].sum(),12)
    eq(f["preaccepted"][1,[0,4]],[1,1])
    eq(f["locked_at_intent"][1,0],1.8)
    eq(f["delivered"][1,8],0)
    eq(f["delivered"][1,[0,4]],[.5,.5])
    eq(f["locked_at_intent"][2],0)
    eq(f["delivered"][2,8],1)
    eq(f["extra_produced"][2,2],1)
    eq(m.stock[2,2,1],1)
    eq(f["delivered"][3,[0,8]],[1,1])
    eq(f["cash_on_delivery"][3,[0,8]],0)
    eq(f["issued"][3,[0,8]],[8,2])
    eq(f["free_at_purchase"][4,0],0,atol=1e-12)
    eq(m.ledger[4,8].sum(),5.6)
    eq(f["delivered"][4,8],0)
    eq(f["delivered"][5,[8,10]],[1,1])
    eq(f["made_for_orders"][5,6],1)
    eq(f["delivered"][6,[0,8]],[2,0])
    eq(f["made_for_orders"][6,2],0)
    eq(f["delivered"][7,[0,4]],0)
    eq(f["delivered"][8,0],1/8)
    eq(f["made_for_orders"][8,2],1/8)
    eq(f["accepted"],f["delivered"],atol=1e-10)
    assert (f["delivered"][:,:8] <= f["preaccepted"]+1e-10).all()
    eq(m.locked,0)
    parts = f["delivered"][:,:8].reshape(n,2,4)
    raw = f["delivered"][:,8:].reshape(n,4,2)
    eq(m.stock[:,6:,0],start_stock[:,6:,0]+f["produced"][:,6:]-raw.sum(1),atol=1e-10)
    eq(m.stock[:,2:6,0],start_stock[:,2:6,0]+raw.sum(2)-f["produced"][:,2:6],atol=1e-10)
    eq(m.stock[:,2:6,1],start_stock[:,2:6,1]+f["produced"][:,2:6]-parts.sum(1),atol=1e-10)
    receipts = parts.reshape(n,2,2,2).sum(3)
    eq(m.stock[:,:2],start_stock[:,:2]+receipts-f["produced"][:,:2,None],atol=1e-10)
    retired = np.zeros_like(start_ledger)
    retired[4,8] = 2.4
    eq(m.ledger.sum(2),start_ledger-retired+f["issued"],atol=1e-10)
    for cash,lock,_,_ in p.views.values():
        assert (cash-lock >= -1e-8).all()
    return dict(example=dict(opening_cash=6,preaccepted=[2,1],locked=3.6,free_for_materials=2.4,
                             raw_received=1,finished_delivered=2,processing_expense=1.8,released=1.8),
                other_cases=["proportional cash cap","zero intent and voluntary stock","full trade credit",
                             "voluntary early repayment uses free cash","two customers share source capacity",
                             "old stock without raw supply","edge refusal","core payment budget"],
                max_fixture_ledger_error=f["accounting_error"])


def audit():
    archive = json.loads((opening_finance.TRIAL/"finished.json").read_text())
    assert sha(START)==archive["weights"]["0"] and opening_finance.sources()==archive["sources"]
    checked = market_cases()
    cfg = config()
    cfg["training"].update(parallel_markets=4,rollout_periods=4)
    trainer = SpotTrainer(cfg,45)
    old = torch.load(START,map_location="cpu",weights_only=True)
    torch.testing.assert_close(trainer.actor.first.weight[:,:-len(EXTRA_FIELDS)],old["actor"]["first.weight"],rtol=0,atol=0)
    assert not trainer.actor.first.weight[:,-len(EXTRA_FIELDS):].count_nonzero()
    for name,value in trainer.critic.state_dict().items():
        torch.testing.assert_close(value,old["critic"][name],rtol=0,atol=0)
    trainer.env.age[:] = 126
    first = trainer.update()
    snapshot = copy.deepcopy(trainer.checkpoint())
    following = trainer.update()
    restored = SpotTrainer(cfg,45)
    restored.restore(snapshot)
    assert restored.update()==following
    for name,value in trainer.actor.state_dict().items():
        torch.testing.assert_close(value,restored.actor.state_dict()[name],rtol=0,atol=0)
    return dict(**checked,original_seed45_initial_weights_verified=True,ppo_smoke=first,resume_exact=True)


if __name__=="__main__":
    print(json.dumps(audit(),ensure_ascii=False,indent=2))
