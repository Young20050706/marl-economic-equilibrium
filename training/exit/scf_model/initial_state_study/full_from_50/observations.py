"""Same role-visible observations as features.py, with a single transform before applying visibility masks."""
from functools import lru_cache
import numpy as np
import features
from features import EDGE_VISIBLE as EV, FIRM_VISIBLE as FV, STOCK_VISIBLE, STAGES, OFFER_SCALE, central
from market import Q, EARLY, EPS, Market
ORIGINAL = features.decision


@lru_cache(None)
def static_mask(window, horizon):
    core = (np.arange(5) == 1)[:, None]
    return np.concatenate([FV.repeat(9, axis=1), STOCK_VISIBLE, EV.repeat(horizon, axis=1),
                           np.tile(EV.repeat(8, axis=1), (1, window)),
                           np.tile(FV.repeat(3, axis=1), (1, window)), core.repeat(window, axis=1),
                           np.ones((5, window))], axis=1).astype(np.float32)[:, None, :]


DYNAMIC_MASK = np.concatenate([FV, FV, EV.repeat(6, axis=1), EV, EV, FV,
                               (np.arange(5) == 1)[:, None]], axis=1).astype(np.float32)[:, None, :]
STAGE_NO = {k: i for i, k in enumerate(STAGES)}


def decision(m, stage):
    ids = STAGES[stage]
    role = slice(ids[0],ids[-1]+1)
    if stage in ("bank","dividends"):
        m.local_base = static_mask(m.window,m.horizon) * central(m)[None, :, :]
    core = m.local_base[role]
    dynamic = np.concatenate([m.line/8, m.rate/m.cfg["max_contract_rate"],
                              (m.offers/OFFER_SCALE).reshape(m.n,-1),
                              m.accept,m.accept_early,m.divcap/6,
                              (m.current_price/m.cfg["price_mean"])[:,None]],axis=1)
    dynamic = np.arcsinh(dynamic).astype(np.float32)
    k, j = core.shape[-1], dynamic.shape[-1]
    obs = np.empty((len(ids),m.n,k+j+len(STAGES)),dtype=np.float32)
    obs[:,:,:k] = core
    np.multiply(dynamic[None,:,:],DYNAMIC_MASK[role],out=obs[:,:,k:k+j])
    obs[:,:,k+j:] = 0
    obs[:,:,k+j+STAGE_NO[stage]] = 1
    a = np.zeros((len(ids),m.n,12),dtype=bool)
    if stage == "bank":
        valid = (m.borrowing_base()>EPS) & ((m.cfg["bank_principal_cap"]-m.principal.sum(axis=1))>EPS)[:,None]
        a[0,:,:4] = valid
        a[0,:,4:8] = valid
    elif stage in ("core","middle","source"):
        outstanding = m.ledger.sum(axis=2)>EPS
        for e in range(2):
            if stage == "core":
                a[0,:,5*e:5*e+3] = True
                a[0,:,5*e+3:5*e+5] = outstanding[:,e,None]
                a[0,:,10+e] = True
            elif stage == "middle":
                a[e,:,0] = m.offers[:,e,Q]>EPS
                a[e,:,1] = outstanding[:,e] & (m.offers[:,e,EARLY]>EPS)
                a[e,:,2:5] = True
                a[e,:,5:7] = outstanding[:,e+2,None]
                a[e,:,10] = True
            else:
                a[0,:,2*e] = m.offers[:,e+2,Q]>EPS
                a[0,:,2*e+1] = outstanding[:,e+2] & (m.offers[:,e+2,EARLY]>EPS)
    elif stage == "operations":
        a[:,:,0] = m.line.T>EPS
        a[:,:,1] = True
    else:
        a[:,:,0] = m.divcap.T>EPS
    return ids,obs,a


def verify_and_enable(cfg):
    rng=np.random.default_rng(291127)
    compar_count=0
    class Audit:
        def act(self,stage,m,ids,obs,mask):
            nonlocal compar_count
            check_ids,check_obs,check_mask=decision(m,stage)
            if ids!=check_ids or not np.array_equal(obs,check_obs) or not np.array_equal(mask,check_mask):
                raise AssertionError(f"Optimized observation differs at {stage}")
            compar_count+=len(ids)*m.n
            return rng.random((len(ids),m.n,10)),rng.integers(0,len(m.terms),(len(ids),m.n,2))
    features.decision=ORIGINAL
    market=Market(cfg,32)
    for _ in range(16):
        market.step(Audit(),rng.normal(24,1.2,market.n))
    features.decision=decision
    return compar_count
