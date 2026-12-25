"""Role-visible inputs, centralized start-of-period state and action masks."""
import numpy as np

from market import BUY, SELL, BUYERS, SELLERS, STOCK_OWNER, Q, EARLY, EPS

STAGES = {
    "bank": (0,), "core": (1,), "middle": (2, 3), "source": (4,),
    "operations": (1, 2, 3, 4), "dividends": (1, 2, 3, 4),
}
N_CONT, N_CAT = 10, 2
EDGE_VISIBLE = np.vstack([np.zeros(4, bool)] + [(BUY == i) | (SELL == i) for i in range(4)])
FIRM_VISIBLE = np.vstack([np.ones(4), np.eye(4)])
STOCK_VISIBLE = np.vstack([np.zeros(7), STOCK_OWNER.T])
HIST_SCALE = np.array([1, 8, 1, 3, 1, 1, 6, 6], dtype=float)
OFFER_SCALE = np.array([1, 8, 1, 3, 1, .1], dtype=float)


def flat(x):
    return x.reshape(x.shape[0], -1)


def balance_features(m):
    face = m.ledger.sum(axis=2)
    due = m.ledger[:, :, 0]
    return np.stack([m.cash / 12, m.inventory_values() / 8, (face @ SELLERS) / 12,
                     (face @ BUYERS) / 12, (due @ SELLERS) / 8, (due @ BUYERS) / 8,
                     m.principal / 4, m.old_rate / m.cfg["max_contract_rate"],
                     np.broadcast_to(m.fixed, m.cash.shape) / 12], axis=2)


def central(m):
    fields = [flat(balance_features(m)), m.stock / 2, flat(m.ledger / 8),
              flat(m.history / HIST_SCALE), flat(m.credit_history / np.array([4, 4, 4])),
              m.prices / m.cfg["price_mean"], m.history_valid]
    return np.arcsinh(np.concatenate(fields, axis=1)).astype(np.float32)


def static_local(m):
    books = balance_features(m)
    hist = m.history / HIST_SCALE
    credit = m.credit_history / np.array([4, 4, 4])
    observations = []
    for i in range(5):
        fv = FIRM_VISIBLE[i]
        ev = EDGE_VISIBLE[i]
        fields = [flat(books * fv[None, :, None]), (m.stock / 2) * STOCK_VISIBLE[i],
                  flat(m.ledger / 8 * ev[None, :, None]),
                  flat(hist * ev[None, None, :, None]),
                  flat(credit * fv[None, None, :, None]),
                  m.prices / m.cfg["price_mean"] * (i == 1), m.history_valid]
        observations.append(np.arcsinh(np.concatenate(fields, axis=1)).astype(np.float32))
    return np.stack(observations)


def decision(m, stage):
    ids = STAGES[stage]
    if stage in ("bank", "dividends"):
        m.local_base = static_local(m)
    ob, mask = [], []
    for i in ids:
        fv, ev = FIRM_VISIBLE[i], EDGE_VISIBLE[i]
        stage_tag = np.zeros((m.n, len(STAGES)), dtype=np.float32)
        stage_tag[:, list(STAGES).index(stage)] = 1
        dyn = [m.line / 8 * fv, m.rate / m.cfg["max_contract_rate"] * fv,
               flat(m.offers / OFFER_SCALE * ev[None, :, None]),
               m.accept * ev, m.accept_early * ev, m.divcap / 6 * fv,
               (m.current_price / m.cfg["price_mean"] * (i == 1))[:, None]]
        ob.append(np.concatenate([m.local_base[i], np.arcsinh(np.concatenate(dyn, axis=1)), stage_tag], axis=1))
        active = np.zeros((m.n, N_CONT + N_CAT), dtype=bool)
        outstanding = m.ledger.sum(axis=2) > EPS
        if stage == "bank":
            valid = (m.borrowing_base() > EPS) & ((m.cfg["bank_principal_cap"] - m.principal.sum(axis=1)) > EPS)[:, None]
            active[:, :4] = valid
            active[:, 4:8] = valid
        elif stage == "core":
            for e in range(2):
                active[:, e*5:e*5+3] = True
                active[:, e*5+3:e*5+5] = outstanding[:, e, None]
                active[:, N_CONT+e] = True
        elif stage == "middle":
            j = i-2
            active[:, 0] = m.offers[:, j, Q] > EPS
            active[:, 1] = outstanding[:, j] & (m.offers[:, j, EARLY] > EPS)
            active[:, 2:5] = True
            active[:, 5:7] = outstanding[:, j+2, None]
            active[:, N_CONT] = True
        elif stage == "source":
            for j in range(2):
                active[:, 2*j] = m.offers[:, j+2, Q] > EPS
                active[:, 2*j+1] = outstanding[:, j+2] & (m.offers[:, j+2, EARLY] > EPS)
        elif stage == "operations":
            active[:, 0] = m.line[:, i-1] > EPS
            active[:, 1] = True
        else:
            active[:, 0] = m.divcap[:, i-1] > EPS
        mask.append(active)
    return ids, np.stack(ob).astype(np.float32), np.stack(mask)


def positive_columns(stage):
    if stage == "core":
        return [(0, 5)]
    if stage == "middle":
        return [(2,), (2,)]
    if stage == "operations":
        return [(), (1,), (1,), (1,)]
    return [() for _ in STAGES[stage]]
