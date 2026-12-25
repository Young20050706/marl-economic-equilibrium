"""Stage-local information and valid actions, constructed from active bilateral edges."""
import numpy as np
from market import EARLY, EPS, Q
from market_factorial.model import BOOK_SCALE, HIST_SCALE, OFFER_SCALE


def public(m):
    book = np.concatenate((m.book()/BOOK_SCALE, m.trading[:,:,None], m.resolved[:,:,None],
                           m.estate_p[:,:,None]/4, m.estate_i[:,:,None]/4), axis=2)
    return np.concatenate((book.reshape(m.n,-1), m.estate_trade/8,
                           (m.age[:,None] > np.arange(4))), axis=1)


def state(m):
    return np.arcsinh(np.concatenate((public(m),m.stock.reshape(m.n,-1)/2,m.ledger.reshape(m.n,-1)/8,
        (m.history/HIST_SCALE).reshape(m.n,-1),(m.credit_history/[4,4,4]).reshape(m.n,-1),
        m.prices/m.cfg["price_mean"],m.old_rate/.08),axis=1)).astype(np.float32)


class Observation:
    def __init__(self, market, policy):
        self.m, self.policy = market, policy
        self.base = None
        if getattr(policy, "needs_obs", False):
            self.prepare()

    def prepare(self):
        m, layout = self.m, self.m.layout
        common = public(m)
        self.own_offset = common.shape[1]
        book = m.book()/BOOK_SCALE
        own = np.concatenate((book,m.stock/2,(m.credit_history/[4,4,4]).transpose(0,2,1,3)
                              .reshape(m.n,layout.firms,-1),np.zeros((m.n,layout.firms,4))),axis=2)
        own[:,layout.core,-4:] = m.prices[:,None,:]/m.cfg["price_mean"]
        own = np.concatenate((np.zeros_like(own[:,:1]),own),axis=1)
        hist = (m.history/HIST_SCALE).transpose(0,2,1,3)[:,layout.local].reshape(m.n,layout.roles,-1)
        hist[:,0] = 0
        credit = (m.credit_history/[4,4,4]).reshape(m.n,-1)
        hist[:,0,:credit.shape[1]] = credit
        debts = (m.ledger[:,layout.local]/8).reshape(m.n,layout.roles,-1)
        debts[:,0] = 0
        self.debt_width = debts.shape[2]
        features = np.concatenate((np.broadcast_to(common[:,None],(m.n,layout.roles,common.shape[1])),
                                   own,hist,debts),axis=2)
        self.base = np.arcsinh(features).astype(np.float32).transpose(1,0,2)

    def refresh_private(self, m):
        if self.base is None:
            return
        offset = self.own_offset
        width = len(BOOK_SCALE)
        own = self.base[1:]
        own[:,:,offset:offset+width] = np.arcsinh((m.book()/BOOK_SCALE).transpose(1,0,2))
        own[:,:,offset+width:offset+width+2] = np.arcsinh(m.stock.transpose(1,0,2)/2)
        debts = m.ledger[:,m.layout.local[1:]].transpose(1,0,2,3)
        own[:,:,-self.debt_width:] = np.arcsinh(debts.reshape(m.layout.firms,m.n,-1)/8)

    def valid(self, stage, eligible):
        m, layout = self.m, self.m.layout
        k, width, ids = m.k, layout.width[stage], layout.stage[stage]
        mask = np.zeros((len(ids),m.n,width+layout.categories.get(stage,0)),bool)
        if stage == "bank":
            valid = (m.borrowing_base()>EPS)&((m.principal+m.estate_p).sum(1)<m.cap-EPS)[:,None]
            mask[0,:,:layout.firms] = mask[0,:,layout.firms:] = valid
        elif stage == "exit":
            mask[:,:,0] = eligible.T
        elif stage == "finance":
            mask[:,:,0] = (m.line.T>EPS)&m.trading.T
        elif stage == "assembly":
            mask[:,:,0] = m.trading[:,layout.core].T
        elif stage == "operations":
            mask[k:,:,1] = m.trading[:,k:].T
        elif stage == "dividends":
            mask[:,:,0] = (m.divcap.T>EPS)&m.trading.T
        else:
            live = m.trading[:,layout.buy]&m.trading[:,layout.sell]
            pending = m.ledger.sum(2)>EPS
            local = layout.local[np.array(ids)]
            if stage in ("core","middle"):
                start = 0 if stage=="core" else 2*k
                edges = local if stage=="core" else local[:,k:]
                edge_live = live[:,edges].transpose(1,0,2)
                block = mask[:,:,start:width].reshape(len(ids),m.n,edges.shape[1],5)
                block[:,:,:,:3] = edge_live[:,:,:,None]
                block[:,:,:,3:] = (edge_live & pending[:,edges].transpose(1,0,2))[:,:,:,None]
                mask[:,:,width:] = edge_live
            elif stage == "confirm":
                edges = local[:,:k]
                middle = layout.middle
                available = m.stock[:,middle,1]+np.minimum(m.stock[:,middle,0],m.locked[:,middle]/m.cost[middle])
                mask[:] = (live[:,edges].transpose(1,0,2)&(m.intent.transpose(2,0,1)>EPS)
                           &(available.T[:,:,None]>EPS))
            else:
                edges = local[:,:k] if stage=="intent" else local
                mask[:,:,::2] = (live[:,edges] & (m.offers[:,edges,Q]>EPS)).transpose(1,0,2)
                mask[:,:,1::2] = (live[:,edges] & pending[:,edges] & (m.offers[:,edges,EARLY]>EPS)).transpose(1,0,2)
        return mask

    def choose(self, stage, eligible=None):
        m, layout = self.m, self.m.layout
        ids = layout.stage[stage]
        mask = self.valid(stage, eligible)
        obs = None
        if self.base is not None:
            if stage == "dividends":
                self.prepare()
            firms = np.maximum(0,np.array(ids)-1)
            edges = layout.local[list(ids)]
            packed = np.concatenate((m.offers/OFFER_SCALE,m.accept[:,:,None],m.early_accept[:,:,None]),axis=2)
            local = packed[:,edges].reshape(m.n,len(ids),-1)
            own = np.stack((m.line[:,firms]/8,m.rate[:,firms]/.08,m.divcap[:,firms]/6),axis=2)
            extras = np.zeros((m.n,len(ids),3+2*m.k))
            extras[:,:,0] = m.locked[:,firms]/6
            extras[:,:,1] = (m.cash[:,firms]-m.locked[:,firms])/6
            extras[:,:,-1] = m.made_orders[:,firms]/2
            middle = (firms>=m.k)&(firms<3*m.k)
            if middle.any():
                j = firms[middle]-m.k
                extras[:,middle,2:2+m.k] = m.intent[:,:,j].transpose(0,2,1)/2
                extras[:,middle,2+m.k:-1] = m.received_raw[:,j,:]/2
            if stage=="bank":
                local.fill(0)
                own.fill(0)
                extras.fill(0)
            known = m.current_price[:,None,None]/m.cfg["price_mean"]*((np.array(ids)>=1)&(np.array(ids)<=m.k))[None,:,None]
            flags = np.broadcast_to(m.trading[:,None,:],(m.n,len(ids),layout.firms))
            dynamic = np.concatenate((local,own,flags,known,extras),axis=2)
            obs = np.concatenate((self.base[ids[0]:ids[-1]+1],
                                  np.arcsinh(dynamic).astype(np.float32).transpose(1,0,2)),axis=2)
            # The last observed bilateral price anchors a learnable quote adjustment.
            anchor = np.zeros((len(ids),m.n,2*m.k),dtype=np.float32)
            if stage in ("core","middle"):
                outgoing = edges if stage=="core" else edges[:,m.k:]
                last = m.history[:,0,outgoing,1]
                traded = m.history[:,0,outgoing,0]>EPS
                ref = np.where(traded,last,m.price_caps[outgoing][None,:,:]*.5)
                anchor[:,:,:outgoing.shape[1]] = (ref/m.price_caps[outgoing][None,:,:]).transpose(1,0,2)
            obs = np.concatenate((obs,anchor),axis=2)
        actions, terms = self.policy.act(stage,m,ids,obs,mask)
        w = layout.width[stage]
        return np.where(mask[:,:,:w],actions,0.), np.where(mask[:,:,w:],terms,0)
