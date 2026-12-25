"""Independent continuous actors, a centralized five-output critic and a public rule baseline."""
import math

import numpy as np
import torch
from torch import nn

from features import N_CONT, N_CAT, STAGES, positive_columns
from market import Q, PRICE, UPFRONT, EPS


class Rule:
    def __init__(self, allow_credit=True):
        self.allow_credit = allow_credit

    def core_goal(self, m):
        available = m.cash[:, 0] + m.line[:, 0]
        pre = np.asarray(m.cfg["rule_prices"][:2]) * m.cfg["rule_down_payment"]
        s = m.stock[:, :2]
        cc = m.cost[0]
        return np.minimum.reduce([np.full(m.n, min(m.cfg["rule_target"], m.cfg["assembly_capacity"])),
                                  available / cc, ((available[:, None]+pre*s)/(cc+pre)).min(axis=1),
                                  (available+(pre*s).sum(axis=1))/(cc+pre.sum())])

    def act(self, stage, m, ids, obs, active):
        a = np.zeros((len(ids), m.n, N_CONT))
        term_index = int(np.flatnonzero(m.terms == m.cfg["rule_term"])[0])
        terms = np.full((len(ids), m.n, N_CAT), term_index, dtype=int)
        prices = np.asarray(m.cfg["rule_prices"]) / m.price_caps
        if stage == "bank":
            a[0, :, :4] = m.cfg["rule_rate"] / m.cfg["max_contract_rate"]
            if self.allow_credit:
                a[0, :, 4:8] = [1.0, .45, .45, .60]
        elif stage == "core":
            goal = self.core_goal(m)
            for e in range(2):
                a[0, :, 5*e] = np.maximum(0, goal - m.stock[:, e])
                a[0, :, 5*e+1] = prices[e]
                a[0, :, 5*e+2] = m.cfg["rule_down_payment"]
        elif stage == "middle":
            for j in range(2):
                a[j, :, 0:2] = 1
                make = np.maximum(0, m.offers[:, j, Q] - m.stock[:, 4+j])
                a[j, :, 2] = np.maximum(0, make - m.stock[:, 2+j])
                a[j, :, 3] = prices[j+2]
                a[j, :, 4] = m.cfg["rule_down_payment"]
        elif stage == "source":
            a[0, :, :4] = 1
        elif stage == "operations":
            goal = self.core_goal(m)
            agreements = m.offers[:, :, Q] * m.accept
            pre = m.offers[:, :, PRICE] * m.offers[:, :, UPFRONT]
            physical = np.empty((m.n, 4))
            physical[:, 0] = goal
            physical[:, 1:3] = np.maximum(0, agreements[:, :2] - m.stock[:, 4:6])
            physical[:, 3] = np.maximum(0, agreements[:, 2:].sum(axis=1) - m.stock[:, 6])
            need = physical * m.cost
            need[:, 0] += (agreements[:, :2]*pre[:, :2]).sum(axis=1)
            need[:, 1:3] += agreements[:, 2:]*pre[:, 2:]
            a[:, :, 0] = np.clip((need-m.cash)/np.maximum(m.line, EPS),0,1).T
            a[:, :, 1] = physical.T
            a[0, :, 1] /= m.cfg["assembly_capacity"]
            a[-1, :, 1] /= 2
        elif stage == "dividends":
            a[:, :, 0] = m.cfg["rule_payout"]
        return a, terms


class RoleLinear(nn.Module):
    """A different dense layer per player, computed in one batched matrix product."""
    def __init__(self, din, dout, gain):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(5, din, dout))
        self.bias = nn.Parameter(torch.zeros(5, 1, dout))
        for w in self.weight:
            nn.init.orthogonal_(w, gain)

    def forward(self, x, roles):
        return torch.bmm(x, self.weight[roles]) + self.bias[roles]


class Actors(nn.Module):
    def __init__(self, dim, hidden, n_terms, cfg):
        super().__init__()
        self.n_terms = n_terms
        self.first = RoleLinear(dim, hidden, math.sqrt(2))
        self.second = RoleLinear(hidden, hidden, math.sqrt(2))
        self.out = RoleLinear(hidden, N_CONT + N_CAT*n_terms, .015)
        bias = torch.zeros(len(STAGES), 5, 1, N_CONT)
        bias[0, 0, 0, :8] = torch.tensor([.375]*4+[.65]*4)
        bias[1, 1, 0] = torch.tensor([1., .5, .5, .20, .25]*2)
        bias[2, 2:4, 0, :7] = torch.tensor([.86,.75,1.,.5,.5,.20,.25])
        bias[3, 4, 0, :4] = torch.tensor([.86,.75,.86,.75])
        bias[4, 1:, 0, :2] = torch.tensor([[.34,.52],[.18,1.],[.18,1.],[.2,1.]])
        bias[5, 1:, 0, 0] = .60
        self.mean_base = nn.Parameter(bias)
        self.log_std = nn.Parameter(torch.full_like(bias, math.log(cfg["continuous_std"])))
        self.register_buffer("term_prior", torch.as_tensor(cfg["initial_term_logits"], dtype=torch.float32))
        if self.term_prior.numel() != n_terms:
            raise ValueError("One initial logit per invoice maturity is required")
        for stage, ids in STAGES.items():
            positive = torch.zeros(len(ids), 1, N_CONT, dtype=torch.bool)
            for j, cols in enumerate(positive_columns(stage)):
                for col in cols:
                    positive[j, 0, col] = True
            self.register_buffer("positive_"+stage, positive)

    def distributions(self, stage, obs):
        ids = STAGES[stage]
        role = slice(ids[0], ids[-1]+1)
        s = list(STAGES).index(stage)
        x = torch.tanh(self.first(obs, role))
        x = torch.tanh(self.second(x, role))
        prediction = self.out(x, role)
        mean = prediction[:, :, :N_CONT] + self.mean_base[s, role]
        std = self.log_std[s, role].clamp(-2.8, -.15).exp()
        logits = prediction[:, :, N_CONT:].reshape(len(ids), obs.shape[1], N_CAT, self.n_terms) + self.term_prior
        return mean, std, logits

    def action(self, stage, obs, active, saved=None):
        mean, std, logits = self.distributions(stage, obs)
        positive = getattr(self, "positive_"+stage)
        has_terms = stage in ("core", "middle")
        if saved is None:
            raw = mean + std * torch.randn_like(mean)
            continuous = torch.where(positive, raw.clamp_min(0), raw.clamp(0,1))
            continuous = continuous * active[:, :, :N_CONT]
            if has_terms:
                noise = torch.rand_like(logits).clamp_(1e-7, 1-1e-7)
                terms = (logits - torch.log(-torch.log(noise))).argmax(dim=-1)
            else:
                terms = torch.zeros((*obs.shape[:2], N_CAT), device=obs.device, dtype=torch.long)
        else:
            continuous = saved[:, :, :N_CONT]
            terms = saved[:, :, N_CONT:].long()

        effective = active.clone()
        if stage in ("core", "middle"):
            for j, start in enumerate((0,5) if stage == "core" else (2,)):
                offered = continuous[:, :, start] > 0
                effective[:, :, start+1] &= offered
                effective[:, :, start+2] &= offered
                effective[:, :, start+4] &= continuous[:, :, start+3] > 0
                effective[:, :, N_CONT+j] &= offered & (continuous[:, :, start+2] < 1)
        z = (continuous - mean) / std
        log_density = -.5*z.square() - std.log() - .5*math.log(2*math.pi)
        # A censored normal has endpoint masses. A truncated-normal density at zero
        # would give the wrong likelihood for an actual refusal or a zero draw.
        lp = torch.where(continuous <= 0, torch.special.log_ndtr(-mean/std), log_density)
        lp = torch.where((continuous >= 1) & ~positive, torch.special.log_ndtr((mean-1)/std), lp)
        logp = (lp * effective[:, :, :N_CONT]).sum(dim=-1)
        if has_terms:
            chosen = torch.log_softmax(logits, dim=-1).gather(-1, terms.unsqueeze(-1)).squeeze(-1)
            logp = logp + (chosen * effective[:, :, N_CONT:]).sum(dim=-1)
        continuous = torch.where(effective[:, :, :N_CONT], continuous, 0.)
        terms = torch.where(effective[:, :, N_CONT:], terms, 0)
        action = torch.cat([continuous, terms.to(continuous.dtype)], dim=-1)
        return action, logp


class Critic(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,5))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
                nn.init.zeros_(layer.bias)

    def forward(self, state):
        return self.net(state)


class NeuralPolicy:
    def __init__(self, actors, device, tape=None):
        self.actors = actors
        self.device = device
        self.tape = tape

    @torch.no_grad()
    def act(self, stage, market, ids, obs, active):
        inputs = torch.as_tensor(obs, device=self.device)
        mask = torch.as_tensor(active, device=self.device)
        action, lp = self.actors.action(stage, inputs, mask)
        if self.tape is not None:
            self.tape[stage].append((inputs, mask, action, lp))
        a = action.cpu().numpy()
        return a[:, :, :N_CONT].astype(np.float64), a[:, :, N_CONT:].astype(int)
