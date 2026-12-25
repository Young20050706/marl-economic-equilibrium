"""Matched public-information PPO with a Bernoulli decision for each company's own exit."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from features import STAGES, N_CONT, N_CAT
from market import ROLES
from policies import Actors, Critic, RoleLinear, NeuralPolicy
from train import sha
from training import grouped_lp, set_seed
from firm_exit.economy import IndividualMarket

ROOT = Path(__file__).resolve().parents[1]
CLONE = ROOT / "results/middle_cost_1p8/seed_45/cloned.pt"
ALL_STAGES = (*STAGES, "exit")
EXTRA = 20


class ExitActors(Actors):
    def __init__(self, cfg, exit_prior):
        p = cfg["training"]
        super().__init__(290 + 72 + EXTRA, p["hidden"], len(cfg["market"]["trade_terms"]), p)
        self.exit_head = RoleLinear(p["hidden"], 1, 1.)
        with torch.no_grad():
            self.exit_head.weight.zero_()
            self.exit_head.bias.fill_(math.log(exit_prior / (1-exit_prior)))

    def action(self, stage, obs, active, saved=None):
        if stage != "exit":
            return super().action(stage, obs, active, saved)
        roles = slice(1, 5)
        x = torch.tanh(self.first(obs, roles))
        x = torch.tanh(self.second(x, roles))
        logits = self.exit_head(x, roles).squeeze(-1)
        valid = active[:, :, 0]
        chosen = torch.rand_like(logits) < logits.sigmoid() if saved is None else saved[:, :, 0] > .5
        chosen = chosen & valid
        logp = F.logsigmoid(torch.where(chosen, logits, -logits)) * valid
        action = obs.new_zeros((*obs.shape[:2], N_CONT+N_CAT))
        action[:, :, 0] = chosen
        return action, logp


def config(arm, seed):
    cfg = json.loads((ROOT/"config_middle_cost_1p8.json").read_text(encoding="utf8"))
    p = cfg["training"]
    for key in ("target_minutes", "pilot_updates", "checkpoint_minutes", "finalize_time", "hard_stop"):
        p.pop(key, None)
    p.update(seed=seed, device="cpu")
    cfg["experiment"] = dict(arm=arm, collection_window=128, exit_prior=.10, public_statements=True,
                             no_reentry=True, exit_condition="cash plus due receivables below bank and trade due")
    return cfg


def models(cfg):
    return (ExitActors(cfg,cfg["experiment"]["exit_prior"]),
            Critic(239+68+EXTRA,cfg["training"]["hidden"]))


def initialize(cfg):
    reference = ROOT/"results/operating_cashflow_1p8/seed_45/launch.json"
    if sha(CLONE) != json.loads(reference.read_text(encoding="utf8"))["clone_sha256"]:
        raise ValueError("The common behavior-cloning checkpoint changed")
    clone = torch.load(CLONE, map_location="cpu", weights_only=True)
    actors,critic = models(cfg)
    with torch.no_grad():
        for model,state,first in ((actors,clone["actors"],"first.weight"),
                                  (critic,clone["initial_critic"],"net.0.weight")):
            target = model.state_dict()
            for name,src in state.items():
                if name == first:
                    target[name].zero_()
                    target[name][:,:src.shape[1]].copy_(src)
                else:
                    target[name].copy_(src)
    return actors,critic


def role_logp(stage_logp):
    logp = grouped_lp(stage_logp)
    return logp + F.pad(stage_logp["exit"].T, (1,0))


def advantages_for_rollout(reward, value, next_value, resolved, boundary, discount, trace):
    advantage = torch.zeros_like(value)
    tail = torch.zeros_like(value[0])
    for t in reversed(range(len(reward))):
        continuation = discount * (~resolved[t]).float()
        delta = reward[t] + continuation * next_value[t] - value[t]
        tail = delta + continuation*trace*(~boundary[t,:,None])*tail
        advantage[t] = tail
    return advantage


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        p = cfg["training"]
        seed = p["seed"]
        set_seed(seed,1)
        self.actors,self.critic = initialize(cfg)
        self.actor_opt = torch.optim.Adam(self.actors.parameters(), lr=p["actor_lr"], eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=p["critic_lr"], eps=1e-5)
        self.env = IndividualMarket(cfg["market"],p["parallel_markets"],cfg["experiment"]["arm"])
        self.prices = np.random.default_rng(np.random.SeedSequence([seed,1729]))
        self.updates = 0

    def update(self):
        p = self.cfg["training"]
        horizon = p["rollout_periods"]
        env = self.env
        tape = {k:[] for k in ALL_STAGES}
        policy = NeuralPolicy(self.actors,"cpu",tape)
        states, rewards, resolved, boundaries, truncations = [], [], [], [], []
        totals = np.zeros(6)
        max_error = 0.
        for t in range(horizon):
            states.append(env.state())
            price = self.prices.normal(env.cfg["price_mean"],env.cfg["price_variance"]**.5,env.n)
            reward,terminal,f = env.step(policy,price)
            rewards.append(reward)
            resolved.append(terminal)
            truncated = (env.age >= self.cfg["experiment"]["collection_window"]) & ~terminal[:,0]
            reset = truncated | terminal[:,0]
            boundaries.append(reset)
            if truncated.any():
                truncations.append((t,truncated,env.state()[truncated]))
            if reset.any():
                env.reset(reset)
            totals += [f["output"].sum(),f["draw"].sum(),f["eligible"].sum(),f["voluntary"].sum(),
                       f["forced"].sum(),f["dividends"].sum()]
            max_error = max(max_error,f["accounting_error"])

        states = torch.from_numpy(np.asarray(states))
        scaled_reward = torch.tensor(np.asarray(rewards)/p["reward_scales"],dtype=torch.float32)
        batch = horizon*env.n
        with torch.no_grad():
            value = self.critic(states)
            next_value = torch.cat((value[1:],self.critic(torch.from_numpy(env.state()))[None]),dim=0)
            for t,rows,post_state in truncations:
                next_value[t,rows] = self.critic(torch.from_numpy(post_state))
            adv = advantages_for_rollout(scaled_reward,value,next_value,torch.from_numpy(np.asarray(resolved)),
                                         torch.from_numpy(np.asarray(boundaries)),p["discount"],p["gae_lambda"])
            target = (adv+value).reshape(batch,5)
        data = {s:tuple(torch.cat(xs,dim=1) for xs in zip(*tape[s])) for s in ALL_STAGES}
        valid = {s:item[1].any(-1) for s,item in data.items()}
        acted = role_logp({s:x.float() for s,x in valid.items()}) > 0
        adv = adv.reshape(batch,5)
        weight = acted.float()
        count = weight.sum(0).clamp_min(1)
        center = (adv*weight).sum(0)/count
        sigma = (((adv-center).square()*weight).sum(0)/count).sqrt()
        adv = (adv-center)/(sigma+1e-6)
        old_log = role_logp({s:item[3] for s,item in data.items()})
        states = states.reshape(batch,-1)
        for _ in range(p["epochs"]):
            for idx in torch.randperm(batch).split(batch//p["minibatches"]):
                new_log = {}
                for s,(obs,mask,action,_) in data.items():
                    _,new_log[s] = self.actors.action(s,obs[:,idx],mask[:,idx],saved=action[:,idx])
                ratio = (role_logp(new_log)-old_log[idx]).clamp(-15,15).exp()
                clipped = ratio.clamp(1-p["clip_ratio"],1+p["clip_ratio"])
                gain = torch.minimum(ratio*adv[idx],clipped*adv[idx])*weight[idx]
                actor_loss = -(gain.sum(0)/weight[idx].sum(0).clamp_min(1)).mean()
                critic_loss = F.smooth_l1_loss(self.critic(states[idx]),target[idx])
                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                (actor_loss+critic_loss).backward()
                for model in (self.actors,self.critic):
                    nn.utils.clip_grad_norm_(model.parameters(),p["grad_norm"],error_if_nonfinite=True)
                self.actor_opt.step()
                self.critic_opt.step()
        self.updates += 1
        return dict(update=self.updates, output=float(totals[0]/batch), loans=float(totals[1]/batch),
                    eligible=int(totals[2]), voluntary=int(totals[3]), forced=int(totals[4]),
                    dividends=float(totals[5]/batch), accounting_error=max_error)

    def weights(self):
        return dict(config=self.cfg,update=self.updates,actors=self.actors.state_dict(),
                    critic=self.critic.state_dict(),clone_sha256=sha(CLONE))

    def snapshot(self):
        fields = ("cash","stock","fixed","ledger","principal","old_rate","history","credit_history",
                  "prices","history_valid","opening_statement","report_valid","trading","resolved",
                  "estate_principal","estate_interest","estate_trade","age")
        return dict(**self.weights(),actor_opt=self.actor_opt.state_dict(),critic_opt=self.critic_opt.state_dict(),
                    env={k:getattr(self.env,k) for k in fields},rng=self.prices.bit_generator.state,
                    torch_rng=torch.get_rng_state())

    def restore(self, saved):
        if saved["config"] != self.cfg or saved["clone_sha256"] != sha(CLONE):
            raise ValueError("Cannot resume with different starting weights or economic rules")
        self.actors.load_state_dict(saved["actors"])
        self.critic.load_state_dict(saved["critic"])
        self.actor_opt.load_state_dict(saved["actor_opt"])
        self.critic_opt.load_state_dict(saved["critic_opt"])
        for k,v in saved["env"].items():
            getattr(self.env,k)[:] = v
        self.env.encode_statement()
        self.prices.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["torch_rng"])
        self.updates = saved["update"]
