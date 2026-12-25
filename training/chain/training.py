"""One on-policy rollout and PPO update, shared by the timing probe and the real run."""
import random
from collections import deque

import numpy as np
import torch

from features import STAGES, central, decision
from market import Market
from policies import Actors, Critic, NeuralPolicy


def set_seed(seed, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build(cfg, device):
    model_market = Market(cfg["market"], 1)
    obs_dim = decision(model_market, "bank")[1].shape[-1]
    central_dim = central(model_market).shape[-1]
    args = cfg["training"]
    actors = Actors(obs_dim, args["hidden"], len(model_market.terms), args).to(device)
    critic = Critic(central_dim, args["hidden"]).to(device)
    return actors, critic


def grouped_lp(logps):
    return torch.stack([sum(logps[k][STAGES[k].index(i)] for k in STAGES if i in STAGES[k])
                       for i in range(5)], dim=1)


class Learner:
    def __init__(self, cfg, device, seed):
        self.cfg = cfg
        self.p = cfg["training"]
        self.device = torch.device(device)
        self.actors, self.critic = build(cfg, self.device)
        self.actor_opt = torch.optim.Adam(self.actors.parameters(), lr=self.p["actor_lr"], eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.p["critic_lr"], eps=1e-5)
        self.env = Market(cfg["market"], self.p["parallel_markets"])
        self.price_rng = np.random.default_rng(np.random.SeedSequence([seed, 1729]))
        self.update_count = 0
        self.periods = 0
        self.rollout_summaries = deque(maxlen=10)

    def update(self, guard=lambda: None):
        cfg = self.p
        env = self.env
        horizon = cfg["rollout_periods"]
        tape = {k: [] for k in STAGES}
        policy = NeuralPolicy(self.actors, self.device, tape)
        states, rewards, ends = [], [], []
        output = loans = profit = residual = 0.
        for _ in range(horizon):
            guard()
            states.append(central(env))
            p = self.price_rng.normal(env.cfg["price_mean"], env.cfg["price_variance"]**.5, env.n)
            r, done, m = env.step(policy,p)
            rewards.append(r)
            ends.append(done)
            output += m["output"].sum()
            loans += m["draw"].sum()
            profit += m["bank_profit"].sum()
            residual = max(residual,float(m["accounting_error"].max()))
        if residual > 1e-6:
            raise ArithmeticError(f"cash residual {residual}")
        states = torch.as_tensor(np.asarray(states),device=self.device)
        reward = torch.as_tensor(np.asarray(rewards) / cfg["reward_scales"], device=self.device, dtype=torch.float32)
        terminal = torch.as_tensor(np.asarray(ends),device=self.device)
        batch = horizon * env.n
        if batch % cfg["minibatches"]:
            raise ValueError("rollout size must be divisible by minibatches")
        with torch.no_grad():
            values = self.critic(states)
            next_value = self.critic(torch.as_tensor(central(env),device=self.device))
            tail = torch.zeros_like(next_value)
            advantages = torch.empty_like(values)
            for t in reversed(range(horizon)):
                discount = cfg["discount"] * (~terminal[t]).float()[:,None]
                delta = reward[t] + discount*next_value - values[t]
                tail = delta + discount*cfg["gae_lambda"]*tail
                advantages[t] = tail
                next_value = values[t]
            targets = (advantages+values).reshape(batch,5)
            advantages = advantages.reshape(batch,5)
            advantages = (advantages-advantages.mean(0))/(advantages.std(0,unbiased=False)+1e-6)
        states = states.reshape(batch,-1)
        data = {k: tuple(torch.cat(fields,dim=1) for fields in zip(*tape[k])) for k in STAGES}
        old_log = grouped_lp({k: data[k][3] for k in STAGES})
        statistics = []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(batch,device=self.device)
            for idx in perm.split(batch//cfg["minibatches"]):
                guard()
                logps = {}
                for k in STAGES:
                    obs, active, action, _ = data[k]
                    _, logps[k] = self.actors.action(k,obs[:,idx],active[:,idx],saved=action[:,idx])
                delta_lp = grouped_lp(logps) - old_log[idx]
                ratio = delta_lp.clamp(-15,15).exp()
                adv = advantages[idx]
                clipped = ratio.clamp(1-cfg["clip_ratio"],1+cfg["clip_ratio"])
                actor_loss = -torch.minimum(ratio*adv, clipped*adv).mean()
                estimated = self.critic(states[idx])
                value_loss = torch.nn.functional.smooth_l1_loss(estimated,targets[idx])
                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                (actor_loss + value_loss).backward()
                ag = torch.nn.utils.clip_grad_norm_(self.actors.parameters(),cfg["grad_norm"])
                cg = torch.nn.utils.clip_grad_norm_(self.critic.parameters(),cfg["grad_norm"])
                self.actor_opt.step()
                self.critic_opt.step()
                with torch.no_grad():
                    statistics.append(torch.stack([actor_loss,value_loss,((ratio-1)-delta_lp).mean(),
                                                   (ratio!=clipped).float().mean(),ag,cg]))
        s = torch.stack(statistics).mean(0).detach().cpu().tolist()
        if not np.isfinite(s).all():
            raise ArithmeticError(f"non-finite PPO statistics {s}")
        self.periods += batch
        self.update_count += 1
        result = dict(update=self.update_count, periods=self.periods,
                      rollout_output=output/batch,rollout_draw=loans/batch,rollout_bank_profit=profit/batch,
                      rollout_defaults=int(np.sum(ends)),accounting_error=residual,
                      actor_loss=s[0],value_loss=s[1],approx_kl=s[2],clip_fraction=s[3],actor_grad=s[4],critic_grad=s[5])
        self.rollout_summaries.append(result)
        return result

    def resume_state(self):
        keys = ("cash","stock","ledger","principal","old_rate","history","credit_history","prices","history_valid")
        return dict(actor=self.actors.state_dict(),critic=self.critic.state_dict(),
                    actor_opt=self.actor_opt.state_dict(),critic_opt=self.critic_opt.state_dict(),
                    env={k:getattr(self.env,k) for k in keys},price_rng=self.price_rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type=="cuda" else None,
                    periods=self.periods,updates=self.update_count)

    def restore(self, state):
        self.actors.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        for k, value in state["env"].items():
            getattr(self.env,k)[:] = value
        self.price_rng.bit_generator.state = state["price_rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if self.device.type=="cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(),self.device)
        self.periods, self.update_count = state["periods"],state["updates"]
