"""Train the protected-cash D45 once on CPU from the archived opening-finance step zero."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from market_factorial import learning, opening_finance, run
from market_factorial.model import STAGES, WIDTH
from market_factorial.spot_market import EXTRA_FIELDS, SpotMarket
from train import sha, write_json


START = opening_finance.TRIAL/"step_0000.pt"
SPECIAL = {"intent": ("middle", (0, 1, 2, 3)), "confirm": ("middle", (0, 2)),
           "assembly": ("operations", (1,))}
ROLES = dict(STAGES, finance=STAGES["operations"], intent=STAGES["middle"],
             confirm=STAGES["middle"], assembly=STAGES["core"])
WIDTHS = dict(WIDTH, finance=WIDTH["operations"], **{k: len(v[1]) for k,v in SPECIAL.items()})


def config(cell="D"):
    if cell != "D":
        raise ValueError("This experiment uses the archived dual-company equity market")
    cfg = opening_finance.config(cell)
    cfg["training"].update(seed=45, device="cpu")
    cfg["spot_delivery"] = dict(version=1,initial_checkpoint=sha(START),extra_private_fields=list(EXTRA_FIELDS),
        intent="per buyer, capped by finished goods plus fundable processing, then locked",
        fulfillment="same period; use finished inventory first",stock_target="total production target after filling orders")
    return cfg


def sources():
    return {**opening_finance.sources(), **{name:sha(Path(__file__).with_name(name+".py"))
            for name in ("spot_market","spot_train","spot_audit")}}


class SpotActor(learning.Actor):
    def add_split_heads(self):
        for stage, (base, columns) in SPECIAL.items():
            roles, width = len(ROLES[stage]), len(columns)
            src = self.head[base]
            self.head[stage] = learning.Linear(roles, src.weight.shape[1], width, .015)
            index = torch.tensor(columns)
            with torch.no_grad():
                self.head[stage].weight.copy_(src.weight[:roles].index_select(-1,index))
                self.head[stage].bias.copy_(src.bias[:roles].index_select(-1,index))
            self.location[stage] = nn.Parameter(self.location[base][:roles].detach().index_select(-1,index))
            self.std_log[stage] = nn.Parameter(self.std_log[base][:roles].detach().index_select(-1,index))
            positive = getattr(self,"positive_"+base)[:roles].index_select(-1,index)
            self.register_buffer("positive_"+stage,positive)

    def parameters_at(self, stage, obs):
        if stage not in SPECIAL:
            return super().parameters_at("operations" if stage == "finance" else stage, obs)
        ids = ROLES[stage]
        roles = slice(ids[0],ids[-1]+1)
        hidden = self.second(self.first(obs, roles).tanh(),roles).tanh()
        return self.head[stage](hidden)+self.location[stage], self.std_log[stage].clamp(-2.8,-.15).exp(), None

    def action(self, stage, obs, mask, saved=None):
        if stage not in SPECIAL:
            return super().action("operations" if stage == "finance" else stage,obs,mask,saved)
        loc,std,_ = self.parameters_at(stage,obs)
        positive = getattr(self,"positive_"+stage)
        if saved is None:
            raw = loc + std*torch.randn_like(loc)
            a = torch.where(positive,raw.clamp_min(0),raw.clamp(0,1))*mask
        else:
            a = saved
        z = (a-loc)/std
        lp = torch.where(a<=0, torch.special.log_ndtr(-loc/std), -.5*z.square()-std.log()-.5*math.log(2*math.pi))
        lp = torch.where((a>=1)&~positive,torch.special.log_ndtr((loc-1)/std),lp)
        return a,(lp*mask).sum(-1)


def initial_models(cfg):
    # Draw the original architecture first so splitting heads does not advance the sampling RNG.
    _,critic = learning.models(cfg)
    original = torch.load(START,map_location="cpu",weights_only=True)
    if original["update"] != 0 or original["seed"] != 45:
        raise ValueError("D45 initialization mismatch")
    weights = dict(original["actor"])
    old = weights["first.weight"]
    with torch.random.fork_rng(devices=[]):
        actor = SpotActor(old.shape[1]+len(EXTRA_FIELDS))
        expanded = torch.zeros_like(actor.first.weight)
        expanded[:, :old.shape[1]] = old
        weights["first.weight"] = expanded
        actor.load_state_dict(weights)
        actor.add_split_heads()
    critic.load_state_dict(original["critic"])
    return actor,critic


class SpotTrainer(learning.Trainer):
    def __init__(self,cfg,seed,device="cpu"):
        if device != "cpu" or cfg.get("spot_delivery",{}).get("version") != 1:
            raise ValueError("Expected the CPU spot-delivery experiment")
        self.cfg,self.seed,self.device = cfg,seed,device
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.env = SpotMarket(cfg,cfg["training"]["parallel_markets"])
        self.actor,self.critic = initial_models(cfg)
        self.roll_actor = self.actor
        self.ao = torch.optim.Adam(self.actor.parameters(),lr=cfg["training"]["actor_lr"],eps=1e-5)
        self.co = torch.optim.Adam(self.critic.parameters(),lr=cfg["training"]["critic_lr"],eps=1e-5)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed,1729]))
        self.updates = 0

    def update(self):
        # The archived optimizer sums every active decision's likelihood once per role and period.
        with patch.multiple(learning,STAGES=ROLES,WIDTH=WIDTHS):
            return super().update()


def load_checkpoint(path):
    w = torch.load(path,map_location="cpu",weights_only=True)
    if w["cfg"].get("spot_delivery",{}).get("version") != 1:
        raise ValueError("Not a spot-delivery checkpoint")
    actor,_ = initial_models(w["cfg"])
    actor.load_state_dict(w["actor"])
    return w["cfg"],actor.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="Local training directory outside OneDrive")
    parser.add_argument("--resume",action="store_true")
    opts = parser.parse_args()
    out = opts.output.resolve()
    if any("onedrive" in name.lower() for name in out.parts):
        raise ValueError("Place the training runtime outside OneDrive, then archive the completed results")
    out.mkdir(parents=True,exist_ok=True)
    from market_factorial.spot_audit import audit
    audit_file = out/"audit.json"
    provenance = sources()
    if not audit_file.exists() or json.loads(audit_file.read_text())["sources"] != provenance:
        write_json(audit_file,dict(**audit(),sources=provenance,common_init=sha(START)))
    with patch.multiple(run,OUT=out,INIT=START,setup=config,Trainer=SpotTrainer,sources=sources):
        run.execute("D",45,"cpu",opts.resume)


if __name__ == "__main__":
    main()
