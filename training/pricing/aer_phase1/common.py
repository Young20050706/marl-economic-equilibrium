"""Shared protocol, independent random streams and atomic checkpoint I/O."""
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw

SEEDS = tuple(range(101, 113))
ALGORITHMS = ("qlearning", "dyna", "reinforce", "mappo")
VARIANTS = ("static", "repeated")
BATCH = 3072
BUDGET = 2500 * BATCH
CAP = 2 * BUDGET
WINDOW = 100_000
PRICE_TOL = .01
GAIN_TOL = .01
GAMMA = .95
PROTOCOL = "phase1_clean_duopoly_v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


@contextmanager
def atomic_file(path, binary=True, encoding="utf8"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=path.parent)
    try:
        opts = {} if binary else {"encoding": encoding, "newline": ""}
        with os.fdopen(fd, "wb" if binary else "w", **opts) as f:
            yield f
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, obj):
    with atomic_file(path, False) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_npz(path, **arrays):
    with atomic_file(path) as f:
        np.savez_compressed(f, **arrays)


def write_torch(path, obj):
    import torch
    with atomic_file(path) as f:
        torch.save(obj, f)


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"1"); f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Pricing:
    def __init__(self, original=False):
        self.original = original
        self.cost, self.quality, self.mu = (1., 2., .25) if original else (1., 2.10, .26)
        def share(p):
            return 1 / (2 + np.exp((p-self.quality)/self.mu))
        self.nash = brentq(lambda p: p-self.cost-self.mu/(1-share(p)), 1., 3.)
        self.joint = brentq(lambda p: p-self.cost-self.mu/(1-2*share(p)), 1., 3.)
        self.pi_n = float((self.nash-self.cost)*share(self.nash))
        self.pi_m = float((self.joint-self.cost)*share(self.joint))
        d = self.joint-self.nash
        self.grid = (np.linspace(self.nash-.1*d, self.joint+.1*d, 15) if original
                     else np.arange(140,211,5,dtype=float)/100)
        p = self.grid[:,None]
        self.pay = np.ascontiguousarray(self.profit(p,self.grid[None,:]))
        optimal = self.pay >= self.pay.max(0,keepdims=True)-1e-12
        self.pure = np.argwhere(optimal & optimal.T)
        joint = self.pay+self.pay.T
        self.joint_grid = np.argwhere(joint >= joint.max()-1e-12)
        self.br_grid = self.pay.argmax(axis=0)

    def profit(self, p, other):
        return (p-self.cost)/(1+np.exp((p-self.quality)/self.mu)+np.exp((p-other)/self.mu))

    def myopic(self, rival_price):
        z = np.exp((self.quality-self.cost)/self.mu-1)/(1+np.exp((self.quality-rival_price)/self.mu))
        p = self.cost+self.mu*(1+np.real(lambertw(z)))
        return np.clip(p, self.grid[0], self.grid[-1])

    def description(self):
        return dict(cost=self.cost, quality=self.quality, mu=self.mu, outside=0., discount=GAMMA,
                    prices=self.grid.tolist(), continuous_nash=self.nash, continuous_joint=self.joint,
                    grid_pure=self.grid[self.pure].tolist(), grid_joint=self.grid[self.joint_grid].tolist(),
                    competitive_profit=self.pi_n, joint_profit_per_firm=self.pi_m)


def normal_root(value):
    p = Path(value).resolve()
    if any("onedrive" in part.lower() for part in p.parts):
        raise ValueError(f"Choose an experiment directory outside OneDrive: {p}")
    return p
