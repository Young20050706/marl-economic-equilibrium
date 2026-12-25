"""Active roles, bilateral contracts and experiment parameters for the long study."""
from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OBJECTIVES = ("payout", "ocf_after_interest")
OPENINGS = ("base", "half_cash", "double_cash", "core_cash", "middle_cash", "stock", "operating12")
SEEDS = tuple(range(101, 107))
CHECKPOINTS = (0, 50, 500, 1000, 2500, 5000)
PHASES = ("bank", "exit", "finance", "core", "assembly", "intent", "middle", "source",
          "confirm", "operations", "dividends")


@dataclass
class Layout:
    copies: int

    def __post_init__(self):
        k = self.copies
        if k not in (1, 2, 3):
            raise ValueError("Expected one, two or three firms of each type")
        self.firms = 4*k
        self.roles = self.firms+1
        self.block = 2*k*k
        self.edges = 2*self.block
        self.core = slice(0, k)
        self.middle = slice(k, 3*k)
        self.source = slice(3*k, 4*k)
        self.names = tuple(f"{kind}{i+1}" for kind in "CABX" for i in range(k))
        self.buy = np.r_[np.repeat(np.arange(k), 2*k), np.repeat(np.arange(k, 3*k), k)]
        self.sell = np.r_[np.tile(np.arange(k, 3*k), k), np.tile(np.arange(3*k, 4*k), 2*k)]
        self.buyers = np.eye(self.firms)[self.buy]
        self.sellers = np.eye(self.firms)[self.sell]
        self.layers = ((0,k,0,self.block,k,3*k), (k,3*k,self.block,self.edges,3*k,4*k),
                       (3*k,4*k,self.edges,self.edges,4*k,4*k))
        self.local = np.stack([np.zeros(2*k, dtype=int)] + [
            np.flatnonzero((self.buy == i) | (self.sell == i)) for i in range(self.firms)])
        core, middle, source = (tuple(range(1,k+1)), tuple(range(k+1,3*k+1)),
                                tuple(range(3*k+1,4*k+1)))
        firms = tuple(range(1, 4*k+1))
        self.stage = dict(bank=(0,), exit=firms, finance=firms, core=core, assembly=core,
                          intent=middle, middle=middle, source=source, confirm=middle,
                          operations=firms, dividends=firms)
        self.width = dict(bank=2*self.firms, exit=1, finance=2, core=10*k, assembly=1,
                          intent=2*k, middle=7*k, source=4*k, confirm=k, operations=2, dividends=1)
        self.categories = dict(core=2*k, middle=k)


def config(copies, objective="payout"):
    if objective not in OBJECTIVES:
        raise ValueError(objective)
    Layout(copies)
    base = json.loads((ROOT/"config_middle_cost_1p8.json").read_text(encoding="utf8"))
    return dict(copies=copies, objective=objective, market=base["market"], training=base["training"])


def stream(seed, stage, copies=0):
    """Stable, independent streams, shared by the two arms of a given pair."""
    return int(np.random.SeedSequence([seed, stage, copies]).generate_state(1)[0])
