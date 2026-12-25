"""Price game and clipped-normal actors, adapted from the project's validated MAPPO benchmark."""
import math
import numpy as np
from scipy.optimize import brentq
import torch
from torch import nn

COST, QUALITY, MU, DISCOUNT = 1., 2.10, .26, .95


def symmetric_share(p):
    return 1. / (2. + math.exp((p - QUALITY) / MU))


NASH = brentq(lambda p: p-COST-MU/(1-symmetric_share(p)), 1., 2.)
MONOPOLY = brentq(lambda p: p-COST-MU/(1-2*symmetric_share(p)), 1., 3.)
LOW, HIGH = 1.40, 2.10
SPAN = HIGH-LOW
PI_N = (NASH-COST)*symmetric_share(NASH)
PI_M = (MONOPOLY-COST)*symmetric_share(MONOPOLY)
SEEDS = tuple(range(101,113))
PARAMS = dict(updates=2500, markets=96, periods=32, epochs=3, minibatches=4,
              actor_lr=.00015, critic_lr=.0005, gae_lambda=.95, clip=.15, max_norm=.7,
              hidden=64, start_std=.24, discount=DISCOUNT)


def profit(p, other):
    demand = 1. / (1.+np.exp((p-QUALITY)/MU)+np.exp((p-other)/MU))
    return (p-COST)*demand


def tensor_profit(actions):
    prices = LOW + SPAN*actions
    utilities = ((QUALITY-prices)/MU).exp()
    return (prices-COST)*utilities/(1+utilities.sum(-1,keepdim=True))


class IndependentActors(nn.Module):
    def __init__(self):
        super().__init__()
        widths=(2,64,64,1)
        self.weights=nn.ParameterList()
        self.biases=nn.ParameterList()
        for layer,(size,output) in enumerate(zip(widths,widths[1:])):
            weights=torch.empty(2,size,output)
            for firm in range(2):
                nn.init.orthogonal_(weights[firm], gain=.02 if layer==2 else math.sqrt(2))
            self.weights.append(nn.Parameter(weights))
            self.biases.append(nn.Parameter(torch.zeros(2,1,output)))
        self.log_std=nn.Parameter(torch.full((2,), math.log(PARAMS["start_std"])))

    def forward(self, history):
        x=(2*history-1).unsqueeze(0).expand(2,-1,-1)
        for layer,(weight,bias) in enumerate(zip(self.weights,self.biases)):
            x=torch.baddbmm(bias,x,weight)
            if layer<2:
                x=x.tanh()
        return x[:,:,0].T.sigmoid(), self.log_std.clamp(-5.8,-.15).exp()


def log_probability(actions, loc, sd):
    z=(actions-loc)/sd
    interior=-.5*z.square()-sd.log()-.5*math.log(2*math.pi)
    return torch.where(actions<=0,torch.special.log_ndtr(-loc/sd),
                       torch.where(actions>=1,torch.special.log_ndtr((loc-1)/sd),interior))


def critic():
    net=nn.Sequential(nn.Linear(2,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2))
    for layer in net:
        if isinstance(layer,nn.Linear):
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
    return net
