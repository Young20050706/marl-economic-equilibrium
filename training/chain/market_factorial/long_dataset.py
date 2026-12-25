"""Seeded in-memory teaching papers and separate development / held-out inputs."""
import numpy as np
import torch
from market_factorial.long_layout import stream
from market_factorial.long_cases import CASES,ORDINARY,BIDS,Lesson,fixture,middle
from market_factorial.long_bargain import cases as price_cases
from market_factorial.long_market import Market
from market_factorial.long_policy import Policy


class Paper:
    def __init__(self,cfg):
        self.cfg=cfg
        self.cols={}
        self.labels=[]
        self.bargains=[]

    def append(self,name,data):
        count=next(iter(data.values()))[1].shape[1]
        self.labels.append(np.full(count,CASES.index(name),np.int16))
        for stage,(obs,target,supervised,term,valid) in data.items():
            for suffix,item,dtype in (("obs",obs,np.float16),("target",target,np.float32),
                                      ("supervised",supervised,bool),("term",term,np.int8),("valid",valid,bool)):
                self.cols.setdefault(stage+"_"+suffix,[]).append(item.swapaxes(0,1).astype(dtype,copy=True))

    def finish(self):
        self.case=np.concatenate(self.labels)
        self.arr={}
        for key in list(self.cols):
            self.arr[key]=np.concatenate(self.cols.pop(key))
        self.rows_by_name={name:np.flatnonzero(self.case==i) for i,name in enumerate(CASES)}
        return self

    def rows(self,names):
        return np.isin(self.case,[CASES.index(n) for n in names])

    def tensor(self,stage,key,rows,device):
        arr=self.arr[stage+"_"+key][rows].swapaxes(0,1)
        tensor=torch.from_numpy(arr).to(device)
        return tensor.float() if key in ("obs","target") else tensor


def generate(cfg,seed,phase,split="train",actor=None):
    streams={"train":100,"dev":200,"test":300}
    phases={"normal":1,"middle":2,"all":3}
    # Held-out fixtures are fixed across both trained arms and all six seeds.
    base=stream(seed if split=="train" else 730071,streams[split]+phases[phase],cfg["copies"])
    rng=np.random.default_rng(base)
    paper=Paper(cfg)
    count=96 if split=="train" else 48
    names=() if phase=="normal" else middle.LABELS if phase=="middle" else ORDINARY+BIDS
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(stream(base,29))
        for name in names:
            for start in range(0,count,32):
                ids=range(start,min(start+32,count))
                if name in BIDS:
                    data,summary=price_cases(cfg,name,ids,base)
                    paper.bargains.append(dict(name=name,ids=list(ids),arms=summary["arms"].tolist(),
                                              valid=summary["valid"].tolist(),best=summary["best"].tolist()))
                    paper.append(name,data)
                else:
                    m,fix=fixture(cfg,name,ids,base)
                    lesson=Lesson(fix)
                    m.step(lesson,rng.normal(24.,(4/3)**.5,m.n))
                    paper.append(name,lesson.data)
        def trajectory(name,paths,periods,partner,autonomous=False):
            m=Market(cfg,paths)
            lesson=Lesson(student=Policy(partner) if partner is not None else None)
            for _ in range(periods):
                if partner is not None:
                    lesson.mix=np.full(paths,True) if autonomous else rng.random(paths)<.4
                m.step(lesson,rng.normal(24.,(4/3)**.5,paths))
                paper.append(name,lesson.data)
        if phase!="middle":
            trajectory("正常连续经营",48 if split=="train" else 16,32,None)
        if phase=="all":
            trajectory("策略偏离后复习",32 if split=="train" else 16,32,actor)
            if split=="train" and actor is not None:
                trajectory("策略偏离后复习",24,96,actor,autonomous=True)
    return paper.finish()
