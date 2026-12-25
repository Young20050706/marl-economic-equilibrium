"""Fixed protocol, paired seeds, and immutable model names."""
from . import ROOT
from credit_phase2.game import G,F,MU,read,dump,save,sha,configs as oldgrid
from pathlib import Path
import json,os,sys,math,time
import numpy as np
MKT=('price','credit')
ALG=('reinforce','mappo')
MEM=(1,2,4,8,0)  # zero selects an LSTM, never a zero-history feedforward policy
LAGS=(1,2,4,8,9,16,32,64,128)
TRUNC=(1,2,4,8,16,32,64)
NAMES={1:'K1',2:'K2',4:'K4',8:'K8',0:'LSTM'}
SCENES=[(m,a,k) for m in MKT for a in ALG for k in MEM]
def grid(m,a):
    return [q for q in oldgrid(a,'repeated') if m=='credit' or q[2]==1]
def fixed(m,a):
    return {('price','reinforce'):2,('price','mappo'):3,('credit','reinforce'):22,('credit','mappo'):28}[m,a]
def seeds(stage):return range(13101,13105) if stage=='dev' else range(19101,19113)
def key(m,a,k):return f'{m}-{a}-{NAMES[k]}'
def folder(j):
    stage,m,a,k,c,s=j
    return ROOT/stage/m/a/NAMES[k]/f'{c:02}'/str(s)
def groups(stage,selection=None):
    if stage=='test' and selection is None:selection=read(ROOT/'selection.json')
    for m,a,k in SCENES:
        cs=range(len(grid(m,a))) if stage=='dev' else sorted({fixed(m,a),selection[key(m,a,k)]['winner']})
        yield [(stage,m,a,k,c,s) for c in cs for s in seeds(stage)]
def jobs(stage,selection=None):return [z for g in groups(stage,selection) for z in g]
def sol(m):
    if m=='price':return .23674006705104936,.373061859614665
    return .23514399082458623,.32731261273021073
def protocol():
    return dict(version='memory3_v1',markets=MKT,algorithms=ALG,windows=MEM,initial_history=8,
        economic=dict(gamma=G,fee=F,quality=2.1,cost=1,mu=MU,credit_share=.2,prices=[1.4,2.1],outside=0),
        dev=list(seeds('dev')),test=list(seeds('test')),batch=3072,updates=2500,reinforce=[12,256],
        mappo=[96,32],epochs=3,minibatches=4,lambda_gae=.95,clip=.15,critic_lr=.0005,grad_clip=.7,
        fixed_windows=[64,64],lstm=32,forget_bias=1.,lags=LAGS,trunc=TRUNC,
        stability=dict(tail=34,price=.01,probability=.01,probes='64 on path and 64 perturbed, exact history replay'),
        metrics=dict(paths=512,burn=256,measure=512,deviation=256,secondary_validation=256,bootstrap=10000),
        response=dict(actor='PPO LSTM32',lr=.0003,std=.12,multiplier=1,dev=[1,500],test=[3,2500],clock='public histories only'),
        ranking='Max stable count on combined probes, min mean nonnegative maximum unilateral gain; then fixed cell, index.',
        cells={key(m,a,k):dict(params=grid(m,a),reference=fixed(m,a)) for m,a,k in SCENES})
def log(tag,**data):
    r=dict(pid=os.getpid(),at=time.strftime('%Y-%m-%d %H:%M:%S'),**data)
    dump(ROOT/(tag+'.json'),r)
    with (ROOT/(tag+'.jsonl')).open('a',encoding='utf8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(r,flush=True)
def freeze_sources(tag,names):
    src={s:sha(Path(__file__).parent/s) for s in names}
    path=ROOT/('source-'+tag+'.json')
    if path.exists():
        if read(path)!=src:raise RuntimeError('Source changed, start a new run: '+tag)
    else:dump(path,src)
def register():
    assert len(jobs('dev'))==2560 and sum(len(grid(m,a)) for m,a,k in SCENES)==640
    p=ROOT/'protocol.json';r=json.loads(json.dumps(protocol()))
    if p.exists():assert read(p)==r
    else:dump(p,r)
if __name__=='__main__':
    register();print(ROOT)
