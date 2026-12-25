from pathlib import Path
if (Path(__file__).parent/'mem_plan.py').exists():
    from mem_eval import *
    jj=jobs('first');items=[jj[4]]
else:
    from econ_eval import *
    jj=jobs('first');items=jj[0:64:4]+jj[64::4]
for j in jj:
    assert evaluated(j,VER,EV)
    z,meta=readtask(j,VER)
    assert z['w0'].shape[0]==34
for j in items:print(verify(j))
print('First batch validated:',len(jj),len(items))
