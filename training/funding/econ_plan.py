from common import *
from functools import lru_cache
@lru_cache(None)
def markets():
    return {x['market_id']:x for x in readrows(HERE/'inputs/markets.csv')}
@lru_cache(None)
def anchors():
    return {x['market_id'] for x in readrows(HERE/'inputs/anchors16.csv')}
def job(row):
    m=markets()[row['market_id']]
    return (row['phase'],row['algorithm'],row['mode'],int(row['cell']),row['job_id'],row['market_id'],float(m['share']),float(m['fee_yuan']),float(m['pv_A']),float(m['pv_B']),int(row['seed']))
@lru_cache(None)
def jobs(which='all'):
    jj=[job(r) for f in ['jobs_static','jobs_repeated'] for r in readrows(HERE/f'inputs/{f}.csv')]
    assert len(jj)==len({j[4] for j in jj})==28312 and len(markets())==3467 and len(anchors())==16
    a=[j for j in jj if j[0]=='screen' and j[5] in anchors()]
    rest=[j for j in jj if j[0]=='screen' and j[5] not in anchors()]
    h=[j for j in jj if j[0]=='holdout'];r=[j for j in jj if j[0]=='repeat']
    assert [len(z) for z in (a,rest,h,r)]==[128,27608,384,192]
    return dict(first=a,rest=rest,holdout=h,repeat=r,all=a+rest+h+r,static=a+rest+h,more=rest+h+r)[which]
def group(j):return (['screen','holdout','repeat'].index(j[0]),j[1]!='reinforce',j[1],j[2])
def code():
    return hash_files(['econ_plan.py','credit_phase2/econ_net.py','credit_phase2/game.py','credit_phase2/__init__.py','inputs/markets.csv','inputs/jobs_static.csv','inputs/jobs_repeated.csv'])
