"""Leave one development seed out, rerank, and measure static price diagnostics."""
import csv, math
import numpy as np
from sweep import (TABLE, METHODS, VARS, ROOT, read, configs, seeds, base, folder)
from collections import Counter
def omit(groups,a,v,held):
    ranks=[]
    for c in range(len(configs(a,v))):
        ls=[r for r in groups['dev',a,v,c] if r['seed']!=held]
        sc=[-sum(r['stable'] for r in ls),float(np.mean([r['gain'] for r in ls]))]
        if v=='static':
            sc.insert(0,-sum(r['both'] for r in ls))
            sc.append(float(np.mean([r['err'] for r in ls])))
        ranks.append((sc,c!=base(a,v),c))
    return min(ranks)[-1]

def loo(groups,a,v,chosen):
    assert omit(groups,a,v,None)==chosen
    ranks=Counter(omit(groups,a,v,s) for s in seeds(a,v,'dev'))
    return ranks

def diagnostic(work,out,groups,choices,names):
    with (out/'leave-one-out.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['算法','市场','全样本入选格号','去掉的筛选种子','重新入选格号','学习率','探索设置','是否保持原选择'])
        for a in METHODS:
            for v in VARS:
                c=choices[a,v];assert c==omit(groups,a,v,None)
                for s in seeds(a,v,'dev'):
                    k=omit(groups,a,v,s)
                    w.writerow([names[a],'单期' if v=='static' else '重复',c,s,k,*configs(a,v)[k],int(c==k)])
    with (out/'static-diagnostics.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['算法','格号','策略','种子','厂商','均价','平均绝对误差','实际利润','最佳回应价','单方增益',
                    '是否已报离散最佳回应','Q表对最佳回应的估值','最佳回应真实收益减Q估值','价格下限概率','价格上限概率','报价第5百分位','报价中位数','报价第95百分位'])
        for a in METHODS:
            for k in sorted({choices[a,'static'],base(a,'static')}):
                tag='原配置及入选' if k==base(a,'static')==choices[a,'static'] else ('原配置' if k==base(a,'static') else '入选')
                for r in groups['test',a,'static',k]:
                    s=r['seed']
                    d=folder(work,('test',a,'static',k,s))
                    e=read(d/'primary_evaluation.json')
                    if a in TABLE:
                        with np.load(d/'primary.npz',allow_pickle=False) as st:q=st['q'].copy()
                    for i,f in enumerate(e['firms']):
                        ps=[f[x] for x in ['mean_price','abs_error','profit','br_price','br_gain']]
                        if a in TABLE:
                            best=round((f['br_price']-1.4)/.05)
                            qbest=q[i,0,best]
                            metrics=[int(abs(ps[0]-ps[3])<1e-12),qbest,ps[2]+ps[4]-qbest,int(ps[0]==1.4),int(ps[0]==2.1),ps[0],ps[0],ps[0]]
                        else:
                            metrics=[None,None,None]+[f[k] for k in ['at_floor','at_ceiling','p05','p50','p95']]
                        w.writerow([names[a],k,tag,s,i+1,*ps,*metrics])
