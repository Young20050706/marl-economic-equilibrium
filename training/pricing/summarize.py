"""Publication tables. Every inferential comparison uses paired training seeds."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import sys, json, csv, math, os, hashlib
from sweep import (METHODS, TABLE, VARS, BUDGET, axes, configs, base, seeds, ROOT,
                   write_json, sha, read)
from verify import collect
import numpy as np
LABEL=dict(qlearning='Q-learning',dyna='Dyna-Q',reinforce='REINFORCE',mappo='MAPPO')
TITLE=dict(static='单期',repeated='重复',dev='筛选',test='复验')
STATIC=['stable','correct','both','price','profit','delta','err','loss','gain','avg_gain','floor']
DYNAMIC=['stable','price','profit','delta','gain','avg_gain','cuts','lose','cut_total','cut_today','rival','recovery','mesh','cycle_nash']
FIELDS=dict(static=STATIC,repeated=DYNAMIC)
NAMES=dict(algo='算法',variant='市场',stage='样本',c='格号',seed='训练种子',x='学习率',y='探索参数',
           yr='探索参数名',baseline='原配置',selected='筛选入选',periods='真实市场期',stable='双方稳定',correct='单期准确',
           both='单期稳定且准确',price='单厂均价_元',profit='单厂利润_元每期',delta='标准化利润增益',
           err='两家较大平均绝对误差_元',loss='平均单期相对最优利润损失',gain='两家较大单方增益_元每期',
           avg_gain='两家平均单方增益_元每期',floor='单期触及下限概率',cuts='实际降价路径数',lose='降价方折现亏损比例',
           cut_total='降价方256期折现总利润差_元',cut_today='降价方首期利润差_元',rival='对手次期价格差_元',
           recovery='降价后恢复比例',mesh='连续回应两种网格差最大值',cycle_nash='离散重复路径双方无动态偏离机会',
           n='训练种子数',ncut='有实际降价的种子数',stable_n='稳定种子数',both_n='单期稳定且准确种子数',correct_n='单期准确种子数',
           low='区间下限',high='区间上限',baseline_mean='原配置均值',selected_mean='入选配置均值',diff='入选减原配置',
           metric='指标',neg='差值负种子数',pos='差值正种子数',eq='差值为零种子数',elapsed='耗时秒',
           weight_sha='权重SHA256',path_sha='回放SHA256',n_positive='利润高于竞争基准种子数',min_d='最小标准化利润增益',
           max_d='最大标准化利润增益',mesh_max='最大网格差')
def groupby(rows):
    g=defaultdict(list)
    for r in rows:g[(r['stage'],r['algo'],r['variant'],r['c'])].append(r)
    for ls in g.values():ls.sort(key=lambda t:t['seed'])
    return dict(g)

def params(a,v,c):
    x,y=configs(a,v)[c]
    return dict(algo=a,variant=v,c=c,x=x,y=y,yr='β' if a in TABLE else 'σ0',baseline=c==base(a,v))

def aver(xs):
    a=[float(x) for x in xs if x is not None]
    return float(np.mean(a)) if a else None

def aggregate(ls):
    a,v,c,stage=[ls[0][k] for k in ('algo','variant','c','stage')]
    d=dict(stage=stage,**params(a,v,c),n=len(ls),stable_n=sum(r['stable'] for r in ls))
    if v=='static':
        d['correct_n']=sum(r['correct'] for r in ls)
        d['both_n']=sum(r['both'] for r in ls)
    else:
        d['ncut']=sum(r['cuts']>0 for r in ls)
        d['mesh_max']=max(r['mesh'] for r in ls)
    for k in FIELDS[v]:d[k]=aver([r[k] for r in ls])
    d.update(n_positive=sum(r['delta']>0 for r in ls),min_d=min(r['delta'] for r in ls),max_d=max(r['delta'] for r in ls))
    return d

def paired(ls1,ls2,k):
    u={r['seed']:r[k] for r in ls1 if r.get(k)!=None};v={r['seed']:r[k] for r in ls2 if r.get(k)!=None}
    common=sorted(set(u)&set(v));n=len(common)
    if not n:return dict(n=0,diff=None,low=None,high=None)
    ref=np.array([u[t] for t in common],float);new=np.array([v[t] for t in common],float)
    diff=new-ref
    # Deterministic resampling, identical pairs, no firm- or path-level pseudoreplication.
    rng=np.random.default_rng(20261212)
    if n>1:
        pr=diff[rng.integers(n,size=(10000,n))].mean(1)
        low,high=[float(t) for t in np.quantile(pr,[.025,.975])]
    else:low=high=None
    return dict(n=n,baseline_mean=float(ref.mean()),selected_mean=float(new.mean()),
                diff=float(diff.mean()),low=low,high=high,
                neg=int(np.count_nonzero(diff< -1e-12)),pos=int(np.count_nonzero(diff>1e-12)),
                eq=int(np.count_nonzero(abs(diff)<=1e-12)))

def wilson(x,n):
    z=1.95996398454
    den=n+z*z
    mid=(x+z*z/2)/den;rad=z*math.sqrt(x*(1-x/n)+z*z/4)/den
    return max(0,mid-rad),min(1,mid+rad)

def to_csv(path,items,cols):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow([NAMES.get(k,k) for k in cols])
        for r in items:
            out=[]
            for k in cols:
                t=r.get(k)
                if k in ('algo','variant','stage'): t=LABEL.get(t,TITLE.get(t,t))
                if k=='metric':t=NAMES.get(t,t)
                if isinstance(t,bool):t=int(t)
                out.append(t)
            w.writerow(out)

def build(work,out,preview=False):
    cfg=read(work/'protocol.json')
    if preview:
        # Do not issue an unfinished result. Use measured cells as a private sizing proof.
        rows=[]
        for name in ('table','neural'):
            log=work/(name+'.jsonl')
            for line in log.read_text(encoding='utf8').splitlines():
                if not line.endswith(']'):continue
                _,stage,a,v,c,s,_=json.loads(line)
                rows.append(read(work/stage/a/v/f'{c:02d}'/str(s)/'result.json'))
        choices={(a,v):base(a,v) for a in METHODS for v in VARS}
    else:
        ev=read(work/'verified.json')
        assert ev['verified']=='complete' and ev['sha256']==sha(work/'protocol.json')
        rows,choices=collect(work)
        assert len(rows)==ev['n'] and len(set(r['id'] for r in rows))==len(rows)
    groups=groupby(rows)
    if preview:
        for a in METHODS:
            for v in VARS:
                seen=[ls for (stage,aa,vv,c),ls in groups.items() if stage=='dev' and a==aa and v==vv]
                if not seen:raise ValueError(f'Wait for first {a}/{v} data')
                f=work/(a+'-'+v+'-choice.json')
                if f.exists():choices[a,v]=read(f)['winner']
                for c in range(len(configs(a,v))):
                    x,y=configs(a,v)[c]
                    if ('dev',a,v,c) not in groups:
                        groups['dev',a,v,c]=[dict(r,c=c,x=x,y=y,baseline=c==base(a,v)) for r in seen[0]]
                for c in set([choices[a,v],base(a,v)]):
                    if len(groups.get(('test',a,v,c),[]))<len(seeds(a,v,'test')):groups['test',a,v,c]=groups['dev',a,v,c]
    data={}
    for key,ls in groups.items():
        stage,a,v,c=key
        if not preview:assert [r['seed'] for r in ls]==list(seeds(a,v,stage))
        data[key]=dict(**aggregate(ls),selected=choices[a,v]==c)
    comparison={}
    for a in METHODS:
        for v in VARS:
            for k in FIELDS[v]:
                comparison[a,v,k]=paired(groups['test',a,v,base(a,v)],groups['test',a,v,choices[a,v]],k)
    out.mkdir(exist_ok=True,parents=True)
    if not preview:
        sort={a:k for k,a in enumerate(METHODS)}
        ordered=sorted(rows,key=lambda r:(r['stage'],sort[r['algo']],r['variant'],r['c'],r['seed']))
        for r in ordered:
            r['yr']='β' if r['algo'] in TABLE else 'σ0'
            r['selected']=choices[r['algo'],r['variant']]==r['c']
        head='stage algo variant c x yr y baseline selected'.split()
        all_fields=list(dict.fromkeys(STATIC+DYNAMIC))
        to_csv(out/'seeds.csv',ordered,head+['seed','periods']+all_fields+['weight_sha','path_sha'])
        to_csv(out/'grid.csv',sorted(data.values(),key=lambda r:(r['stage'],sort[r['algo']],r['variant'],r['c'])),
             head+['n','stable_n','correct_n','both_n','ncut','n_positive']+all_fields+['min_d','max_d','mesh_max'])
        to_csv(out/'paired.csv',[dict(algo=a,variant=v,metric=k,**val) for (a,v,k),val in comparison.items()],
               'algo variant metric n baseline_mean selected_mean diff low high pos eq neg'.split())
        write_json(out/'selected.json',{a:{v:dict(**params(a,v,choices[a,v]),
                   original=list(configs(a,v)[base(a,v)]),holdout=data['test',a,v,choices[a,v]]) for v in VARS} for a in METHODS})
        import gzip
        # Standalone evidence for reproducing choices without the large checkpoint directory.
        blob=json.dumps(ordered,separators=(',',':'),allow_nan=False).encode('utf8')
        (out/'summary-records.json.gz').write_bytes(gzip.compress(blob,compresslevel=8,mtime=0))
        with (out/'three-way.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['算法','配置','种子','单期均价','重复均价','重复减单期价格','单期利润','重复利润','重复减单期利润','价格和利润同升'])
            for a in METHODS:
                for kind in ('原配置','入选配置'):
                    def byvariant(v):
                        c=choices[a,v] if kind=='入选配置' else base(a,v)
                        return {r['seed']:r for r in groups['test',a,v,c]}
                    st=byvariant('static');rp=byvariant('repeated')
                    for s in sorted(set(st)&set(rp)):
                        x,y=st[s],rp[s]
                        w.writerow([LABEL[a],kind,s,x['price'],y['price'],y['price']-x['price'],
                            x['profit'],y['profit'],y['profit']-x['profit'],
                            int(y['price']>x['price'] and y['profit']>x['profit'])])
        with (out/'mechanisms.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['算法','市场','参数','设定','等权平均的参数组合数','两家稳定率','单期通过率','均价',
                        '单厂利润','标准化利润增益','两家较大单方改策增益','单期平均相对利润损失','单期触底频率'])
            for a in METHODS:
                for v in VARS:
                    for variable in ['x','y']:
                        lab='学习率' if variable=='x' else ('探索衰减系数' if a in TABLE else '探索初始标准差')
                        source=[data['dev',a,v,k] for k in range(len(configs(a,v)))]
                        for x in sorted(set(r[variable] for r in source)):
                            ls=[r for r in source if r[variable]==x]
                            w.writerow([LABEL[a],TITLE[v],lab,x,len(ls)]+
                             [aver([r.get(m) for r in ls]) for m in ['stable','both','price','profit','delta','gain','loss','floor']])
        from robustness import diagnostic
        diagnostic(work,out,groups,choices,LABEL)
    return rows,choices,groups,data,comparison,cfg
