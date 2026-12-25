"""Exact cash and discounted credit shares, stage game and fixed ex ante sweep."""
import numpy as np, os, json, hashlib, time
from pathlib import Path
from . import ROOT
from scipy.optimize import brentq, minimize_scalar, minimize, root
F=.05
G=.95
MU=.26
P=np.arange(140,211,5)/100
BUDGET=7_680_000
ALG=('qlearning','dyna','reinforce','mappo')
MODES=('static','repeated')
def dump(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.tolist()),encoding='utf8')
    os.replace(tmp,path)
def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,**data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    os.replace(tmp,path)
def sales(p,d,q,e):
    x=np.exp((2.1-p)/MU);y=np.exp((2.1-q)/MU)
    return .8*x/(1+x+y),.2*d*x/(1+d*x+e*y)
def profit(p,d,q,e):
    c,k=sales(p,d,q,e)
    return (p-1)*c+(G*p-1)*k-F*d
def matrix(credit):
    p=np.repeat(P,1+int(credit));d=np.arange(len(p))%(1+int(credit))
    r=profit(p[:,None],d[:,None],p[None,:],d[None,:])
    return p,d,r
def dp(x,k,y,l):
    q,h=sales(x,k,y,l)
    return q*(1-(x-1)*(1-q/.8)/MU)+h*(G-(G*x-1)*(1-h/.2)/MU)
def br(d,q,e):
    return brentq(lambda x:dp(x,d,q,e),1.4,2.1)
def theory(credit):
    n=1+int(credit);p,d,r=matrix(credit)
    opt=r>=r.max(axis=0)-1e-12
    def pair(x,y,k,l):
        return [float(x),int(k),float(y),int(l),float(profit(x,k,y,l)),float(profit(y,l,x,k))]
    grid=[pair(p[i],p[j],d[i],d[j]) for i,j in np.argwhere(opt&opt.T)]
    js=r+r.T
    joint=[pair(p[i],p[j],d[i],d[j]) for i,j in np.argwhere(js>=js.max()-1e-12)]
    fixed=[];cont=[];both=[];sub=[]
    for k in range(n):
        for l in range(n):
            z=r[k::n,l::n];w=r[l::n,k::n]
            xy=np.argwhere((z>=z.max(0)-1e-12)&(w>=w.max(0)-1e-12).T)
            sub.extend(pair(P[i],P[j],k,l) for i,j in xy)
            x=brentq(lambda t:t-br(k,br(l,t,k),l),1.4,2.1)
            y=br(l,x,k)
            row=pair(x,y,k,l)
            gaps=[]
            for u,h,v,b in ((x,k,y,l),(y,l,x,k)):
                best=max(profit(br(a,v,b),a,v,b) for a in range(n))
                xx=np.linspace(1.4,2.1,20001)
                assert max(profit(xx,a,v,b).max() for a in range(n))<=best+1e-10
                gaps.append(float(best-profit(u,h,v,b)))
            fixed.append([row,gaps])
            if max(gaps)<1e-9:cont.append(row)
            def obj(t):
                i,j=t
                return -profit(i,k,j,l)-profit(j,l,i,k)
            fits=[minimize(obj,[i,j],bounds=[(1.4,2.1)]*2,method='L-BFGS-B',tol=1e-13) for i in (1.4,1.8,2.1) for j in (1.4,1.8,2.1)]
            xx,yy=min(fits,key=lambda fit:fit.fun).x
            both.append(pair(xx,yy,k,l))
    mixes=[];cmix=[]
    if credit:
        for i in range(1,30,2):
            for j in range(0,30,2):
                gap=r[i]-r[j]
                if abs(gap[i]-gap[j])<1e-14:continue
                a=gap[j]/(gap[j]-gap[i])
                u=a*r[:,i]+(1-a)*r[:,j]
                if 0<a<1 and u.max()-min(u[i],u[j])<1e-11:
                    mixes.append([p[i],p[j],a,u.max()])
        def res(t):
            x,y,a=t
            def mix(fn,z,k):return a*fn(z,k,x,1)+(1-a)*fn(z,k,y,0)
            return [mix(dp,x,1),mix(dp,y,0),mix(profit,x,1)-mix(profit,y,0)]
        sol=root(res,[1.53,1.51,.8],tol=1e-12)
        x,y,a=sol.x
        assert 0<a<1 and max(np.abs(res(sol.x)))<1e-10
        val=a*profit(y,0,x,1)+(1-a)*profit(y,0,y,0)
        for k in (0,1):
            t=np.linspace(1.4,2.1,20001)
            assert (a*profit(t,k,x,1)+(1-a)*profit(t,k,y,0)).max()<val+1e-9
        cmix.append([x,y,a,val])
    assert len(grid)==len(cont)==n
    assert len(mixes)==2*int(credit)
    if credit:
        assert np.allclose(grid[1][:4],[1.60,1,1.55,0])
        assert np.allclose(cont[1][::2][:2],[1.60497327,1.54499797])
    else:assert np.allclose(cont[0][0],1.49674007)
    def desc(pure,fix,joint,mix):
        return dict(pure=pure,fixed=fix,joint=joint,mixed=mix,pi_n=sum(pure[0][-2:])/2,pi_m=max(sum(t[-2:]) for t in joint)/2)
    return dict(grid=desc(grid,sub,joint,mixes),continuous=desc(cont,fixed,both,cmix))
def configs(a,v):
    if a in ALG[:2]:
        x=([.025,.05,.075,.10,.15,.25] if v=='static' else [.05,.1,.15,.2,.25])
        y=([10,25,50,100,200,2.5,5] if v=='static' else [2,3,4,6,10,.5,1])
        return [(r,b/1e6,1.) for vals in (y[:5],y[5:]) for r in x for b in vals]
    x,y=([.00015,.0005,.001,.002,.004],[.01,.04,.12,.24]) if a=='reinforce' else ([.000075,.00015,.0003,.0006],[.06,.12,.24])
    return [(r,s,m) for m in (1.,.5,2.) for r in x for s in y]
def oldsize(a,v):
    return (30 if v=='static' else 25) if a in ALG[:2] else (20 if a=='reinforce' else 12)
def seeds(a,v,test=False):
    cnt=((128 if v=='static' else 32) if test else (64 if v=='static' else 16)) if a in ALG[:2] else (12 if test else 4)
    beg=9101 if test else 3101
    return list(range(beg,beg+cnt))
def refs(a,v):
    idx=ALG.index(a)
    return ([28,28,3,5][idx] if v=='static' else [12,12,3,5][idx],
            ([25,0,4,7] if v=='static' else [4,13,2,3])[idx])
def folder(job):
    stage,a,v,c,s=job
    return ROOT/stage/a/v/f'{c:03}'/str(s)
def jobs(a,v,stage='dev',cs=None):
    return [(stage,a,v,c,s) for c in (range(len(configs(a,v))) if cs is None else cs) for s in seeds(a,v,stage!='dev')]
def protocol():
    return dict(name='trade_credit_F005_v1',cost=1,quality=2.1,mu=MU,outside=0,fee=F,share=.2,gamma=G,prices=P,periods=BUDGET,plans=5,
        network=dict(hidden=[64,64],updates=2500,batch=3072,mappo=[96,32],reinforce=[12,256],clip=.15,critic_lr=.0005,gae=.95,epochs=3,minibatches=4,grad_clip=.7),
        selection='static: max stable & each gap <= 1% pi_n, max stable, min mean worst gain; repeated: max stable, min mean worst gain. Ties original, index.',
        cells={a+'-'+v:dict(params=configs(a,v),old=oldsize(a,v),refs=refs(a,v),dev=seeds(a,v),test=seeds(a,v,True)) for a in ALG for v in MODES})
if __name__=='__main__':
    import zipfile
    doc=protocol()
    archive=Path('output/AER-tuning-data.zip')
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            old=json.loads(z.read('results/protocol.json'))['groups']
            sel=json.loads(z.read('publication/selected.json'))
        for a in ALG:
            for v in MODES:
                k=a+'-'+v;cell=doc['cells'][k]
                np.testing.assert_allclose(old[k]['grid'],np.array(cell['params'])[:cell['old'],:2])
                assert list(refs(a,v))==[old[k]['baseline'],sel[a][v]['c']]
                assert cell['dev']==old[k]['seeds']['dev'] and cell['test']==old[k]['seeds']['test']
    assert sum(len(jobs(a,v)) for a in ALG for v in MODES)==7264
    result={k:theory(k=='open') for k in ('open','closed')}
    for name,obj in [('protocol',doc),('theory',result)]:
        file=ROOT/(name+'.json')
        if file.exists():assert read(file)==json.loads(json.dumps(obj,default=lambda x:x.tolist()))
        else:dump(file,obj)
    print(ROOT,result['open'])
