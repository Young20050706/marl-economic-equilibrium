"""A post-ranking check for spurious cycles due to a one-off switch of roles."""
from .design import *
from .results import PUB,csv_out
from numba import njit
@njit(cache=True)
def strict(c):
    # One extra requirement: a *single* phase-locked template fits >=99% of all observations.
    n,t=c.shape;out=np.zeros((n,5),np.int32)
    for i in range(n):
        freq=np.zeros(4,np.int32);swaps=0
        for j in range(t):
            x=c[i,j];freq[x]+=1
            if j and x in (1,2) and c[i,j-1] in (1,2) and x!=c[i,j-1]:swaps+=1
        if max(freq)>=.95*t or swaps>=.95*(t-1):continue
        for lag in range(2,33):
            miss=0
            for j in range(t-lag):
                if c[i,j]!=c[i,j+lag]:miss+=1
                if miss>.01*(t-lag):break
            if miss>.01*(t-lag):continue
            if out[i,0]==0:out[i,0]=lag
            counts=np.zeros((lag,4),np.int32)
            for j in range(t):counts[j%lag,c[i,j]]+=1
            fit=0;mask=np.zeros(4,np.int32);seq=np.empty(lag,np.int32)
            for j in range(lag):
                v=np.argmax(counts[j]);mask[v]+=1;fit+=counts[j,v];seq[j]=v
            if fit<.99*t or max(mask)==lag:continue
            out[i,1]=lag
            if mask[1]+mask[2]==lag:
                if mask[1]!=mask[2]:out[i,2]=1
                elif lag in (4,8):
                    for shift in range(lag):
                        yes=True
                        for j in range(lag):
                            if seq[(j+shift)%lag]!=(1+int(j>=lag//2)):yes=False
                        if yes:out[i,2]=lag
            elif lag==2 and mask[3]==1 and mask[1]+mask[2]==1:out[i,3]=1
            elif lag==2 and mask[0]==1 and mask[1]+mask[2]==1:out[i,4]=1
            break
    return out
def report():
    c=np.array([[int(v) for v in (pattern*512)[:512]] for pattern in ['1122','11112222','1112','12','13','02']]+[[1]*256+[2]*256],np.int8)
    q=strict(c)
    assert list(q[:3,2])==[4,8,1] and q[4,3]==1 and q[5,4]==1 and q[6,0]>0 and q[6,1]==0
    rows=[]
    for j in jobs('test'):
        _,m,a,k,cell,s=j
        if m!='credit':continue
        path=folder(j);r=read(path/'market.json')
        with np.load(path/'sample.npz') as z:c=z['codes']
        h=strict(c)
        assert abs((h[:,0]>0).mean()-r['periodic'])<1e-12
        rows.append(dict(algorithm=a,memory=NAMES[k],cell=cell,seed=s,preliminary=int((h[:,0]>0).sum()),
            strict=int((h[:,1]>0).sum()),pair2=int((h[:,2]==4).sum()),pair4=int((h[:,2]==8).sum()),
            uneven=int((h[:,2]==1).sum()),one_both=int(h[:,3].sum()),one_none=int(h[:,4].sum()),
            first16=''.join('0BAX'[v] for v in c[0,:16])))
    csv_out('pattern_audit',rows)
    print(len(rows),'seed/configurations')
    for role in ['reference','winner']:
        ch=read(ROOT/'selection.json')
        for a in ALG:
            for k in MEM:
                c=ch[key('credit',a,k)][role]
                sel=[r for r in rows if r['memory']==NAMES[k] and r['algorithm']==a and r['cell']==c]
                assert len(sel)==12
                print(role,a,k,*[sum(r[metric] for r in sel) for metric in ('preliminary','strict','pair2','pair4','uneven','one_both','one_none')])
    print('examples',[(r['seed'],r['memory'],r['cell'],r['first16'],r['one_both'],r['one_none']) for r in rows if r['strict']>=50][:16])
if __name__=='__main__':report()
