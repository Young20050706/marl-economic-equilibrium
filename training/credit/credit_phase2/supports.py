"""Additional full symmetric-support check. Does not participate in ranking."""
from itertools import combinations
from scipy.optimize import linprog
from .game import *
def enumerate_symmetric():
    p,d,A=matrix(True)
    # Iterated removal of actions that cannot be best against any feasible rival mix.
    keep=np.arange(30);rounds=[keep.tolist()]
    while True:
        good=[]
        for j in keep:
            lp=linprog(np.zeros(len(keep)),A_ub=A[:,keep]-A[j,keep],b_ub=np.zeros(len(p)),A_eq=np.ones((1,len(keep))),b_eq=[1],method='highs')
            assert lp.status in [0,2]
            if lp.success:good.append(j)
        if list(keep)==good:break
        keep=np.array(good)
        rounds.append(keep.tolist())
    found=[];count=0
    for n in range(1,len(keep)+1):
        for s in combinations(keep,n):
            s=np.array(s);count+=1
            M=A[s][:,s]
            # Positive support mass, equal profits on support, no outside deviation.
            C=np.vstack([np.ones(n),M[1:]-M[0]]);b=np.eye(n)[0]
            eq=linprog(np.r_[np.zeros(n),-1.],A_ub=np.vstack((np.column_stack([A[:,s]-M[0],np.zeros(30)]),np.column_stack([-np.eye(n),np.ones(n)]))),
                       b_ub=np.zeros(30+n),A_eq=np.column_stack((C,np.zeros(n))),b_eq=b,method='highs')
            assert eq.status in [0,2]
            if not eq.success or eq.x[-1]<1.e-9:continue
            assert np.linalg.matrix_rank(C)==n
            w=np.linalg.solve(C,b)
            gap=float(np.max(A[:,s]@w)-(M@w).min())
            assert w.min()>0 and gap<1e-10
            found.append(dict(actions=s,prices=p[s],terms=d[s],weights=w,probability=d[s]@w,pay=M[0]@w,gap=gap))
    assert len(found)==3
    dump(ROOT/'all_supports.json',dict(rounds=rounds,nonempty_subsets=count,solutions=found))
    return found
if __name__=='__main__':
    for x in enumerate_symmetric():print(x)
