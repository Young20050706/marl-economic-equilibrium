"""Independent payoff, optimizer, frozen-policy, and dynamic-program checks."""
import itertools,math
from .game import *
from . import table,policy,replay,response
from scipy.special import ndtr
def assert_tables():
    max_err=0.
    for cr in [False,True]:
        k=1+int(cr);p,d,R=matrix(cr)
        for i,j in itertools.product(range(len(p)),repeat=2):
            x=p[i];y=p[j]
            q=.8/(1+math.exp((x-2.1)/MU)+math.exp((x-y)/MU))
            h=.2*d[i]/(1+math.exp((x-2.1)/MU)+d[j]*math.exp((x-y)/MU))
            reference=(x-1)*q+(.95*x-1)*h-.05*d[i]
            max_err=max(max_err,abs(R[i,j]-reference))
        n=len(R)
        assert n==15*k
        for a in ALG[:2]:
            job=('dev' if cr else 'closed',a,'repeated',4,3101)
            z=table.train(job,100000)
            pp=z['policy'];states=np.arange(n*n)
            reward=R[pp[0],pp[1]]
            trans=n*pp[0]+pp[1]
            val=np.zeros(n*n)
            for _ in range(560):val=reward+G*val[trans]
            for i in range(2):
                own=pp[i];other=pp[1-i]
                for mode in range(3):
                    incumbent,opt,act=table.dynamic(pp,R,i,mode)
                    if i==0:np.testing.assert_allclose(incumbent,val,atol=1.e-10)
                    actions=np.arange(n)[:,None]
                    allowed=np.ones((n,n*n),bool)
                    if mode==0:allowed=actions%k==own%k
                    if mode==1:allowed=actions//k==own//k
                    nxt=n*actions+other if i==0 else n*other+actions
                    gain=np.where(allowed,R[:,other],-np.inf)
                    one=gain+G*opt[nxt]
                    assert np.max(abs(one.max(0)-opt))<2.e-10
                    assert np.max(abs(one[act,states]-opt))<2.e-10
                    assert (opt-incumbent).min()>-1.e-10
    assert max_err<1e-13
    # Synthetic paths covering role persistence, rotation, three cycles, both and none.
    codes=np.array([[1,1+t%2,[1,2,3][t%3],3,0] for t in range(512)],dtype=np.int8)
    x=replay.classify(codes)
    np.testing.assert_array_equal(x[:3,6:9],np.eye(3));assert not x[3:,6:9].any()
    assert x[0,3]==1 and x[0,5]==512 and x[1,0]==1
    return max_err

def naive(a,v,cr):
    job=('dev' if cr else 'closed',a,v,0,3101)
    full=table.train(job,10000)
    pay=matrix(cr)[-1];n=len(pay)
    gamma=G if v=='repeated' else 0.
    size=1 if not gamma else n*n
    q=np.tile(pay.mean(1)/(1-gamma),(2,size,1))
    stream=np.random.SeedSequence([3101,20261211]).generate_state(4,dtype=np.uint64)
    s=int(np.random.default_rng(np.random.SeedSequence([3101,17])).integers(size))
    lr,rate,_=configs(a,v)[0]
    visits=[[],[]];model=[{},{}]
    for t in range(10000):
        choices=[int(n*table.uniform(stream,i)) if table.uniform(stream,i)<np.exp(-rate*t) else q[i,s].argmax() for i in range(2)]
        y=choices[0]*n+choices[1] if gamma else 0
        for i in range(2):
            act=choices[i];key=(s,act)
            if key not in model[i]:visits[i].append(key)
            model[i][key]=(pay[act,choices[1-i]],y)
            for j in range(6 if a=='dyna' else 1):
                k=key if j==0 else visits[i][int(table.uniform(stream,i+2)*len(visits[i]))]
                u,z=model[i][k];r,h=k
                q[i,r,h]+=lr*(u+gamma*q[i,z].max()-q[i,r,h])
        s=y
    np.testing.assert_allclose(q,full['q'],atol=1.e-11);assert s==full['last']
    np.testing.assert_array_equal(q.argmax(2),full['policy'])
def neural():
    from .neural import Batch,torch,runbatch
    s=policy.probe(5,True);rng=np.random.default_rng(44)
    noise=rng.random((len(s),2,2));noise[:,:,0]=rng.standard_normal((len(s),2))
    worst=0.
    for a,v,cr in itertools.product(ALG[2:],MODES,(False,True)):
        j=('dev' if cr else 'closed',a,v,1,3101)
        blocks=[j,(*j[:3],3,3102)]
        x=Batch(blocks,'cpu')
        initial=x.actor_eval(x.null)
        if cr:assert initial[2].abs().max().item()==0
        z=x.execute(5)[0]
        pol=policy.Frozen(z)
        st=s[:,:x.dim].copy();st[:,:2]=(st[:,:2]-1.4)/.7
        ten=lambda a:torch.tensor(a).float()[None].expand(2,-1,-1)
        with torch.no_grad():
            act=x.sample(x.null if x.static else ten(st),ten(noise.reshape(len(s),4)).reshape(2,len(s),2,2))
            p=act[0].numpy();p[:,:2]=1.4+.7*p[:,:2]
        err=np.max(abs(p-pol.act(s,noise)[:,:x.dim]))
        assert err<2e-6
        worst=max(err,worst)
        eager=runbatch(blocks,8,False);graph=runbatch(blocks,8,True)
        for u,b in zip(eager,graph):
            for k in u:
                if k.startswith('w'):np.testing.assert_allclose(u[k],b[k],atol=1e-6,rtol=1.e-5)
        if cr:
            single=runbatch([j],8,True)[0]
            for k in single:
                if k.startswith('w'):np.testing.assert_allclose(eager[0][k],single[k],atol=2.e-5,rtol=2e-4)
        if not cr and v=='repeated':
            out,paths=replay.continuous(graph[0],False)
            assert out['one']==out['both']==0 and out['sales']<=.8
            assert len(out['responses'])==4
    return worst
def analytic():
    # A constant policy gives a repeated response equal to the static response.
    path=ROOT/'smoke'/'reinforce-repeated-3101.npz'
    if not path.exists():path=folder(('dev','reinforce','repeated',0,3101))/'model.npz'
    z=dict(np.load(path))
    z['w0']*=0
    pol=policy.Frozen(z)
    c=response.solve(pol,0,33)
    z['job'][2]='static'
    s=policy.static(z,False,True,read(ROOT/'theory.json')['open']['continuous'])['firms'][0]
    dev=abs(c[2][1].mean()-s['gain'])
    assert dev<5e-6 and np.ptp(c[2][1])<1e-10
    assert abs(c[0][1].mean()-s['price_gain'])<5.e-6
    assert abs(c[1][1].mean()-s['credit_gain'])<1.e-5
    return dev
if __name__=='__main__':
    result=dict(max_stage_error=assert_tables())
    print(result)
    for args in itertools.product(ALG[:2],MODES,[True,False]):naive(*args)
    result.update(direct_rebuilds=8,constant_policy_gap=analytic())
    print(result)
    result.update(max_actor_error=neural(),gpu_graph_comparisons=8)
    print(result)
    dump(ROOT/'unit_checks.json',result)
