"""End-to-end pipeline. Same path + same sources can resume at model boundaries."""
from .design import *
from credit_phase2.train import lock,low
import subprocess,psutil,traceback

def select():
    selection={}
    for m,a,k in SCENES:
        entries=[]
        for c,params in enumerate(grid(m,a)):
            st=[];gn=[]
            for s in seeds('dev'):
                j=('dev',m,a,k,c,s);d=folder(j)
                r=read(d/'market.json');v=read(d/'deviation.json')
                assert r['job']==v['job']==list(j)
                st.append(r['stable']);gn.append(v['gain'])
            entries.append(dict(cell=c,params=params,stable=sum(st),gain=math.fsum(gn)/len(gn)))
        order=sorted(entries,key=lambda h:(-h['stable'],h['gain'],h['cell']!=fixed(m,a),h['cell']))
        selection[key(m,a,k)]=dict(winner=order[0]['cell'],reference=fixed(m,a),ranking=order)
    file=ROOT/'selection.json'
    if file.is_file():assert read(file)==json.loads(json.dumps(selection))
    else:dump(file,selection)
    return selection

def cmd(module,*args):
    return [sys.executable,'-B','-u','-m','memory_phase3.'+module,*map(str,args)]

def child(module,*args):
    folder=ROOT/'logs';folder.mkdir(exist_ok=True)
    with (folder/(module+'-'+str(args[0])+'.log')).open('ab') as f:
        return subprocess.Popen(cmd(module,*args),stdout=f,stderr=subprocess.STDOUT)
def finished(name):
    file=ROOT/(name+'.json')
    if not file.exists():return False
    r=read(file)
    if r.get('phase') in ('error','failed'):raise RuntimeError(str(r))
    if r.get('phase')=='complete':return r['done']==r['total']
    if not psutil.pid_exists(r['pid']):raise RuntimeError('Stopped worker '+name)
    return False

def supervise(stage,inflight=False):
    kids=[]
    if not inflight:
        kids.append(child('schedule',stage,144,144))
        time.sleep(3)
        kids.append(child('assess',stage,12))
    started=False
    for _ in range(50000):
        for task in kids:
            e=task.poll()
            if e is not None and e!=0:raise RuntimeError('Check logs: '+str(task.args))
        if not started and (ROOT/(stage+'-response.json')).is_file():
            kids.append(child('deviate',stage,11))
            started=True
        if started and all(finished(stage+'-'+name) for name in ['primary','response','market','deviation']):break
        time.sleep(6)
    else:raise RuntimeError('No final receipt')
    for k in kids:
        if k.wait():raise RuntimeError(str(k.args))

def run(handoff=False):
    low();register()
    if not handoff:
        subprocess.run(cmd('unit'),check=True)
        subprocess.run(cmd('memory'),check=True)
    log('controller-run',phase='screen')
    supervise('dev',handoff)
    select()
    log('controller-run',phase='holdout',total=len(jobs('test')))
    supervise('test')
    log('controller-run',phase='complete',done=len(jobs('test'))+2560)
if __name__=='__main__':
    with lock('controller'):
        try:run('--handoff' in sys.argv)
        except Exception as err:log('controller-run',phase='error',error=repr(err));raise
