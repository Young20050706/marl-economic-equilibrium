"""Local supervisor. Resume via the same command, with immutable data and sources."""
import os,sys,subprocess,time,psutil,argparse
from .game import *
from .train import lock,heartbeat,low
def call(args):
    return [sys.executable,'-B','-u','-m','credit_phase2.'+args[0],*args[1:]]
def run(*args):
    subprocess.run(call(args),check=True)
def pair_tasks(stage):
    children=[]
    for kind,n,m in [('table',12,3),('neural',64,11)]:
        children.append(subprocess.Popen(call(['train',kind,stage,str(n)])))
    time.sleep(5)
    for kind,n in [('table',3),('neural',11)]:
        children.append(subprocess.Popen(call(['evaluate',kind,stage,str(n)])))
    codes=[p.wait() for p in children]
    if any(codes):raise ChildProcessError(str(codes))
def wait_for_dev():
    names=['table-dev','neural-dev','eval-neural-dev','eval-table-dev']
    while True:
        reports=[read(ROOT/(k+'.json')) for k in names]
        for r in reports:
            if r['phase']=='error' or (r['phase']!='complete' and not psutil.pid_exists(r['pid'])):raise RuntimeError(str(r))
        if all(r['phase']=='complete' and r['complete']==r['total'] for r in reports):return
        time.sleep(5)
def pipeline(handoff):
    low()
    if not handoff:
        run('game')
        run('supports')
        pair_tasks('dev')
        run('checks')
    wait_for_dev()
    assert read(ROOT/'unit_checks.json')['gpu_graph_comparisons']==8
    heartbeat('pipeline',phase='rank')
    run('evaluate','rank')
    heartbeat('pipeline',phase='holdout')
    pair_tasks('test')
    heartbeat('pipeline',phase='audit')
    run('summarize')
    run('case_study')
    heartbeat('pipeline',phase='complete')
if __name__=='__main__':
    with lock('pipeline'):
        try:
            heartbeat('pipeline',phase='dev')
            pipeline('--handoff' in sys.argv)
        except Exception as exc:
            heartbeat('pipeline',phase='error',error=repr(exc));raise
