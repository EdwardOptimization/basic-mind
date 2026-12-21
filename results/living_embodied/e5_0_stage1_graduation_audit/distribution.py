"""Diagnostic breakdowns from the scored tables, checked from raw blocks by verify.py."""
from analyze import read,save,arms,tests
import numpy as np
from collections import Counter
def breakdown():
    import csv
    def load(name):
        with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
    per=load('per_seed');probes=load('probes');gain=load('gain')
    panels=[];failures=[];mix=[];returning=[];joint=[]
    for arm in arms:
        ll=[r for r in per if r['arm']==arm]
        for seed in range(3101,3133):
            joint.append(dict(arm=arm,seed=seed,count=sum(int(r['success']) for r in ll if r['seed']==str(seed) and r['test']!='aba')))
        for test in tests:
            x=[r for r in ll if r['test']==test]
            if test not in ['crawler']:
                for j in [1,2] if test=='aba' else [1]:
                    z=[r for r in x if r['fall']=='0']
                    returning.append(dict(arm=arm,test=test,repair=j,n=len(z),action_diff=sum(float(r[f'repair{j}_diff']) for r in z),
                        over200=sum(float(r[f'repair{j}_last_ms'])>200 for r in z)))
            if test=='aba':continue
            labels=Counter('fall' if float(r['floor'])<=0 else 'slow' if float(r['pure'])<40 else 'no_cap' if float(r['caps'])<1 else 'ok' for r in x)
            failures.append(dict(arm=arm,test=test,**{k:labels[k] for k in ['fall','slow','no_cap','ok']},
                                 zero_ok=sum(int(r['success']) for r in probes if r['arm']==arm and r['test']==test and r['branch']=='Z')))
            if test=='crawler':
                for m in [2,8,10,32,40]:
                    y=[r for r in x if float(r['mask'])==m]
                    mix.append(dict(arm=arm,mask=m,n=len(y),success=sum(int(r['success']) for r in y),falls=sum(int(r['fall']) for r in y)))
            if test=='gain':
                panels.append(dict(arm=arm,damaged=np.mean([float(r['sum_v'])/1.5 for r in gain if r['arm']==arm and r['branch']=='live' and 60<=int(r['start'])<300])))
    for label,r in [('joint',joint),('failure_modes',failures),('crawler_masks',mix),('returns',returning),('gain_full',panels)]:save(label,r)
if __name__=='__main__':breakdown()
