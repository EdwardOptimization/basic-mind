"""Post-lock engineering diagnostics. Only development seeds, no training or inference.
Use scratch translation units. Never edit the locked code or access the sealed panels.
"""
import json, subprocess, tempfile, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pin import OUT,SRC,sha,dump
from panels import evaluate,tasks
import numpy as np
import sys

def build(tmp,variant):
    d=tmp/variant
    d.mkdir()
    for member in ('trial.cpp','candidate.cpp','world2d.hpp','kernel.hpp','base.hpp','poisson.inc','probes.hpp','match.hpp'):
        shutil.copyfile(SRC/member,d/member)
    variant_path=d/'world2d.hpp'
    s=variant_path.read_text()
    assert s.count('-BOX+RAD')==2
    if variant=='span':
        s=s.replace('-BOX+RAD','-s.span+RAD')
        assert s.count('-s.span+RAD')==2
    variant_path.write_text(s)
    if variant=='silent':
        # Block only outgoing chemical and electrical signalling of cells without
        # receptors or motor plates. Leave construction, energy and sensory cells intact.
        p=d/'kernel.hpp';v=p.read_text()
        q='const Cell& b=p.z[e.src];'
        assert v.count(q)==1
        v=v.replace(q,q+'if(!b.na&&!b.no)continue;')
        q='Cell& d=p.z[c.in[j].src];'
        assert v.count(q)==2
        v=v.replace(q,q+'if((!d.na&&!d.no)||(!c.na&&!c.no))continue;')
        p.write_text(v)
    cmd=['g++','-std=c++17','-O3','-march=native','-fopenmp']
    subprocess.run(cmd+['-fPIC','-shared','-Wl,-Bsymbolic','trial.cpp','-o','check.so'],cwd=d,check=True)
    if variant=='span':
        subprocess.run(cmd+['candidate.cpp','-o','rig'],cwd=d,check=True)
    return d/'check.so'

def replay(tmp):
    assert not json.loads((OUT/'score/graduation.json').read_text())['external_authorized']
    g=np.fromfile(OUT/'DNA_E9_C9.bin','u1')
    variants=('original','span','silent')
    with ThreadPoolExecutor(3) as x:
        paths=dict(zip(variants,x.map(lambda k:build(tmp,k),variants)))
    out=dict(post_hoc=True,selection=False,holm=False,main_sha256=sha(OUT/'DNA_E9_C9.bin'),
             addresses=[2018650000,2018660000,2018670000,2018680000],wall={},internal=[])
    for i,lab in enumerate(('desert','orbit')):
        a=tasks(g,out['addresses'][i],256,[0],caps=(16 if i else 1024,),orbit=i)
        q,z=[evaluate(paths[v],a).ravel() for v in ('original','span')]
        def extract(x):
            return dict(N768=x['cell_ticks'].mean()/768,survivors=int(x['alive'].sum()),tracking=x['tracking'].mean()/576/1024)
        out['wall'][lab]=dict(n=len(q),changed=int((q!=z).sum()),frozen=extract(q),symmetric=extract(z))
    fixture=np.frombuffer(subprocess.check_output([tmp/'span'/'rig','2014720000','256','1024','0','0','0']),'i4').reshape(-1,25)
    with np.load(OUT/'development/organism.npz',allow_pickle=False) as f:
        plain=f['barren']
        out['wall']['original_fixture']=dict(n=len(plain),changed_ledgers=int(np.any(plain!=fixture,axis=1).sum()),
           N768=fixture[:,12].mean()/768,survival=fixture[:,5].mean())
    for w in (3,4):
        a=tasks(g,out['addresses'][w-1],64,[w],caps=(16,64,256,1024))
        full,off=[evaluate(paths[v],a)[0] for v in ('original','silent')]
        for c,x,y in zip([16,64,256,1024],full,off):
            out['internal'].append(dict(mode=w,n=len(x),cap=c,changed=int((x!=y).sum()),
                full=x['R'].mean(),silenced=y['R'].mean(),delta=(x['R']-y['R']).mean(),
                wins=int((x['R']>y['R']).sum()),losses=int((x['R']<y['R']).sum()),
                intact=x['hard'].mean(),silent_intact=y['hard'].mean(),
                full_N=x['cell_ticks'].mean()/768,silent_N=y['cell_ticks'].mean()/768))
    return out
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        out=replay(Path(tmp))
    f=OUT/'development/sensitivity.json'
    if sys.argv[1:]==['--record']:dump(f,out,True)
    else:assert json.loads(f.read_text())==out
    print(json.dumps(out,indent=2))
