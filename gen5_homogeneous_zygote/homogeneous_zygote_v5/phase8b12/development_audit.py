"""Sensitivity of the *development* winner on its own paired development jobs.
These descriptive interventions are excluded from formal evaluation and selection.
The trial code is instrumented only in a temporary directory, after selection lock.
"""
from pathlib import Path
import ctypes as ct, json, tempfile,sys
import numpy as np
from pin import SRC,OUT,sha,dump
import protocol as pr
import mature
PANEL=['solo','pvp']
CONDITIONS=['locked','no_detachment','old_position_exclusion','longer_recovery',
            'old_wear','K2700','positive_divisor140','plasticity_off']
EXTRA=['near_early','near_late','supply_early','supply_late','exposed_early','exposed_late']
def generate():
    with np.load(OUT/'development.npz',allow_pickle=False) as f:
        jobs=mature.layout(f,{k:[0] for k in PANEL})
    original=np.concatenate([jobs[k].ravel() for k in PANEL])
    assert original['seed'].min()==mature.FIRST and original['seed'].max()==mature.FIRST+1255
    assert original['seed'].max()<1030000000
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for file in ('kernel.hpp','base.hpp','match.hpp','world2d.hpp','probes.hpp','baseline.hpp','trial.cpp'):
            s=(SRC/file).read_text()
            def change(a,b,n=1):
                nonlocal s
                assert s.count(a)==n,(file,a)
                s=s.replace(a,b)
            if file=='base.hpp':
                change('namespace tide {','namespace tide {\ninline int experiment_arm;')
            if file=='world2d.hpp':
                change('if(clear(s,v,m.r,j))','if((experiment_arm!=2||norm2(v-m.p)>sq(720)) && clear(s,v,m.r,j))')
                change('if(m.kind!=SOFT && (mix','if(experiment_arm!=1 && m.kind!=SOFT && (mix')
                change('T+1:1+roll(rng)%32','T+1:(experiment_arm==3?24:1)+roll(rng)%32')
                change('lo(173,pos(compress-184))','experiment_arm==4?lo(140,pos(compress-144)):lo(173,pos(compress-184))')
                change('m.wear<1480','m.wear<(experiment_arm==4?1818:1480)')
                change('m.wear<150','m.wear<(experiment_arm==4?360:150)',2)
            if file=='kernel.hpp':
                change('sq(950)','sq(experiment_arm==5?2700:950)')
                change('pos(pulse_weight)/78','pos(pulse_weight)/(experiment_arm==6?140:78)')
            if file=='trial.cpp':
                change('using namespace tide;', '''using namespace tide;
static int counter[512][6];
extern "C" void audit_init(int which,void *out) {
    if(which<0)memcpy(out,counter,sizeof(counter));
    else {experiment_arm=which;memset(counter,0,sizeof(counter));}
}''')
                change('int prev=a.cracks,old=a.e;', '''int prev=a.cracks,old=a.e;
if(old){
  int *y=counter[(job.n>1)*256+job.seed%1000];
  int z=int(t>=T/2), dist=BOX*2,n=0;
  for(int k=0;k<s.count;k++)if(s.m[k].kind==SHELL&&!s.m[k].rest){
    ++n;dist=lo(dist,norm(s.m[k].p-a.p));
  }
  y[z]+=n?dist:0;y[2+z]+=n;y[4+z]+=n>0;
}''')
            (root/file).write_text(s)
        save=pr.SRC
        try:
            pr.SRC=root;lib=pr.lib_at(td)
        finally:pr.SRC=save
        lib.audit_init.restype=None
        for a,arm in enumerate(CONDITIONS):
            trial=original.copy()
            if arm=='plasticity_off':trial['test']=7
            extra=np.zeros((512,6),'i4')
            lib.audit_init(a,None)
            reports=pr.experiment(lib,trial,16)
            lib.audit_init(-1,pr.ptr(extra))
            rec=np.zeros(512,[(k,'i8') for k in mature.FIELDS+EXTRA])
            for k in mature.FIELDS:rec[k]=reports[k]
            for i,k in enumerate(EXTRA):rec[k]=extra[:,i]
            rows.append(rec.reshape(2,256))
    return np.stack(rows)
def audit(write=False,repeat=False):
    a=OUT/'development_sensitivity.npy';b=OUT/'development_sensitivity.json'
    if write or repeat:
        v=generate()
        if write:
            with a.open('xb') as f:np.save(f,v,allow_pickle=False)
        assert v.tobytes()==np.load(a,allow_pickle=False).tobytes()
    z=np.load(a,allow_pickle=False)
    assert z.shape==(len(CONDITIONS),2,256)
    with np.load(OUT/'development.npz',allow_pickle=False) as d:
        for j,k in enumerate(PANEL):
            for arm,row in [(0,0),(-1,7)]:
                for f in mature.FIELDS:
                    assert np.array_equal(z[arm,j][f],d['panel_'+k][row][f]),(k,f)
    assert np.array_equal(z['R'],np.maximum(0,z['energy']-41000))
    data={'purpose':'development only, after protocol lock, no ranking','first':mature.FIRST,
          'sha256':sha(a),'results':{}}
    for g,rows in zip(CONDITIONS,z,strict=True):
        entry=data['results'][g]={}
        for p,q in zip(PANEL,rows,strict=True):
            s=q[q['alive']>0]
            def pair(name):
                n=int(s['first_'+name].sum())
                return [n,int(s[name].sum())-n]
            h=pair('hard');a0=pair('acid')
            entry[p]=dict(n=len(q),survivors=len(s),R=float(q['R'].mean()),
                survivor_hard=h,survivor_acid=a0,net=(h[1]-h[0]+a0[0]-a0[1])*12000/(384*len(q)),
                nearest=[float(s['near_'+k].sum()/s['exposed_'+k].sum()) if s['exposed_'+k].sum() else None for k in ('early','late')],
                stock=[float(s['supply_'+k].mean()/384) if len(s) else None for k in ('early','late')])
    if write:dump(b,data,True)
    assert json.loads(b.read_bytes())==data
    print('Matched development sensitivity rows',z.size)
if __name__=='__main__':audit('--write' in sys.argv,True)
