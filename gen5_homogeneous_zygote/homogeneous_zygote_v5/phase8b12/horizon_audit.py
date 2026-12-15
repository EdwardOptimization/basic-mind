"""Disclose exploratory pilot horizons, never candidates for the formal selection."""
from pathlib import Path
import json,sys,tempfile,hashlib
import numpy as np
from pin import OUT,sha,dump
from pedigree import hostlib
from evolve import trial,select
from protocol import lib_at,experiment
from mature import SITES,runoff_inputs,layout,reduce,winners,FIELDS
import stats

TRIED=(96,112,128)
base=OUT/'development.npz'
grid=OUT/'horizon_audit.npz'
report=OUT/'horizon_audit.json'

def rebuild(raw):
    with np.load(raw,allow_pickle=False) as v,np.load(base,allow_pickle=False) as f:
        for k in ['pop','totals']:assert np.array_equal(v[k][:112],f[k])
        a={k:v[k][112:] for k in ('pop','totals')}
        a['r128']=v['runoff']
        q={k:f[k][:96] for k in ('pop','totals')}
        with tempfile.TemporaryDirectory() as root:
            dna,worlds,rank=runoff_inputs(q)
            result=trial(hostlib(root),'cpu',dna,worlds).reshape(2,256,32,12)
            a['r96']=np.take_along_axis(result,rank[None,:,:,None],axis=2)
            lib=lib_at(root)
            for n in (96,128):
                q={k:v[k][:n] for k in ('pop','totals')}
                q['runoff']=a['r'+str(n)]
                for k,g in layout(q,{'solo':[0],'pvp':[0]}).items():
                    records=experiment(lib,g.ravel())
                    a[k+str(n)]=reduce({k:records})[k]
        with grid.open('xb') as fp:np.savez_compressed(fp,**a)

def audit(write=False):
    out={'calibration_only':True,'base_hash':sha(base),'extension_hash':sha(grid),'chosen':112,'lengths':{}}
    with np.load(grid,allow_pickle=False) as r,np.load(base,allow_pickle=False) as f:
        v={k:np.concatenate([f[k],r[k]]) for k in ('pop','totals')}
        assert v['pop'].shape[0]==128
        for i,site in enumerate(SITES):
            for g in range(111,127):
                for a in range(2):
                    p=select(v['pop'][g,i,a],v['totals'][g,i,a,:,0],g,site)
                    assert np.array_equal(p,v['pop'][g+1,i,a])
        for n in TRIED:
            q={k:v[k][:n] for k in ('pop','totals')}
            q['runoff']=f['runoff'] if n==112 else r['r'+str(n)]
            assert np.all(q['runoff'][...,0]==np.maximum(q['runoff'][...,10]-41000,0))
            gene=winners(q)[0]
            d=out['lengths'][str(n)]={'digest':hashlib.sha256(gene.tobytes()).hexdigest()}
            for j,k in enumerate(('solo','pvp')):
                z=f['panel_'+k][0] if n==112 else r[k+str(n)]
                assert len(z)==256 and np.all(z['R']==np.maximum(0,z['energy']-41000))
                h=z[z['alive']==1]
                def pair(what):
                    x=int(h['first_'+what].sum());return [x,int(h[what].sum())-x]
                d[k]={'R':float(z['R'].mean()),'survived':len(h),'hard':pair('hard'),'acid':pair('acid')}
                for i,(s,diff) in enumerate((('net_late_minus_early',stats.material(z)[2]*z['alive']),
                                             ('toxic_avoidance',(2*z['first_acid']-z['acid'])*z['alive']/384))):
                    name=k+'/'+s
                    d[k][s]=stats.paired(20*j+18+i,name,diff)
    if write:dump(report,out,True)
    assert json.loads(report.read_bytes())==out
    print('Development horizons and prior lineage checked',TRIED)
if __name__=='__main__':
    if '--write' in sys.argv:rebuild(sys.argv[-1])
    audit('--write' in sys.argv)
