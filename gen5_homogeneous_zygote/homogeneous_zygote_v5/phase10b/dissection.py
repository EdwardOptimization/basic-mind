"""Only temporary translations receive extra local interventions. No writes to the kernel."""
import numpy as np,subprocess as sp,tempfile,io
from pin import SRC,OUT,sys
from stats import encode
NAMES={0:'intact',9:'Silent',10:'hold_hidden_weights',11:'no_hidden_ligand',12:'no_hidden_load',13:'no_hidden_current'}
def dissect(tmp):
    d=tmp/'local_lesion';d.mkdir()
    code=(SRC/'kernel.hpp').read_text()
    for old,new in [
        ('shunt+=lo(256,b.activity*12)', 'bool incident=!c.na||!b.na;\n        if(!(incident&&cut==12))shunt+=lo(256,b.activity*12)'),
        ('contacts(e,x,r,c.s,z,ac,g,chem,1,cut);',
         'if(!(incident&&cut==13))contacts(e,x,r,c.s,z,ac,g,chem,1,incident&&cut==10?Fixed:incident&&cut==11?NoValue:cut);')]:
        assert code.count(old)==1
        code=code.replace(old,new)
    (d/'kernel.hpp').write_text(code)
    for k in ['match.hpp','dissection.cpp']:(d/k).write_bytes((SRC/k).read_bytes())
    sp.run(['g++','-I'+str(SRC),'-std=c++17','-O3','-march=native','-mprefer-vector-width=512','-fopenmp','dissection.cpp','-o','local'],cwd=d,check=True)
    data=sp.check_output([d/'local',OUT/'DNA_Tidal.bin'])
    z=np.genfromtxt(io.BytesIO(data),dtype=np.int64,names=True,delimiter=',')
    results=[]
    for m in [3,4,34]:
        all_m=z if m==34 else z[z['mode']==m]
        for cap in [16,64,256,1024]:
            ref=all_m[(all_m['cap']==cap)&(all_m['cut']==0)]
            for j in (NAMES if cap==256 else [0]):
                a=all_m[(all_m['cap']==cap)&(all_m['cut']==j)]
                assert np.array_equal(a['seed'],ref['seed'])
                diff=ref['R']-a['R']
                results.append(dict(mode=m,cap=cap,cut=NAMES[j],n=len(a),
                    **{k:float(a[k].mean()) for k in z.dtype.names[4:]},
                    rich_hit=int((a['first']<769).sum()),profitable=int((a['R']>0).sum()),
                    rich_fraction=float(a['rich_intake'].sum()/a['uptake'].sum()),
                    drop=float(diff.mean()),se=float(diff.std(ddof=1)/np.sqrt(len(a)))))
    return {'dissection.csv':data,'dissection.json':encode(results).encode()}
if __name__=='__main__':
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        for k,v in dissect(Path(d)).items():
            with (OUT/'score'/k).open('xb') as f:f.write(v)
