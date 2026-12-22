"""Descriptive diagnostics only. No additional tests or new simulation."""
import runtime
import analysis as an
from pathlib import Path
import numpy as np

def diagnostics(verify=False):
    an.check('frozen','champion','stage2')
    P=np.load('raw/blind.npz')['probe']
    lib=np.load('raw/demos_test.npz')['s_other']
    x,up,y=an.probe_data(P,lib)
    norm=lambda x:np.linalg.norm(x,axis=-1)
    shape=(12,32,5,8,10)
    upright=up.reshape(shape).all(-1)
    den=norm(x)*norm(y)
    active=(norm(y)>.15).reshape(12,32,1,8,10)
    cos=np.divide((x*y).sum(-1),den,where=den!=0,out=np.zeros_like(den)).reshape(shape)
    co=(cos*active).sum(-1)/active.sum(-1)
    raw=norm(x-y).reshape(shape).mean(-1)
    rel=norm(x/an.rms_scale(x)-y/an.rms_scale(y)).reshape(shape).mean(-1)
    rows=[]
    for h,(i,j) in enumerate([(8,9),(0,3),(10,11)]):
        both=upright[i]&upright[j]
        for k in (i,j):
            for name,sel in [('all',np.ones_like(both)),('both_upright',both)]:
                ok=(co[k]>=.5)&upright[k]
                yk=norm(y[k]).reshape(32,1,8,10)
                xk=norm(x[k]).reshape(32,5,8,10)
                rows.append(dict(scale=an.scales[k],group=an.arms[k],subset=name,clips=int(sel.sum()),
                    upright=upright[k][sel].mean(),cos=co[k][sel].mean(),err=raw[k][sel].mean(),
                    raw_pass=(ok&(raw[k]<=.85))[sel].mean(),relative_pass=(ok&(rel[k]<=.75))[sel].mean(),
                    mean_self_norm=xk[sel].mean(),mean_teacher_norm=np.broadcast_to(yk,xk.shape)[sel].mean(),
                    capped_teacher_seconds=int((norm((lib.astype('d')*an.scales[k]/[.2,.2,.8]).reshape(80,50,3).mean(1))>3).sum()),
                    active_teacher_seconds=int(active[k,0].sum())))
    an.write('scale_diagnostics',rows,verify)
if __name__=='__main__':diagnostics()
