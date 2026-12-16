"""Descriptive breakdown only. No additional simulations or model selection."""
import json
from benchmark import SCORE,plans,unpack
from stats import factors,FACTOR,ratio,telemetry,halves,angles,alignment,efficiency
from pedigree import csvtext
import numpy as np
def partition(a):
    out={}
    rotation,reflection=angles(a)
    for k,m in [('near_direct',(rotation*6<65536)&~reflection),('rotation_60plus',rotation*6>=65536),
                ('reflected',reflection),('both',(rotation*6>=65536)&reflection),('all',rotation>=0)]:
        b=a[m]
        out[k]=dict(worlds=len(b),profit_count=int((b['R']>0).sum()),R_total=int(b['R'].sum()),R=float(b['R'].mean()),
            angle_curve=[float(alignment(b,j).mean()/1e6) for j in range(4)],
            earned=int(b['hard'].sum()),acids=int(b['acid'].sum()),core_loss=int(b['crushed'].sum()),
            exposed=int(b['encounters'].sum()),survived=int(b['alive'].sum()),
            net_vs_birth_mean=float((b['energy']-41000).mean()))
    return out
def summary(y):
    partial={k:partition(b) for k,b in zip(FACTOR,factors(y))}
    partial['pvp']=partition(y['pvp.0'])
    arr=[];chain=[];effects={}; contrasts=[]
    for w in ('W3','W4'):
        a=y[w]
        for i,q in enumerate(a[0]):
            k=(1,4,16,64,256,1024)[i]
            good=q['R']>0
            for name,z in [('all',q),('positive',q[good]),('nonpositive',q[~good])]:
                if len(z):
                    arr.append(dict(reef=w,cap=k,subset=name,**telemetry(z),
                      max_scalar_x=float(z['scalars_live'].max()/80),max_byte_x=float(z['bytes_live'].max()/80),
                      count_scalar100=int((z['scalars_live']>=8000).sum()),
                      peak_hidden_total=int(z['internal'].sum()),peak_two_plus_total=int(z['two_plus'].sum())))
            if i>=3:
                v=a[0,i-1];mask=q['peak']>(16,64,256)[i-3]
                b=dict(mode=w,to=k,affected=int(mask.sum()),stayed=int((~mask).sum()))
                for field in ('hard','acid','crushed','soft','steps','rent','hurt','energy','R'):
                    d=q[field]-v[field]
                    b[field+'_net']=int(d.sum());b[field+'_changes']=int((d!=0).sum())
                b.update(win=int((q['R']>v['R']).sum()),loss=int((q['R']<v['R']).sum()),
                         efficiency_delta=float((efficiency(q)-efficiency(v)).mean()),
                         twohop_count=int(q['two_plus'].sum()),disconnected=int(q['naive_hidden'].sum()))
                chain.append(b)
    for panel in ('solo','pvp'):
        base=y[panel+'.0']
        q=y[panel+'.14'];a=base[:len(q)]
        cuts=['.6','.14','.15','.24','.17','.16','.23','.25']
        for key in cuts:
            z=y[panel+key];m=base[:len(z)]
            contrasts.append(dict(panel=panel,arm=key[1:],n=len(z),delta_R=float((m['R']-z['R']).mean()),
                gain=int((m['R']>z['R']).sum()),loss=int((m['R']<z['R']).sum()),
                same_head=int(((m['head_lo']==z['head_lo'])&(m['head_hi']==z['head_hi'])).sum()),
                favorable=int((m['R']>0).sum()),against=int((z['R']>0).sum()),
                alignment_base=float(alignment(m,1).mean()/1e6),alignment_cut=float(alignment(z,1).mean()/1e6)))
        effects[panel]=dict(learn_ratio=None,normalization="LearnRef is development only. No paired holdout ratio.",
          forced_rotation_90=telemetry(base[angles(base)[0]>=16384]),
          delayed_off=telemetry(q),intact_paired=telemetry(a),early=halves(base))
    return {'wiring.json':json.dumps(partial,indent=2,sort_keys=True)+'\n','causal.json':json.dumps(effects,indent=2,sort_keys=True)+'\n',
            'paired.csv':csvtext(contrasts),'realized.csv':csvtext(arr),'capacity_balance.csv':csvtext(chain)}
if __name__=='__main__':
    for k,v in summary(unpack(plans(),(SCORE/'outcomes.bin').read_bytes())).items():
        with (SCORE/k).open('x') as f:f.write(v)
