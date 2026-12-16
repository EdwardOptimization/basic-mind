"""Secondary decomposition of the sealed 2D stream. No new simulators, fits or tests."""
import json
from benchmark import SCORE,plans,unpack
from stats import factors,FACTOR,ratio,telemetry,halves
from pedigree import csvtext
import numpy as np
def partition(a):
    out={}
    eye=a['visual']
    ok=np.where(eye&4,eye,(-eye)&3)==a['axis']
    for k,m in [('aligned',ok),('other',~ok)]:
        b=a[m]
        out[k]=dict(worlds=int(m.sum()),profit_count=int((b['R']>0).sum()),R_total=int(b['R'].sum()),R=float(b['R'].mean()),
         lives_with_nonzero_contact_weights_at_end=int((b['delta_updates']>0).sum()),earned=int(b['hard'].sum()),acids=int(b['acid'].sum()),
         core_loss=int(b['crushed'].sum()),exposed=int(b['encounters'].sum()),survived=int(b['alive'].sum()))
    return out
def summary(y):
    aligned={k:partition(b) for k,b in zip(FACTOR,factors(y))}
    aligned['pvp']=partition(y['pvp.0'])
    arr=[];chain=[];effects={}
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
                b.update(win=int((q['R']>v['R']).sum()),loss=int((q['R']<v['R']).sum()))
                chain.append(b)
    for panel in ('solo','pvp'):
        q=y[panel+'.0'][:512]
        x=y[panel+'.14']
        effects[panel]={'base_512':telemetry(q),'tied_512':telemetry(x),
          'profitable_overall':int((y[panel+'.0']['R']>0).sum()),
          'identical_history':int(((q['head_lo']==x['head_lo'])&(q['head_hi']==x['head_hi'])).sum()),
          'changed_R':int((q['R']!=x['R']).sum()),'exact_best_possible_p_zero_control':2.**(-int((q['R']>0).sum()))}
    return {'wiring.json':json.dumps(aligned,indent=2,sort_keys=True)+'\n','paired_power.json':json.dumps(effects,indent=2,sort_keys=True)+'\n',
            'realized.csv':csvtext(arr),'capacity_balance.csv':csvtext(chain)}
if __name__=='__main__':
    for k,v in summary(unpack(plans(),(SCORE/'outcomes.bin').read_bytes())).items():
        with (SCORE/k).open('x') as f:f.write(v)
