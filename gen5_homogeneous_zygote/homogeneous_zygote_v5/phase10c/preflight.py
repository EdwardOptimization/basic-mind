"""Whole-life confirmation, not a source of DNA for selection."""
from pin import *
from inference import test,holm
import numpy as np, io
def inspect(b):
    a=np.genfromtxt(io.BytesIO(b),delimiter=',',names=True,dtype=np.int64)
    assert len(a)==6272
    t=a[a['mode']==0]
    assert np.array_equal(t['seed'],1850000000+np.arange(128)) and np.all(t['cap']==1024)
    f=dict(arid=dict(N768=float(t['ticks'].mean()/768),survival=float(t['live'].mean()),n=len(t)),panels={},tests=[])
    z=a[a['mode']>0].reshape(-1,8)
    assert np.all(z['cap']==[8,16,64,256,64,256,64,256]) and np.all(z['cut']==[0,0,0,0,9,9,2,2])
    assert np.all(z['seed']==z['seed'][:,0,None]) and np.all(z['mode']==z['mode'][:,0,None])
    for m in [3,4,34]:
        r=z if m==34 else z[z['mode'][:,0]==m]
        if m!=34:assert np.array_equal(r['seed'][:,0],1850000000+m*100000+np.arange(384))
        p={'R':r['R'].mean(axis=0).tolist(),'n':len(r),'N768':(r['ticks'].mean(0)[:4]/768).tolist()}
        for j in [2,3]:
            u=r[:,j];key=str(int(u[0]['cap']))
            edges=int(u['edges'].sum());live=int(u['nz'].sum())
            p[key]=dict(edges=edges,nonzero=live,fraction=live/edges,changed_min=int(u['changed'].sum()),activity_ticks=int(u['ac'].sum()),internal_ticks=int(u['hidden'].sum()),rent=float(u['rent'].mean()))
            if m==34:
                for name,k in [('Silent',2),('Isolate',4)]:
                    f['tests'].append(test(key+'/'+name,'preflight',u['R']-r['R'][:,j+k]))
        f['panels'][str(m)]=p
    holm(f['tests'])
    x=f['panels']['34']['R']
    f['order']=['8','16','64','256','64-Silent','256-Silent','64-Isolate','256-Isolate']
    f['pass']=bool(f['arid']['N768']<6 and f['arid']['survival']>=.95 and x[3]>x[2]>x[1]>x[0] and
        all(p[str(k)]['fraction']>=.75 and p[str(k)]['changed_min']>0 and p[str(k)]['activity_ticks']>0 for k in [64,256] for p in f['panels'].values()) and all(row['pass'] for row in f['tests']))
    return f

def check():
    g=lambda name:json.loads((OUT/name).read_text())
    f=inspect((OUT/'feasibility.csv').read_bytes())
    assert f['pass'] and all(t['pass'] for t in f['tests'])
    x=g('history_audit.json')
    assert x['pass'] and len(x['contrasts'])==6 and all(u['pass'] and u['holm']<.05 for u in x['contrasts'])
    assert x['physics']==g('logs/history.json')
    assert x['physics']['closed_delta']==x['physics']['open_residual']==[0,0]
    assert x['physics']['open_steps']==x['physics']['closed_steps']==61440
    for k in ['3','4']:
        row=x['panels']['T'+k]
        r=x['economics'][k]
        assert x['transport'][k]['Pe_aggregate']>10 and row['drift']==0 and max(row['wander'],row['periodic'])<1000
        assert max(r['max_world'],r['max_body'])<1500 and min(r['reverse'].values())>=.25
        assert row['H512']-row['H64']>=15000 and row['H64']-row['H8']>=20000
    assert g('logs/unit.json')['linear_teacher_signs']==4 and g('logs/unit.json')['leaked_bytes']==0
    assert not g('logs/ast.json')[0]['violations'] and g('logs/latency.json')['p95_ns']<1500000
    return f
if __name__=='__main__':
    f=check()
    dump(OUT/'preflight.json',f,True)
    print(f)
