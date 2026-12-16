"""Immutable paired panels. Only scientific bookkeeping can see these labels."""
import numpy as np,time
from panels import tasks,evaluate,DT,ACTIONS,CAPS
from evolve import rand
SCALE=('Main','Random','Fixed','Isolate','Cut192','InScale')
FACTOR=('E8_C8','E9_C8','E8_C9','E9_C9','Unicell')
SPECTRUM=(3,4,5,6,18,19,20,22)
OTHER=(1,2,7,8,9,10,11,12,13,14,15,16,17,23,24,25)
def random_genomes(key,n):
    return ((rand(key,(n,80))>>25).astype('i2')-64).astype('i1').view('u1')
def layout(dna,base,n=512,c=256,m=128):
    assert n>=c and c>=m
    out={};main=dna[3]
    for j,team in enumerate(('solo','pvp')):
        start=base+10000*j
        pop=1+3*j
        for arm in (0,*SPECTRUM,*OTHER):
            size=n if arm in SPECTRUM or arm==0 else c
            a=tasks(main,start,size,[3,4],pop,[arm],(16,))[0,0]
            if arm in (7,8):
                a['dna'][np.arange(size),a['focus']]=dna[4] if arm==8 else random_genomes(start+99000,size)
            out[f'{team}.{arm}']=a
    # The two scalar-edge champions are evaluated with the actual shared build.
    for i in (0,1,2,4):out[f'factor.{i}']=tasks(dna[i],base,n,[3,4],caps=(1 if i==4 else 16,))[0,0]
    out['orbit']=tasks(main,base+20000,c,[0],tests=(0,1,2),caps=(16,),orbit=1)[:,0]
    for w in (3,4):
        axes=[]
        for i,cut in enumerate((0,7,6,11,10,0)):
            z=tasks(dna[5] if i==5 else main,base+30000+w*2000,m,[w],tests=(cut,),caps=CAPS)[0]
            if cut==7:z['dna'][:,:,0]=random_genomes(base+40000+w*2000,m)[None]
            axes.append(z)
        out[f'W{w}']=np.stack(axes)
    out['barren']=tasks(main,base+50000,m,[0],caps=(1024,))[0,0]
    return out
def simulate(tmp,plans,threads=16):
    t=time.perf_counter();out={}
    for i in (0,1):
        sub={k:q for k,q in plans.items() if (k not in ('factor.0','factor.1'))==bool(i)}
        a=np.concatenate([v.ravel() for v in sub.values()])
        order=np.argsort(rand(797915,len(a)),kind='stable')
        z=evaluate(tmp/f'trial{i}.so',a[order],threads)[np.argsort(order)]
        off=0
        for name,v in sub.items():
            out[name]=z[off:off+v.size].reshape(v.shape)
            off+=v.size
        assert off==len(z)
    return {k:out[k] for k in plans},time.perf_counter()-t
def packed(y):return b''.join(x.tobytes() for x in y.values())
def unpack(plans,b):
    x=np.frombuffer(b,DT);y={};s=0
    for k,p in plans.items():y[k]=x[s:s+p.size].reshape(p.shape);s+=p.size
    assert s==len(x)
    return y
def verify(plans,y):
    matches=0;inert=0
    for key,v in y.items():
        a=plans[key]
        assert np.array_equal(v['stamp'],a['seed']) and np.array_equal(v['history'],a['mode'])
        assert np.array_equal(v['R'],np.maximum(0,v['energy']-41000))
        assert np.array_equal(v['alive'],v['energy']>0)
        assert (v['steps']>0).all() and (v['steps']<=768).all()
        assert np.array_equal(v['terminal_n'],1+v['births']-v['deaths'])
        assert np.all((v['peak']<=a['cap'])&(v['high_periph']<=16)&(v['peak_units']<=4))
        assert np.all((v['delay_a']>=1)&(v['delay_a']<=3)&(v['delay_s']>=1)&(v['delay_s']<=3))
        assert np.all(v['two_plus']<=v['internal'])
        if key in ('W3','W4'):
            for i in range(1,6):
                mask=v[:,i-1]['peak']<CAPS[i-1]
                assert v[:,i-1][mask].tobytes()==v[:,i][mask].tobytes()
                inert+=int(mask.sum())
            assert np.all(v[2]['delta_updates']==0)
            assert np.all(v[3]['high_periph']<=16)
    for panel in ('solo','pvp'):
        main=y[panel+'.0']
        for k in (1,2,10,14,16,17):
            tr=y[f'{panel}.{k}']
            for label in ('head_lo','head_hi'):assert np.array_equal(main[label][:len(tr)],tr[label])
            matches+=len(tr)
    return dict(rows=sum(v.size for v in y.values()),scheduled_births=sum(int(a['players'].sum()) for a in plans.values()),
                focal_live_ticks=sum(int(v['steps'].sum()) for v in y.values()),same_history=matches,inactive_capacity=inert,
                max_cells=max(int(v['peak'].max()) for v in y.values()),max_bundles=max(int(v['high_periph'].max()) for v in y.values()),
                max_units=max(int(v['peak_units'].max()) for v in y.values()),max_intrinsic_thrust=416)
