"""Independent reconstruction of the continuous mechanics and both delivery counters."""
import numpy as np
from functools import lru_cache
from pathlib import Path
from guard import OUT,canonical
from layout import age,branches,LOADS,logical,REFS
from worlds import world_type

FIELDS=('initial','end','ticks','positive','negative','late_poison','first','choice','t_first16',
        'K_all_first','K_neg_first','K_pos','K_neg','unsent_pos','unsent_neg','contacts','chem_contacts',
        'base','maintenance','motion','net','position','velocity','pre_equal','residual')
STATE_REF=['W[4]','first','r','avert','copied','count','memory[96,5]=(w[4],context)']
GRID_FIELDS=['id','controller','program','N','n_cells','M','clone']

def schema():
    def dtype(m,train):return world_type(m,train).descr
    return canonical(dict(byte_order='little',worlds='worlds.json, Q is left-multiplied into column axes. '
        'Edge index = context*M + j. Contact side is observed after motion. Food side +1 right, -1 left.',
        evaluation={m:dtype(m,False) for m in LOADS},train={m:dtype(m,True) for m in (2,4)},
        tapes='M{load}.bin one record per world, float64. Demo layout 0 = Limited/NoDemo/Mismatch, 1 = Full_Sh/Full_In. '
            'Channels [L4,R4,ctx2,guide] demo, query omits guide. First query Seen. Query label rows Shared, Indep.',
        grid_text=GRID_FIELDS,programs='int8[19,5571], row-major W1,b1,W2,b2,W3,b3, scale 1/16',
        raw='raw/{id}.{trace,book,state}, float64 C order, no padding, D=5 main or 1 clone; '
            'B=1+7Q main or Q clone; T=36M+12. Read PLAN.layout.mapping for execution order.',
        trace=dict(dimensions=[128,'D*T+B*48',2],fields=['drive_before_external_control','energy_after_settlement'],
                   padding='zero after death',order='all demos then all queries'),
        book=dict(dimensions=[128,'D+B',len(FIELDS)],fields=FIELDS,
            notes='All counts per episode. choice ±1 good/bad or 0 absent. t_first16, first and K_*_first use -1 if absent. '
                'contacts counts guided visits once per demonstration and all arm ticks per test. pre_equal counts verified prefix ticks. '
                'unsent_pos and unsent_neg are terminal chemical events. Demo initial already net of build. All ticks zero-based.'),
        state=dict(dimensions=[128,'D','10*n_cells for tissue or 489 for references'],
             reference=STATE_REF,tissue='post-demo X in row-major cell order'),
        raw_trajectory='For each query reset position/velocity at zero, u=clip(drive). Reconstruct 48 steps with clip only on position. '
             'A demo uses PD and the tape, resetting at each 18-tick slot, at offset 16, and at final rest.',
        stage_tables='CSV headings persisted in columns.json in fixed order. Rates in percent. No duplicate signs used as independent worlds.'))

def grid_text(items):
    return ''.join(' '.join(str(j[f]) for f in GRID_FIELDS)+'\n' for j in items)

def as_dict(a):return {key:a[...,i] for i,key in enumerate(FIELDS)}
def check_equal(actual,expected,label):
    if not np.array_equal(actual,np.broadcast_to(expected,actual.shape)):
        diff=np.abs(actual-expected)
        raise AssertionError((label,actual.shape,np.max(diff),np.unravel_index(diff.argmax(),diff.shape)))
def first(mask):
    return np.where(mask.any(-1),np.argmax(mask,axis=-1),-1)
def assert_fields(observed,actual):
    assert set(actual)==set(observed)
    for k,v in actual.items():
        if k in ('motion','residual'):
            assert np.max(abs(observed[k]-v))<1.e-8,k
        else:check_equal(observed[k],v,k)

@lru_cache(maxsize=8)
def guide_path(m,full):
    t=age(m)
    forces=np.zeros(t)
    visits=np.zeros(t,bool)
    for i in range(t):
        b=i%18
        if b in (0,16):
            p=v=0.
            eaten=False
        lit=(0 if full else 18*(m-1))<=i<t-12 and b<16
        u=(.5*(8.-p)-.3*v if 9<=b<=14 else -.5*p-.5*v) if lit else 0.
        u=max(-1.,min(1.,u))
        v=.75*v+u
        p=max(-10.,min(10.,p+v))
        forces[i]=abs(u)
        if p>=7 and not eaten:
            visits[i]=True
            eaten=True
    assert visits.sum()==(2*m if full else m+1) and np.all(np.flatnonzero(visits)%18==12)
    return forces,visits

def replay_demo(tape,m,n,tr,bk):
    # For the authorized loads even the worst all-poison demonstration schedule leaves positive energy.
    num=tr.shape[1]
    T=age(m)
    init=1000.-.5*(n-1)
    for full,lo,hi in [(False,0,min(num,3)),(True,3,num)]:
        if lo>=hi:continue
        motion,visits=guide_path(m,full)
        direction=tape['demo'][:,int(full),:,10]
        cost=.20*motion
        assert init-7*visits.sum()-(.20+.002*n)*T-cost.sum()>0
        for d in range(lo,hi):
            right=tape['demo_food_side'][:,d,:]
            chem=np.where(visits & (right!=0),np.where(right==direction,6.,-7.),0.)
            de=chem-.20-cost-.002*n
            acc=np.empty((len(tape),T+1),'<f8')
            acc[:,0]=init
            acc[:,1:]=de
            np.cumsum(acc,axis=1,out=acc)
            energies=acc[:,1:]
            check_equal(tr[:,d,:,1],energies,'guide E')
            assert np.all(energies>0)
            plus=(chem>0).sum(1)
            minus=(chem<0).sum(1)
            end=energies[:,-1]
            assert_fields(as_dict(bk[:,d]),dict(initial=init,end=end,ticks=T,positive=plus,negative=minus,
                late_poison=0,first=-1,choice=0,t_first16=-1,K_all_first=-1,K_neg_first=-1,K_pos=plus,K_neg=minus,
                unsent_pos=0,unsent_neg=0,contacts=int(visits.sum()),chem_contacts=plus+minus,base=T*.20,
                maintenance=T*(.002*n),motion=cost.sum(),net=end-init,position=0,velocity=0,pre_equal=0,residual=0.))

def replay_tests(tape,m,n,clone,tr,bk,guide):
    order=branches(m,clone)
    # Array axes (world,physical query,tick). Only drive and the demo-end energy seed this replay.
    E0=guide[:,[d for d,q,s in order],1]
    z=E0.copy()
    rights=np.stack([tape['query_food_side'][:,int(s==0),q]*(-1 if s<0 else 1)
                     for d,q,s in order],axis=-1)
    u=np.clip(tr[...,0],-1.,1.)
    pos=np.zeros_like(z)
    vel=np.zeros_like(z)
    shape=tr.shape[:3]
    alive=np.zeros(shape,bool)
    chem=np.zeros(shape,'<i1')
    for t in range(48):
        a=alive[...,t]=z>0.
        force=u[...,t]
        vel=np.where(a,.75*vel+force,vel)
        pos=np.where(a,np.clip(pos+vel,-10.,10.),pos)
        hit=(abs(pos)>=7)&a
        ch=chem[...,t]=np.where(hit,np.where(pos*rights>0,6,-7),0)
        z=z+np.where(a,ch-.20-.20*abs(force)-.002*n,0.)
        check_equal(tr[...,t,1],np.where(a,z,0.),'autonomous energy')
    assert np.all(tr[~alive]==0)
    ticks=alive.sum(2)
    positive=(chem>0).sum(2)
    negative=(chem<0).sum(2)
    toxin=(chem[:,:,32:]<0).sum(2)
    reach=first(chem!=0)
    f16=first((chem>0).cumsum(2)>=16)
    first_chem=np.take_along_axis(chem,reach.clip(0)[...,None],axis=2)[...,0]
    kp=((chem[:,:,:-1]>0)&alive[:,:,1:]).sum(2)
    kn=((chem[:,:,:-1]<0)&alive[:,:,1:]).sum(2)
    assert (positive-kp+negative-kn<=1).all()
    past=(np.arange(48)<f16[...,None])
    k16=np.where(f16<0,-1,((chem!=0)&past).sum(2))
    neg16=np.where(f16<0,-1,((chem<0)&past).sum(2))
    assert np.all((f16<0)|(k16-neg16==15))
    verified=np.zeros_like(reach)
    if not clone:
        for i,(d,q,s) in enumerate(order):
            if d<2 and q and s==1:
                assert order[i+1]==(d,q,-1)
                pre=np.where(reach[:,i]<0,ticks[:,i],reach[:,i]+1)
                verified[:,i:i+2]=pre[:,None]
                check_equal(reach[:,i+1],reach[:,i],'same first visit')
                same=np.arange(48)<pre[:,None]
                assert np.array_equal(tr[:,i,:,0][same],tr[:,i+1,:,0][same])
                same=(np.arange(48)<np.where(reach[:,i]<0,48,reach[:,i])[:,None])
                assert np.array_equal(tr[:,i,:,1][same],tr[:,i+1,:,1][same])
    assert_fields(as_dict(bk),dict(initial=E0,end=z,ticks=ticks,positive=positive,negative=negative,
        late_poison=toxin,first=reach,choice=np.sign(first_chem),t_first16=f16,K_all_first=k16,K_neg_first=neg16,
        K_pos=kp,K_neg=kn,unsent_pos=positive-kp,unsent_neg=negative-kn,contacts=positive+negative,
        chem_contacts=positive+negative,base=ticks*.20,maintenance=ticks*(.002*n),motion=(.20*abs(u)).sum(2),
        net=z-E0,position=pos,velocity=vel,pre_equal=verified,residual=0.))

def replay_slice(spec,tape,flat,ledger,state):
    W=len(tape)
    m,n,clone=spec['M'],spec['N'],spec['clone']
    D=1 if clone else 5
    B=len(branches(m,clone))
    T=age(m)
    trace=flat.reshape(W,D*T+B*48,2)
    books=ledger.reshape(W,D+B,len(FIELDS))
    dim=489 if spec['controller']<7 else spec['n_cells']*10
    states=state.reshape(W,D,dim)
    assert np.isfinite(trace).all() and np.isfinite(books).all() and np.isfinite(states).all()
    if dim!=489:assert np.all(abs(states)<=1)
    else:assert np.all(states[:,1]==0)
    replay_demo(tape,m,n,trace[:,:D*T].reshape(W,D,T,2),books[:,:D])
    replay_tests(tape,m,n,clone,trace[:,D*T:].reshape(W,B,48,2),books[:,D:],books[:,:D])
    return books

def read_raw(path,job,tape,verify=True):
    def extract(ext):
        p=path/'raw'/(str(job['id'])+'.'+ext)
        assert p.stat().st_size%8==0
        return np.fromfile(p,'<f8')
    books=extract('book')
    if verify:return replay_slice(job,tape,extract('trace'),books,extract('state'))
    return books.reshape(128,-1,len(FIELDS))

