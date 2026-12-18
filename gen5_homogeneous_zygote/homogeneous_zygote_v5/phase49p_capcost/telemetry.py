"""Independent reconstruction of the continuous mechanics and both delivery counters."""
import numpy as np
from functools import lru_cache
from pathlib import Path
from guard import OUT,canonical
from layout import age,branches,LOADS,logical,REFS
from worlds import world_type,LONG_TYPE

FIELDS=('initial','end','ticks','positive','negative','late_poison','first','choice','t_first16',
        'K_all_first','K_neg_first','K_pos','K_neg','unsent_pos','unsent_neg','contacts','chem_contacts',
        'base','maintenance','motion','net','position','velocity','pre_equal','residual')
STATE_REF=['W[4]','first','r','avert','copied','count','memory[96,5]=(w[4],context)']
GRID_FIELDS=['id','controller','program','N','n_cells','M','clone']

def grid_text(items,track):
    fields=GRID_FIELDS+(['cond','demo'] if track=='B' else [])
    return ''.join(' '.join(str(j[f]) for f in fields)+'\n' for j in items)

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

def replay_demo(tape,m,n,tr,bk,chosen=None):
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
            right=tape['demo_food_side'][:,d if chosen is None else chosen,:]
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
    rights=np.stack([tape['query_food_side'][:,int(s==0),q]*(-1 if s<0 else 1)
                     for d,q,s in order],axis=-1)
    check_test(E0,rights,n,tr,bk,None if clone else order)

def check_test(E0,rights,n,tr,bk,order=None,prev_pose=None):
    z=E0.copy()
    u=np.clip(tr[...,0],-1.,1.)
    pos=np.zeros_like(z)
    vel=np.zeros_like(z)
    if prev_pose is not None:
        pos=np.where(E0>0.,0.,prev_pose[0])
        vel=np.where(E0>0.,0.,prev_pose[1])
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
    if order is not None:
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

    return chem,alive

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
    return books,states


def schema():
    return canonical(dict(
        byte_order='little endian, C row-major, headerless, no padding. Float64 unless noted.',
        rows='256, row=2*w+child, child=0 for r=+1 and 1 for r=-1. Only w=0..127 independent.',
        worlds='worlds.json, Q is left-multiplied into column axes. Edge=ctx*M+j, items and ticks zero based. '
               'Slots of query_ids include Seen first. sequence has only unseen items. Food side +1 right, -1 left.',
        inputs={m:world_type(m).descr for m in LOADS},sequence=LONG_TYPE.descr,
        tapes='M{load}.bin, one record per row. Demo 0 Limited/NoDemo/Mismatch, 1 Full_Sh/Full_In. Channels [L4,R4,ctx2,guide] '
              'for demo, [L4,R4,ctx2] for test. Food rows Shared, Indep. sequence.bin only on track B, same public query by item.',
        grid=dict(A=GRID_FIELDS,B=GRID_FIELDS+['cond','demo']),program='HandLocalOp.bin int8[5571] row-major W1,b1,W2,b2,W3,b3 /16.',
        raw='stage/{A,B}/raw/{grid_id}.{trace,book,state,delivery,records}. delivery B only, records B references only.',
        frame=['drive_before_external_control','energy_after_settlement'],book=FIELDS,
        notes='Unused frames zero after death. Episode books freeze residual energy. choice ±1 good/bad or 0 absent. '
              't_first16,first,K_*_first are -1 if absent. contacts counts guided visits once per demonstration and all arm ticks per test. '
              'pre_equal counts verified pre-chemical prefix ticks. unsent_pos/neg are terminal chemical events. '
              'Demo initial net of single construction. Cell state is row-major X. Reference snapshot integer fields stored as exact float64 unless a records file.',
        A=dict(D='5 main or 1 clone',J='1+7Q main or Q clone',T='36M+12',trace=[256,'D*T+J*48',2],
               book=[256,'D+J',25],state=[256,'D','10*n_cells or 489'],reference=STATE_REF,
               order='All demos then all tests, PLAN.layout.mapping. Demo-end snapshots. Logical In_RB averages two physical scores. '
                     'Actual In_draw selects the matching sign. Seen has two labels for a single physical trial.'),
        B=dict(trace=[256,2026,2],book=[256,47,25],state=[256,24,'10*n_cells or 9'],
               delivery='int8[256,23,50] previous chemical impulse delivered just before decision, +6/-7 or 0',
               order='876 demo then 23 times (48 query,2 dark). Book 0 demo, 2u-1 query and 2u dark. '
                     'State 0 end demo, state u after dark at age 876+50u for u=1..23. No state erased or energy reset at transitions.',
               reference=['W[4]','first','r','avert','copied','count'],
               records='Per reference slice [256,1200] structured records w[4]:<f8, context:<i8. '
                       'Append-only bank, read exactly first count at checkpoint, zero all later records to reconstruct 9+1200*5=6009 fields.',
               memory_bytes=dict(HandLocalOp_per_cell=80,reference_external=48000,reference_other=72),
               feedback='S is sum of within-item first-16 prefixes only when all present. T uses all preceding windows plus current prefix. '
                        'F counts all delivered through current full window. Prefix totals are before first16 decision settlement. NA denotes undefined.'),
        replay='Start each trial and transition at pos=vel=prev=0 if alive. Apply u=clip(drive) in test, zero in dark, PD in demo. '
               'Only position clips at ±10. Ignore padded frames after death. All CSV columns fixed in columns.json. '
               'World score tensors and tables carry explicit row indices. Percentages on [0,100].'))

def raw(path,job,ext,dtype='<f8'):
    fn=path/'raw'/(str(job['id'])+'.'+ext)
    assert fn.stat().st_size%np.dtype(dtype).itemsize==0
    return np.fromfile(fn,dtype)

def read_raw(path,job,tape):
    return replay_slice(job,tape,raw(path,job,'trace'),raw(path,job,'book'),raw(path,job,'state'))

BANK=np.dtype([('w','<f8',(4,)),('ctx','<i8')])

def read_long(path,job,tape,sequence):
    n=job['N']
    ref=job['controller']<7
    tr=raw(path,job,'trace').reshape(256,2026,2)
    bk=raw(path,job,'book').reshape(256,47,25)
    snap=raw(path,job,'state').reshape(256,24,9 if ref else job['n_cells']*10)
    delivery=raw(path,job,'delivery','i1').reshape(256,23,50)
    assert all(np.isfinite(x).all() for x in (tr,bk,snap))
    replay_demo(tape,24,n,tr[:,None,:876],bk[:,:1],job['demo'])
    view=tr[:,876:].reshape(256,23,50,2)
    intro=as_dict(bk[:,0])
    queries=as_dict(bk[:,1::2])
    dark=as_dict(bk[:,2::2])
    def prior(k):return np.column_stack([intro[k],dark[k][:,:-1]])
    rights=sequence['query_food_side'][:,int(job['cond']==1)]
    chem,alive=check_test(prior('end'),rights,n,view[:,:,:48],bk[:,1::2],
                          prev_pose=(prior('position'),prior('velocity')))
    check_equal(delivery[:,:,0],0,'first shared tick')
    check_equal(delivery[:,:,1:48],np.where(alive[:,:,1:],chem[:,:,:-1],0),'actual delivery')
    check_equal(delivery[:,:,48:],0,'dark delivery')
    z=queries['end'].copy()
    ticks=np.zeros_like(z)
    for t in (48,49):
        still=z>0
        z=z+np.where(still,-.20-.002*n,0.)
        check_equal(view[:,:,t,1],np.where(still,z,0.),'dark E')
        assert not np.any(view[:,:,t][~still])
        ticks+=still
    d=dict.fromkeys(FIELDS,0.)
    d.update(initial=queries['end'],end=z,ticks=ticks,first=-1,t_first16=-1,K_all_first=-1,K_neg_first=-1,
             base=.20*ticks,maintenance=ticks*(.002*n),net=z-queries['end'],
             position=np.where(ticks>0,0,queries['position']),velocity=np.where(ticks>0,0,queries['velocity']))
    assert_fields(dark,d)
    dead=prior('end')<=0
    check_equal(snap[:,1:][dead],snap[:,:-1][dead],'no revival')
    if ref:
        count=snap[:,:,8]
        writes=queries['K_pos']+queries['K_neg']
        accumulated=np.cumsum(np.column_stack([intro['chem_contacts'],writes]),1)
        check_equal(count,0 if job['name']=='NoMem' else accumulated,'record count')
        assert (count<=1106).all()
        bank=raw(path,job,'records',BANK).reshape(256,1200)
        used=np.arange(1200)<count[:,[-1]]
        assert np.all(abs(bank['ctx'][used])==1) and np.isfinite(bank['w']).all()
        assert not np.any(bank['ctx'][~used]) and not np.any(bank['w'][~used])
        # Reconstruct every stored observation in its physical order, from public spectra only.
        if job['name']!='NoMem':
            fields=tape['demo'][:,0]
            food=tape['demo_food_side'][:,job['demo']]
            indices=np.flatnonzero(guide_path(24,False)[1])+1
            contact=fields[:,indices,10]
            labels=food[:,indices]
            dlight=np.where((contact>0)[...,None],fields[:,indices,4:8],fields[:,indices,:4])
            dval=np.where((labels==contact)[...,None],1.,-1.)*dlight
            dctx=fields[:,indices,8]-fields[:,indices,9]
            ds=(labels!=0)
            y=sequence['query']
            side=np.sign(delivery[:,:,:48])*rights[...,None]
            qval=np.where((side>0)[...,None],y[...,4:8],y[...,:4])*np.sign(delivery[:,:,:48])[...,None]
            qctx=y[...,8]-y[...,9]
            for w in range(256):
                use=side[w]!=0
                records=bank[w,:int(count[w,-1])]
                check_equal(records['w'],np.concatenate([dval[w,ds[w]],qval[w][use]]),'all reference writes')
                check_equal(records['ctx'],np.concatenate([dctx[w,ds[w]],qctx[w][use]]),'all reference contexts')
    else:
        assert (abs(snap)<=1).all()
    return bk,snap

