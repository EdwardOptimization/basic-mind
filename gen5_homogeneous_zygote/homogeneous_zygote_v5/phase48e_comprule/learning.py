"""Open-loop teacher, exact observation layout, batch registry, and optimizer replay."""
import hashlib
import csv
import io
import math
import numpy as np
from guard import OUT,read,save,exclusive,sha,canonical
from layout import SH, IN, age
from worlds import world_type
from keys import RAW

P=5571
LAYERS=((56,40),(48,56),(11,48))
COURSE=((4,2),(4,4),(9,2),(9,4))
LOG_COLUMNS=('step','N','M','batch_key','STE','loss','loss_unseen','loss_seen','loss_avert',
             'acc_unseen','acc_seen','acc_avert','grad_l2','clip_factor','theta_after_sha256','bytes_after_sha256')
SPEC=dict(dtype_theta='<f4',forward_backward_adam='<f8',dimensions=[40,56,48,11],steps=250,
          batch=16,course=COURSE,steps_per_condition=[63,63,62,62],optimizer='Adam descent',
          loss='BCE(mean8 unseen)+BCE(mean8 seen)+0.5 BCE(mean2 avert, both sides)',
          lr=.003,betas=[.9,.999],eps=1e-8,max_norm=1.,ste_first=200,
          init='mix(287400000+c), roll in row-major W1,W2,W3 order, bound=min(1,sqrt(6/fan_in)); b=0',
          rounding='clamp(floor(float64(theta)*16+0.5),-128,127); ties toward +infinity',
          curriculum='PCG64(mix(287400006+step)).choice(512,16,replace=False)',
          proxy='Same post-demo state. Stationary query, zero applied force, live maintenance, feedback reset then delayed costs. '
                'Two synthetic opposite contact sides use the same two unseen frames, f=-1. No rule bit enters any controller.',
          batch_shape=[250,16],log_columns=LOG_COLUMNS,gradient_shape=[250,P],logit_shape=[250,16,4],
          logit_order=['unseen','seen','contact_L','contact_R'],teacher_order=['s_L[4]','s_R[4]','ctx[2]','contact_L','contact_R','e','f'])
def mix(x):
    x=(x^(x>>16))*0x7feb352d & 0xffffffff
    x=(x^(x>>15))*0x846ca68b & 0xffffffff
    return x^(x>>16)
def initial(c):
    r=mix(RAW[0]+c)
    vals=[]
    for o,i in LAYERS:
        bound=min(1.,math.sqrt(6./i))
        for _ in range(i*o):
            r=(r+0x9e3779b9)&0xffffffff
            vals.append((mix(r)/2147483648.-1.)*bound)
        vals.extend([0.]*o)
    return np.asarray(vals,dtype='<f4')

def quant(x):
    return np.clip(np.floor(np.asarray(x,dtype=np.float64)*16.+.5),-128,127).astype(np.int8)

def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()

def batches():
    a=np.stack([np.random.Generator(np.random.PCG64(mix(RAW[0]+6+j))).choice(512,16,replace=False)
                for j in range(250)]).astype('<u2')
    assert np.all(np.diff(np.sort(a,axis=1).astype(int),axis=1)>0)
    assert np.bincount(np.arange(250)%4).tolist()==[63,63,62,62]
    return a

def teacher(input_maps,n,m):
    """Compute public input at the start of each tick. No network outputs drive this tape."""
    W=len(input_maps)
    a=input_maps['demo'][:,0]
    labs=input_maps['demo_food_side'][:,0]
    tmax=age(m)
    observations=np.zeros((W,tmax,14),'<f8')
    observations[:,:,:10]=a[:,:,:10]
    E=np.full(W,1000.-.5*(n-1))
    delivered=np.zeros(W,'<i4')
    for t in range(tmax):
        j=t%18
        if j in (0,16):
            pos=np.zeros(W)
            vel=np.zeros(W)
            prev=np.zeros(W)
            bitten=np.zeros(W,bool)
        observations[:,t,10]=pos<=-7.
        observations[:,t,11]=pos>=7.
        observations[:,t,12]=np.clip(E/1000.-1,-1,1)
        observations[:,t,13]=np.clip(prev/6,-1,1)
        delivered+=np.abs(prev)>3.
        direction=a[:,t,10]
        u=.5*(8*direction-pos)-.3*vel if 9<=j<=14 else -.5*pos-.5*vel
        u=np.where(direction==0,0.,np.clip(u,-1,1))
        vel=.75*vel+u
        pos=np.clip(pos+vel,-10.,10.)
        hit=(abs(pos)>=7)&~bitten
        assert np.array_equal(hit,(direction!=0)&(j==12))
        chem=np.where(hit,np.where(pos*labs[:,t]>0,6.,-7.),0.)
        bitten|=hit
        prev=chem-.20-.20*abs(u)-.002*n
        E+=prev
        assert (E>0).all()
    assert (delivered==m+1).all()
    q=np.zeros((W,2,8,14),'<f8')
    q[:,:,:,:10]=input_maps['query'][:,[1,0],:8]
    for t in range(8):
        q[:,:,t,12]=np.clip(E[:,None]/1000.-1,-1,1)
        if t:q[:,:,t,13]=(-.20-.002*n)/6
        E+=-.20-.002*n
    av=np.repeat(q[:,:1,:2,:],2,axis=1)
    av[:,0,:,10]=1.;av[:,1,:,11]=1.;av[:,:,:,13]=-1.
    return observations,q,av

def labels(data,which):
    sides=data['query_food_side']
    assert (sides[:,0,0]==sides[:,1,0]).all()
    return np.column_stack((sides[:,int(which==IN),1]>0,sides[:,0,0]>0,
                            np.ones(len(sides)),np.zeros(len(sides)))).astype('<f8')

def update(theta,first,second,g,t):
    assert np.isfinite(g).all()
    norm=math.sqrt(float(np.sum(g*g,dtype=np.float64)))
    assert math.isfinite(norm)
    clip=1. if norm<=1. else 1./norm
    z=g*clip
    first*=.9
    first+=.1*z
    second*=.999
    second+=.001*(z*z)
    estimate=(first/(1.-.9**t))/(np.sqrt(second/(1.-.999**t))+1e-8)
    theta[:]=theta.astype(np.float64)-.003*estimate
    assert np.isfinite(theta).all()
    return norm,clip

def csv_text(columns,rows):
    out=io.StringIO(newline='')
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(columns)
    for row in rows:
        assert len(row)==len(columns)
        writer.writerow(row)
    return out.getvalue()
def log_row(step,loss,acc,info,theta):
    n,m=COURSE[step%4]
    return [step,n,m,RAW[0]+6+step,int(step>=200),loss[0]+loss[1]+.5*loss[2],
            *loss,*acc,*info,digest(theta),digest(quant(theta))]
def deposited(path,data,verify):
    if verify:assert path.read_bytes()==data.tobytes(),path
    else:
        with path.open('xb') as fp:data.tofile(fp)
        path.chmod(0o444)
def training_maps():
    return {m:np.fromfile(OUT/'train'/f'M{m}.bin',dtype=world_type(m,True)) for m in (2,4)}
def emit_teacher(verify):
    maps=training_maps()
    folder=OUT/'train'
    for n,m in COURSE:
        for name,data in zip(['demo','query','avert'],teacher(maps[m],n,m)):
            deposited(folder/f'N{n}M{m}_{name}.f64',data,verify)
    for m in (2,4):
        for arm in (SH,IN):deposited(folder/f'M{m}_{arm}_labels.f64',labels(maps[m],arm),verify)
    deposited(folder/'batches.bin',batches(),verify)
def loss_row(x,y):
    e=np.logaddexp(0.,x)-x*y
    parts=[float(e[:,0].mean()),float(e[:,1].mean()),float(e[:,2:].mean())]
    correct=(x>0)==(y>0)
    acc=[float(correct[:,0].mean()),float(correct[:,1].mean()),float(correct[:,2:].mean())]
    return parts,acc

def verify_train():
    """Recompute every BCE from saved logits, every Adam update from raw unscaled derivatives."""
    root=OUT/'train'
    emit_teacher(True)
    batch=batches()
    results=[]
    for arm in (SH,IN):
        y={m:np.fromfile(root/f'M{m}_{arm}_labels.f64','<f8').reshape(512,4) for m in (2,4)}
        for c in range(6):
            p=root/arm/str(c)
            theta=initial(c)
            deposited(p/'theta0.f32',theta,True)
            deposited(p/'init.bin',quant(theta),True)
            gr=np.fromfile(p/'gradients.f64','<f8').reshape(250,P)
            xs=np.fromfile(p/'logits.f64','<f8').reshape(250,16,4)
            logs=list(csv.reader((p/'train_log.csv').read_text().splitlines()))
            assert logs[0]==list(LOG_COLUMNS) and len(logs)==251
            first=np.zeros(P,'<f8')
            second=first.copy()
            maxdiff=0.
            for t,(g,x) in enumerate(zip(gr,xs)):
                n,m=COURSE[t%4]
                part,acc=loss_row(x,y[m][batch[t]])
                info=update(theta,first,second,g,t+1)
                rec=log_row(t,part,acc,info,theta)
                stored=logs[t+1]
                assert len(stored)==len(LOG_COLUMNS) and stored[:5]==list(map(str,rec[:5]))
                assert stored[-2:]==rec[-2:] and np.isfinite(x).all()
                delta=np.max(np.abs(np.array(stored[5:-2],float)-np.array(rec[5:-2])))
                assert delta<1e-10
                maxdiff=max(maxdiff,float(delta))
            for file,obj in [('theta250.f32',theta),('final.bin',quant(theta)),('adam_m.f64',first),('adam_v.f64',second)]:
                deposited(p/file,obj,True)
            results.append(dict(arm=arm,cluster=c,init=sha(p/'init.bin'),final=sha(p/'final.bin'),
                theta0=sha(p/'theta0.f32'),theta250=sha(p/'theta250.f32'),gradients=sha(p/'gradients.f64'),
                logits=sha(p/'logits.f64'),first_loss=float(logs[1][5]),last_loss=float(logs[-1][5]),
                replay_error=maxdiff,updates=250))
    assert [x['init'] for x in results[:6]]==[x['init'] for x in results[6:]]
    return results

