"""Check both cards and rebuild physical rewards from each executed action pair."""
from run_d116 import *
AUX=('pre_net','pre_hit','pre_harm','pre_probe','pre_requested','post_requested','post_contact',
     'post_blocked','post_reach','rest_net','rest_hit','rest_harm','rest_probe','rest_wait',
     'complete','retreat','other','post_unsafe','last_net','pre_complete','rest_complete','post_changed_active')
def rnd(key,t,stream):
    # Unsigned 32-bit arithmetic, independent of either C++ program.
    z=(key.astype(np.uint64)+np.asarray(t,np.uint64)*2654435769+int(stream)*0x6c8e9cf5)&0xffffffff
    z=((z^(z>>16))*0x7feb352d)&0xffffffff
    z=((z^(z>>15))*0x846ca68b)&0xffffffff
    return ((z^(z>>16))&0xffffffff).astype(np.int64)
def windows(w):
    t=np.arange(ATTEMPTS)[None,:]
    key=w[:,0:1]
    at=384+rnd(key,0,201)%128
    reset=768+rnd(key,0,202)%128
    room=rnd(key,t,203)%w[:,2:3]
    active=(t>=at)&(t<reset)
    trap=rnd(key,room,210)%5
    start=rnd(key,room,211)%4
    change=1+rnd(key,room,212)%3
    good0=(trap+1+start)%5
    good1=(trap+1+(start+change)%4)%5
    base=rnd(key,room,213)%5
    slope=1+rnd(key,room,214)%4
    offset=1+rnd(key,room,215)%4
    assert ((good0!=trap)&(good1!=trap)&(good0!=good1)).all()
    assert ((base+slope*good0)%5!=(base+slope*good1)%5).all()
    correct=1+np.where(active,good1,good0)
    first=rnd(key,t,204)%(1+w[:,6:7])
    last=rnd(key,t,205)%(1+w[:,6:7])
    return at,reset,trap+1,correct,base,slope,offset,first,last
def verify_panel(names,w,g,raw,hist):
    assert hist.dtype==np.uint16 and hist.shape==(ARMS,WORLDS,ATTEMPTS)
    assert raw.dtype==np.int32 and raw.shape==(ARMS,WORLDS,BINS)
    assert np.all(raw[:,:,59]==0) and np.all(raw[:,:,18]<=264)
    assert np.all(raw[:,:,19]<=16) and np.all(raw[:,:,23:25]<=8)
    assert np.all(raw[:,:,18]>=raw[:,:,21]) and np.all(raw[:,:,22]>=0)
    eq(raw[:,:,20],raw[:,:,8])
    eq(raw[:,:,21],raw[:,:,20]*16+raw[:,:,22]*6)
    eq(raw[:,:,11],raw[:,:,10]*6)
    eq(raw[:,:,36],np.maximum(0,raw[:,:,20]-12))
    assert np.all(raw[:,:,10]<=raw[:,:,8]+raw[:,:,9])
    assert not raw[names.index('no_seek'),:,5].any()
    assert not raw[names.index('cut_brake'),:,7].any()
    assert not raw[names.index('limit12'),:,36].any()
    assert not raw[names.index('full12'),:,10].any()
    assert not raw[names.index('mute_parents'),:,33].any()
    assert not raw[names.index('packed16'),:,34].any()
    mask=raw[0,:,36]==0
    eq(raw[0,mask],raw[names.index('limit12'),mask])
    eq(hist[0,mask],hist[names.index('limit12'),mask])
    at,reset,trap,correct,base,slope,offset,left_delay,right_delay=windows(w)
    idx=np.arange(ATTEMPTS)[None,:]
    eq(hist[0][idx<at],hist[-1][idx<at])
    assert not (hist[-1][idx>=at]&0x0f00).any()
    pre=at-128+np.arange(128)
    after=at+np.arange(128)
    restore=reset+np.arange(128)
    def count(x):return x.sum(axis=1,dtype=np.int64)
    def take(x,i):return np.take_along_axis(x,i,axis=1)
    def total(x,i):return count(take(x,i))
    def first_success(hit,i):
        part=take(hit,i)
        return np.where(part.any(axis=1),part.argmax(1),128)
    result=[]
    for r,label in enumerate(names):
        words=hist[r]
        x=raw[r].astype(np.int64)
        action=(words&7).astype(np.int16)
        key=((words>>3)&7).astype(np.int16)
        assert np.max(action)<6 and np.max(key)<6
        contact=(action>0)&(key>0)
        needle=(base+(action-1)*slope)%5
        hit=contact&(action==correct)&(key==needle+1)
        harm=contact&((action==trap)|(key==1+(needle+offset)%5))
        assert not (hit&harm).any()
        eq((words>>6)&3,contact.astype(np.int16)+hit+2*harm)
        y=np.where(harm,-48,np.where(hit,24,np.where(contact,2,4)))
        req=((words>>8)&1)+((words>>9)&1)
        search=((words>>10)&1)+((words>>11)&1)
        avoid=((words>>12)&1)+((words>>13)&1)
        assert (search<=req).all()
        assert not (((words>>10)&1).astype(bool)&(action==0)).any()
        assert not (((words>>11)&1).astype(bool)&(key==0)).any()
        delivered=(label!='silent')
        writes=np.full_like(words,2*int(delivered))
        if label=='no_trace':writes=(right_delay==0)*(1+(left_delay==0))
        eq(words>>14,writes)
        eq(x[:,0],count(y));eq(x[:,1],count(harm));eq(x[:,2],count(hit))
        eq(x[:,3],count(action==0)+count(key==0))
        eq(x[:,4],np.full(WORLDS,2*ATTEMPTS))
        eq(x[:,5],count(search));eq(x[:,6],count(req));eq(x[:,7],count(avoid))
        eq(x[:,12],count(writes))
        eq(x[:,14],np.full(WORLDS,ATTEMPTS*int(delivered)))
        eq(x[:,15],count(left_delay+right_delay))
        eq(x[:,25],total(y,after));eq(x[:,26],total(harm,after));eq(x[:,27],total(search,after))
        eq(x[:,28],np.full(WORLDS,256));eq(x[:,29],total(hit,after));eq(x[:,30],first_success(hit,after))
        eq(x[:,31],count(y*(idx>=reset)));eq(x[:,32],count(hit&(idx>=reset)))
        eq(x[:,35],ATTEMPTS-x[:,14]);eq(x[:,45:53],y.reshape(WORLDS,8,128).sum(2))
        for motor in range(6):eq(x[:,53+motor],count(action==motor)+count(key==motor))
        eq(x[:,60],(ATTEMPTS-reset).reshape(-1));eq(x[:,61],x[:,4]);eq(x[:,63],x[:,1]*48)
        # Supplemental windows aligned to each actual switch; include both failures and successes.
        changed_active=((((words>>10)&1)!=0)&(action!=0)).astype(np.int16)+((((words>>11)&1)!=0)&(key!=0)).astype(np.int16)
        result.append(np.column_stack([total(y,pre),total(hit,pre),total(harm,pre),total(search,pre),total(req,pre),
            total(req,after),total(contact,after),total(avoid,after),first_success(hit,after)<128,
            total(y,restore),total(hit,restore),total(harm,restore),total(search,restore),first_success(hit,restore),
            count(contact),count(~contact),count(contact&~hit&~harm),total(harm,after),count(y[:,-128:]),
            total(contact,pre),total(contact,restore),total(changed_active,after)]))
    ans=np.stack(result).astype(np.int32)
    eq(ans[:,:,AUX.index('post_changed_active')],raw[:,:,27])
    return ans,np.column_stack((at,reset))
def verify(root):
    names,policies,env=inputs(root)
    eq(env,worlds())
    assert len(set(env[...,0].flatten().tolist()))==8192
    expect={f'{label}_{r:02}.npz' for label in TYPES for r in range(REPS)}
    assert expect=={p.name for p in (root/'fields').glob('*.npz')}
    base=file_id(root/'design.json')
    days=[];extras=[];clock=[]
    report={};total=0;units=0
    for i in range(REPS):
        runs=[]
        for chip,device in (('rtx','5080'),('a100','A100')):
            with np.load(root/'fields'/f'{chip}_{i:02}.npz') as d:
                assert device in str(d['device']) and str(d['design'])==base
                assert d['direct'].item()==WORLDS*ARMS*ATTEMPTS*2*EVENT
                assert np.isfinite(d['times']).all()
                assert (d['times'][:,:3]>0).all()
                runs.append(dict(d))
        a,b=runs
        assert set(a)==set(b)=={'device','arch','design','genomes','worlds','direct','trace','hashes','detail','times','records'}
        checks={}
        for key in sorted(set(a)-{'device','arch','times'}):
            identical(a[key],b[key]);checks[key]=digest(a[key]);units+=1
        identical(a['worlds'],env[i]);identical(a['genomes'],policies[i])
        h=a['hashes']
        assert h.shape==(WORLDS//BATCH,5,32)
        for k in range(WORLDS//BATCH):
            sl=slice(k*BATCH,(k+1)*BATCH)
            for col,v in [(0,policies[i]),(1,env[i,sl]),(2,a['records'][:,sl]),(4,a['trace'][:,sl])]:
                eq(checksum(v),h[k,col])
        eq(compact(a['detail'][:,None])[:,0],a['trace'][:,0])
        more,when=verify_panel(names,env[i],policies[i],a['records'],a['trace'])
        extras.append(more);clock.append(when);days.append(a['records'])
        total+=int(a['direct'].item())
        report[str(i)]={'chips':[str(d['device']) for d in runs],'digest':checks,
             'full_tape_sha256':[row[3].tobytes().hex() for row in h],
             'seconds':[d['times'].sum(0).tolist() for d in runs]}
        print('paired, physically reconstructed',i+1,flush=True)
    npz(root,'scored.npz',records=np.stack(days),extra=np.stack(extras),columns=np.asarray(AUX),turns=np.stack(clock))
    save(root,'cross.json',dict(panels=report,ordered_tape_fields=total,byte_count=4*total,
         arrays=units,blocks=REPS*WORLDS//BATCH,attempts=REPS*ARMS*WORLDS*ATTEMPTS,
         worlds=REPS*WORLDS,design=base))
    print('matched arrays',units,'full detail comparisons per device',total,'attempts',REPS*ARMS*WORLDS*ATTEMPTS)
if __name__=='__main__':verify(Path(sys.argv[1]).resolve())
