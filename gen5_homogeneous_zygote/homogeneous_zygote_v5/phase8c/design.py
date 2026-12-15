"""One paired design for all arms. Sea/colony assignment is outside the organism."""
from panels import *
from evolve import rand
MATRIX_N=256
EXTENSION=640
CUT_N=128
ORBIT_N=192
DUEL_N=128
HISTORY_N=1024
T=768

def layout(dnas,base,mn=MATRIX_N,cn=CUT_N,on=ORBIT_N,dn=DUEL_N,hn=HISTORY_N):
    B,A,U=dnas
    plans={}
    for tag,dna in [('B',B),('A',A)]:
        plans[tag]=np.stack([tasks(dna,base,mn,m,caps=CAPS)[0] for m in range(5)])
        plans[tag+'_deep']=np.stack([tasks(dna,base+mn,EXTENSION,m,caps=(16,64,256))[0] for m in (3,4)])
    for name,players,offset in [('solo',1,10000),('pvp',4,20000)]:
        tests=list(range(len(ACTIONS)))
        a=tasks(B,base+offset,cn,[3,4],players,tests=tests)[:,0]
        substitute=np.arange(cn)
        for row,newborn in [(8,U),(7,((rand(base+50000+players,(cn,80))>>25).astype(np.int16)-64).astype('i1').view('u1'))]:
            a[row]['dna'][substitute,a[row]['focus']]=newborn
        extra=a[0].copy()
        extra['dna'][substitute,extra['focus']]=A
        plans[name]=np.concatenate([a,extra[None]],axis=0)
        assert hn>=cn
        plans[name+'_extra']=tasks(B,base+offset+cn,hn-cn,[3,4],players)[0,0]
    plans['orbit']=tasks(B,base+30000,on,[0],tests=[0,1,2],orbit=1)[:,0]
    a=tasks(B,base+40000,dn,[3,4],4,tests=(0,0))[:,0]
    a['all']=1
    for i in range(dn):
        side=np.roll([0,1,0,1],i%2) if (i//2)%2==0 else np.roll([0,0,1,1],(i//4)%4)
        for r in range(2):a[r,i]['dna']=np.stack([dnas[t^r] for t in side])
    plans['duel']=a
    return plans

def simulate(so,plans,threads):
    order=np.concatenate([v.ravel() for v in plans.values()])
    # Deal heavy and light scenes across workers, with an identical input stream per world.
    shuffle=np.argsort(rand(23088513,len(order)),kind='stable')
    tic=time.monotonic()
    ledger=evaluate(so,order[shuffle],threads,all_seats=True)[np.argsort(shuffle)]
    y={};i=0
    for name,v in plans.items():
        n=v.size
        y[name]=ledger[i:i+n].reshape(v.shape+(4,)) if name=='duel' else ledger[i+np.arange(n),v['focus'].ravel()].reshape(v.shape)
        i+=n
    assert i==len(ledger)
    secs=time.monotonic()-tic
    return y,secs

def deep(y,tag,w):
    return np.concatenate([y[tag][w,[2,3,5]],y[tag+'_deep'][w-3]],axis=1)
def pooled(v,name):return np.concatenate([v[name][0],v[name+'_extra']])
def matchup(dnas,plans,Y):
    s=plans['duel']['dna'];assert not np.array_equal(dnas[0],dnas[1])
    side=(s==dnas[0]).all(-1)
    assert np.all(side.sum(0)==1) and np.all(side.sum(-1)==2)
    return [np.where(which,Y['duel']['R'],0).sum((0,2))/4 for which in [side,~side]]

def tape(y):return b''.join(a.tobytes() for a in y.values())
def load(raw,plans):
    a=np.frombuffer(raw,dtype=DT)
    k=0;v={}
    for name,p in plans.items():
        shape=p.shape+(4,) if name=='duel' else p.shape
        n=int(np.prod(shape))
        v[name]=a[k:k+n].reshape(shape);k+=n
    assert len(a)==k
    return v

def audit(y,plans):
    delta={}
    for name,v in y.items():
        a=plans[name]
        m=a['mode'];seed=a['seed']
        if name=='duel':m=m[:,:,None];seed=seed[:,:,None]
        assert np.all(v['history']==m) and np.all(v['stamp']==seed)
        assert np.all(v['alive']==(v['energy']>0))
        assert np.all(v['R']==np.maximum(0,v['energy']-41000))
        assert np.all((v['steps']>0)&(v['steps']<=T))
        assert np.all(v['terminal_n']==1+v['births']-v['deaths'])
        assert np.all(v['peak']<=256) and np.all(v['peak_units']<=16)
        assert np.array_equal(v['cell_ticks'],sum(v['epoch'+(str(i) if i else '')] for i in range(8)))
        if name.endswith('_deep'):
            assert np.all(v['peak']<=np.array([16,64,256])[None,:,None])
            for h in range(2):
                for j in (1,2):
                    mask=v['peak'][h,j]<(16,64)[j-1]
                    assert v[h,j][mask].tobytes()==v[h,j-1][mask].tobytes()
        if name in ('A','B'):
            assert np.all(v['peak']<=np.array(CAPS)[None,:,None])
            assert np.all(v['peak']>=1)
            for i in range(5):
                for j in range(1,6):
                    # Capacity is inert unless it is encountered.
                    mask=v['peak'][i,j]<CAPS[j-1]
                    assert v[i,j][mask].tobytes()==v[i,j-1][mask].tobytes()
        if name in ('solo','pvp','orbit'):
            cuts=[1,2,10] if name!='orbit' else [1,2]
            for j in cuts:
                for key in ('head_lo','head_hi'):assert np.array_equal(v[key][0],v[key][j])
            delta[name]=int(len(cuts)*(v['steps'][0]>=192).sum())
    return dict(fork_prefixes=delta,report_items=sum(x.size for x in y.values()),scenes=sum(x.size for x in plans.values()),scheduled_births=sum(int(x['players'].sum()) for x in plans.values()))
