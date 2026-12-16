"""External assignment of immutable trial streams, including the mixed shoal."""
from panels import *
from evolve import rand
import re
MATRIX=128
DEEP=544
CORE=96
HISTORY=512
LARGER=224
ORBIT=128
T=768
EXTRA=[0,3,4,5,12,13,22,25,27,32,33]
REEF=[3,4]

def bins(dnas,base,nm=MATRIX,nd=DEEP,cn=CORE,ln=LARGER,hn=HISTORY,on=ORBIT):
    B,A,U=dnas
    assert 0<nm<=nd and 0<cn<=ln<=hn and nd<10000 and hn<10000 and on<10000
    plans={}
    # Common random numbers at every capacity and both genomes.
    for tag,g in [('B',B),('A',A)]:
        plans[tag]=np.stack([tasks(g,base,nm,w,caps=CAPS)[0] for w in range(5)])
    plans['deep']=np.stack([tasks(B,base+nm,nd-nm,w,caps=(16,64,256))[0] for w in REEF])
    plans['orbit']=tasks(B,base+10000,on,0,tests=[0,1,2],orbit=1)[:,0]
    for players,name,addr in [(1,'solo',20000),(4,'pvp',30000)]:
        for key,off,n,tests in [(name,0,cn,list(range(len(ACTIONS)))),
                                (name+'_more',cn,ln-cn,EXTRA),
                                (name+'_rest',ln,hn-ln,[0])]:
            a=tasks(B,base+addr+off,n,REEF,players,tests=tests)[:,0]
            j=np.arange(n);seat=a[0]['focus']
            if players==4:
                # Focal seats cycle independently of reef. Opponents are fixed across interventions.
                a['dna'][:,j,(seat+2)%4]=A
                a['dna'][:,j,(seat+3)%4]=U
            if off==0:
                a['dna'][8,j,seat]=U
                a['dna'][7,j,seat]=((rand(base+40000+players,(n,96))>>25).astype('i2')-64).astype('i1').view('u1')
            plans[key]=a
    return plans

def simulate(so,plans,threads=16):
    order=np.concatenate([v.ravel() for v in plans.values()])
    shuffle=np.argsort(rand(14762813,len(order)),kind='stable')
    tic=time.monotonic()
    ledger=evaluate(so,order[shuffle],threads)[np.argsort(shuffle)]
    y={};i=0
    for name,v in plans.items():
        y[name]=ledger[i:i+v.size].reshape(v.shape)
        i+=v.size
    assert i==len(ledger)
    return y,time.monotonic()-tic

def tape(y):return b''.join(a.tobytes() for a in y.values())
def load(raw,plans):
    a=np.frombuffer(raw,dtype=DT)
    k=0;v={}
    for name,p in plans.items():
        v[name]=a[k:k+p.size].reshape(p.shape);k+=p.size
    assert len(a)==k
    return v

def group(y,tag,ix=0,limit=None):
    a=[y[tag][ix]]
    if ix in EXTRA:a.append(y[tag+'_more'][EXTRA.index(ix)])
    if ix==0:a.append(y[tag+'_rest'][0])
    return np.concatenate(a)[:limit]
def deep(y,w):
    return np.concatenate([y['B'][w,[2,3,5]],y['deep'][w-3]],axis=1)

def audit(y,plans):
    forks={}
    src=(HERE/'world2d.hpp').read_text()
    poison=int(re.search(r'POISON=(\d+)',src).group(1))
    for name,v in y.items():
        a=plans[name]
        assert np.array_equal(v['history'],a['mode']) and np.array_equal(v['stamp'],a['seed'])
        assert np.array_equal(v['alive'],v['energy']>0)
        assert np.array_equal(v['R'],np.maximum(0,v['energy']-131072))
        assert np.array_equal(v['rent'],v['expend'])
        assert np.array_equal(v['toxic_cost'],v['sour']*550+v['acid']*poison+v['burn'])
        net=v['paid']-v['rent']-v['hurt']-v['motor']-4*v['steps']-v['toxic_cost']
        assert np.array_equal(np.maximum(0,131072+net),v['energy']),name
        assert np.all((v['steps']>0)&(v['steps']<=T))
        assert np.all(v['terminal_n']==1+v['births']-v['deaths'])
        assert np.all(v['peak']<=a['cap']) and np.all(v['peak_units']<=16)
        assert np.array_equal(v['cell_ticks'],sum(v['epoch'+(str(i) if i else '')] for i in range(8)))
        assert np.array_equal(v['hard'],v['unloaded'])
        assert np.all(v['probe_bigger']==0)
        assert np.array_equal(v['queue_ticks'],np.where(a['mode']<2,0,v['steps']))
        for delay in ['tds','tda']:
            assert np.all(np.where(a['mode']<2,v[delay]==0,(v[delay]>=1)&(v[delay]<=3)))
        if name in ('A','B','deep'):
            cc=CAPS if name!='deep' else (16,64,256)
            assert np.all(v['peak']>=1)
            for i in range(v.shape[0]):
                for j in range(1,len(cc)):
                    # Before the smaller bound could bind nothing can depend on its value.
                    mask=v[i,j]['peak']<cc[j-1]
                    assert v[i,j][mask].tobytes()==v[i,j-1][mask].tobytes()
        if name in ('solo','pvp','orbit'):
            cuts=[1,2,10] if name!='orbit' else [1,2]
            for j in cuts:
                for key in ('head_lo','head_hi'):assert np.array_equal(v[key][0],v[key][j])
            forks[name]=dict(through_192=int(len(cuts)*(v['steps'][0]>=192).sum()))
            if name!='orbit':
                for key in ('cal_b','cal_h','cal_lo','cal_hi'):
                    assert np.array_equal(v[key][0],v[key][33])
                for j in (5,22,24,32):
                    for key in ('anchor0','anchor1','first_e','first_hard','first_acid','first_broken'):
                        assert np.array_equal(v[key][0],v[key][j]),(key,j)
                forks[name]['through_384']=int(4*(v['steps'][0]>=384).sum())
        if name.endswith('_more'):
            for key in ("cal_b","cal_h","cal_lo","cal_hi"):assert np.array_equal(v[key][0],v[key][EXTRA.index(33)])
            for j in (5,22,32):
                for key in ('anchor0','anchor1','first_e','first_hard','first_acid','first_broken'):
                    assert np.array_equal(v[key][0],v[key][EXTRA.index(j)]),(key,j)
    return dict(fork_prefixes=forks,energy_delta=0,report_items=sum(x.size for x in y.values()),
                scheduled_births=sum(int(x['players'].sum()) for x in plans.values()))
