"""Validate all factual observations and accounting independently from the examiner."""
from pin import SRC,OUT
from protocol import RB
import csv, re
import numpy as np
DOM=('H1','H2','H3')
ARMS="B1 B4 B16 B64 B256 A1 A16 A64 A256 Unicell-Evo Plasticity-Off NoSynapse-Clamp NoDiff-Clamp StopRate-Clamp Random-80B Scratch-Learner Phase8B-16B-Ref".split()
CAPS=(1,4,16,64,256,1,16,64,256,1,256,256,256,256,256,0,8)
N=256
def layout(key,ending,hashes):
    text=(SRC/'examine.cpp').read_text()
    names=re.search("enum "+key+r" *\{(.+?),"+ending,text,re.S)[1].replace('\n','').replace(' ','').split(',')
    return np.dtype([(k,'<f8') for k in names]+[(k,'V32') for k in hashes])
DT=layout("Field","fcount",('sha','state','neutral'))
ST=layout("Channel","nchannels",())
OLD=("domain_id uid arm round_id inputs outputs active live broken starved solved issued integrated "
      "consumed foods rent energy joins drops divisions losses N edges internal receptors effectors peak "
      "impulse passes taps level max_level limit_value delayin delayout participation relative_entropy "
      "adult_bytes adult_values cell_payload edge_payload plastic_moves ticks_total concentration effort "
      "temp_flux rewired cue openness work cell_time link_time").split()+[f'half{i}' for i in range(8)]
LEGACY=np.dtype([(k,'<f8') for k in OLD]+[('sha','V32')])
def load(folder=OUT):
    fresh=np.memmap(folder/'panel.bin',dtype=DT,mode='r',shape=(3,N,16,33)).view(np.recarray)
    legacy=np.memmap(RB/'assay/panel.bin',dtype=LEGACY,mode='r',shape=(3,N,7,33)).view(np.recarray)
    steps=np.memmap(folder/'telemetry.bin',dtype=ST,mode='r').view(np.recarray)
    return fresh,legacy,steps

def validate(x,z,w):
    assert DT.itemsize==616 and ST.itemsize==200 and LEGACY.itemsize==512
    assert x.nbytes==(OUT/'panel.bin').stat().st_size and w.nbytes==(OUT/'telemetry.bin').stat().st_size
    assert np.isfinite(x.view('<f8').reshape(-1,77)[:,:65]).all()
    assert np.isfinite(w.view('<f8')).all()
    ref=list(csv.DictReader((RB/'score/outcomes.csv').open()))
    unchanged=0
    for j,dom in enumerate(DOM):
        u=x[j]
        g=z[j,:,0]
        assert np.all(u.uid==81000000+j*1000000+np.arange(N)[:,None,None])
        assert np.array_equal(u.uid[:,0],g.uid) and np.all(g.arm==0)
        assert np.all(u.arm==np.arange(16)[None,:,None]) and np.all(u.round_id==np.arange(33))
        assert np.all(u.inputs==(16,14,19)[j]) and np.all(u.outputs==(3,2,4)[j])
        orig=next(r for r in ref if r['arm']=='Evolved-G' and r['domain']==dom)
        for name,val in {'passed_rounds':g.solved.sum(),'broke':g.broken[:,-1].sum(),
                         'ever':g.solved.any(1).sum(),'broken_after_pass':g.broken[g.solved.any(1),-1].sum(),
                         'starved':g.starved[:,-1].sum(),'issued':g.issued.sum()}.items():
            assert int(orig[name])==val,(dom,name)
        fresh=u[:,15];past=z[j,:,6]
        for field in set(DT.names)&set(LEGACY.names)-{'arm','effort'}:
            if field in ('N','edges','internal','receptors','effectors','joins','drops','losses','divisions','cell_time','link_time'): continue
            assert fresh[field].tobytes()==past[field].tobytes(),(dom,field)
        assert np.array_equal(fresh.effort,past.effort)
        unchanged+=fresh.size
        assert np.all(u.active[:,:,0]==1) and np.array_equal(u.active[:,:,1:],u.live[:,:,:-1])
        assert np.all(u.live+u.broken+u.starved==1) and np.all(u.solved<=u.live)
        assert np.all(u.solved==((u.passes>0)&(u.live==1)))
        assert np.all(np.diff(u.broken,axis=-1)>=0) and np.all(np.diff(u.starved,axis=-1)>=0)
        assert np.all(u.issued[u.live==1]==64) and np.all(u.issued[u.active==0]==0)
        assert np.all(u.issued[u.active==1]>=1) and np.all(u.issued<=64)
        assert np.array_equal(u.ticks_total,np.cumsum(u.issued,axis=2))
        assert np.array_equal(u.energy>0,u.live==1)
        assert np.all(u.consumed==u.rent+8*u.issued+u.effort)
        balance=131072+np.cumsum(u.foods-u.consumed,axis=2)
        assert np.all(u.energy[u.live==1]==balance[u.live==1])
        assert np.all((balance<=0)&(u.broken==0)==(u.starved==1))
        assert np.all((u.peak>u.limit_value)==((u.broken==1)&(u.active==1)))
        assert np.all(u.integrated==u.due_substeps*u.issued-(u.due_substeps-u.timing)*(u.active*u.broken))
        assert np.all((u.first_hit>0)==(u.passes>0)) and np.all(u.after_hit==np.maximum(u.passes-1,0))
        assert np.all(u.rewired==((j==2)&(u.round_id>=16))*u.active)
        assert not np.any(u.neutral_fork[:,[i for i in range(16) if i!=4]])
        if j==2:assert not u.neutral_fork.any()
        for a in range(15):
            y=u[:,a]
            assert np.all(y.edges==y.internal+y.receptors+y.effectors)
            assert np.all(y.edges==np.cumsum(y.joins-y.drops,axis=1)*y.active)
            assert np.all(y.N==(1+np.cumsum(y.divisions-y.losses,axis=1))*y.active)
            assert np.all(y.rent==3*y.cell_time+y.blocks+320*y.divisions+5*y.joins)
            assert np.all((y.N>=y.active)&(y.N<=y.peak_n)&(y.peak_n<=CAPS[a]))
            assert np.all(y.max_inputs<=y.inputs) and np.all(y.used_axes<=y.outputs)
            assert np.all(y.max_units<=16)
        assert not u[:,10].changed.any()
    main=x[:,:,4]
    idx=((w.world.astype(int)//1000000-81)*256+w.world.astype(int)%1000000)*33+w.trial.astype(int)
    assert len(w)==main.issued.sum() and np.all(np.diff(idx)>=0)
    count=main.issued.ravel().astype(int)
    assert np.array_equal(np.bincount(idx,minlength=main.size),count)
    assert np.array_equal(w.tick,np.arange(len(w))-np.repeat(np.cumsum(count)-count,count))
    for src,end in [(w.actual_sub,main.integrated),(w.goal,main.passes),(w.net_in,main.foods-main.consumed),
                    (w.fractured,main.active*main.broken),(w.population,main.cell_time)]:
        assert np.array_equal(np.bincount(idx,src,minlength=main.size),end.ravel())
    assert np.all((w.max_force>w.safety)==(w.fractured==1))
    assert np.all(w.reserve>0) and np.all(w.reserve[np.flatnonzero(w.trial+w.tick==0)]==131072)
    adj=w.world[1:]==w.world[:-1]
    assert np.all((w.reserve+w.net_in)[:-1][adj]==w.reserve[1:][adj])
    return dict(new_rows=x.size,legacy_rows=z[:,:,0].size,scratch_matched=unchanged,
                scratch_active_hashes=int(x[:,:,15].active.sum()),trace_count=int(x.active.sum()),
                commands=int(x.issued.sum()),mujoco_substeps=int(x[:2].integrated.sum()),
                mimo_ticks=int(x[2].integrated.sum()),neutral_substeps=int(x.neutral_ticks.sum()),
                b256_ticks=len(w),factual_bytes=x.nbytes+w.nbytes)
if __name__=='__main__':
    x,z,w=load()
    for j in range(3):
        for a in [0,1,2,3,4,8,9,10,11,12,13,14,15]:
            u=x[j,:,a]
            print(DOM[j],ARMS[a],*[int(k) for k in (u.solved.sum(),u.solved.any(1).sum(),u.broken[:,-1].sum(),u.starved[:,-1].sum(),u.peak_n.max(),u.neutral_fork.sum())])
    print(validate(x,z,w))
