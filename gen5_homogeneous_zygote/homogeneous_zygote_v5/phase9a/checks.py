"""Independent checks of addresses, estimands, event accounting and the gate."""
import hashlib, json
from collections import Counter
import numpy as np
from design import (CAPS, MATRIX, DEEP, T, CORE, HISTORY, LARGER, EXTRA, ORBIT,
                    ACTIONS, group, deep, bins, load, audit)
from evolve import WORLDS,GENS,POP,SITES,schedule,start
from inference import C,DEN
from pin import OUT
from fixtures import DEV, DEV_BASE, get

def schedule_audit():
    assert (SITES,GENS,POP,WORLDS)==(4,128,128,16)
    assert CAPS==[1,4,16,64,128,256] and HISTORY==512 and CORE==96
    assert (MATRIX,DEEP,ORBIT,LARGER,T)==(128,544,128,224,768)
    addresses=set()
    for site in range(1,SITES+1):
        initial=start(site).view('i1')
        assert initial.min()>=-64 and initial.max()<=63
        # The true random founders must be independent of the mechanical fixtures.
        assert not np.any((initial==np.fromfile(DEV/'candidate.bin','i1')).all(1))
        for g in range(GENS):
            indices,spec=schedule(site,g)
            assert np.all(np.sort(indices,axis=1)==np.arange(POP))
            assert spec.shape==(16,32,4)
            assert np.all(spec[:,:,0]==1220000000+site*100000+g*128+np.arange(16)[:,None])
            assert np.all(spec[:,:,1]==np.repeat(np.arange(5),[1,1,2,4,8])[:,None])
            assert np.all(np.sort(spec[:,:,3].reshape(4,4,-1),axis=1)==np.array([4,16,64,256])[None,:,None])
            addresses.update(map(int,spec[:,0,0]))
    assert len(addresses)==SITES*GENS*WORLDS and min(addresses)>=1220000000 and max(addresses)<1230000000
    assert np.allclose(C/DEN,np.linalg.pinv(np.column_stack([np.ones(6),np.log2(CAPS)]))[1],rtol=1e-14,atol=1e-14)
    _,z=schedule(0,GENS,32,256)
    assert np.all(z[:,:,0]==1230000000+np.arange(256)[:,None])
    return len(addresses)

def science_check(scores):
    rows=json.loads(scores['tests.json'])
    g=json.loads(scores['graduation.json'])
    sw=json.loads(scores['switch.json'])
    assert len(rows)==g['family']==157 and g['required']==92
    counts=Counter(r['block'] for r in rows if r['required'])
    assert counts==dict(senses=7,spectrum=16,tissue=14,stop=10,delay=6,cable=16,adaptation=8,B_scaling=12,B_interaction=3)
    order=sorted(rows,key=lambda r:r['p'])
    assert len({r['name'] for r in order})==len(order)
    corrected=np.minimum(1.,np.maximum.accumulate(np.arange(len(order),0,-1)*np.array([r['p'] for r in order])))
    for r,q in zip(order,corrected):
        assert r['n']==r['wins']+r['ties']+r['losses']
        assert r['n'] in (96,128,224,256,512,544) and 0<r['p']<=1
        assert q==r['holm'] and bool(r['pass'])==bool(r['effect']>0 and q<.05)
        if 'n0' in r:
            if min(r['n0'],r['n1'])>0:
                delta=r['broken0']/r['n0']-r['broken1']/r['n1']
                assert abs(r['effect']-delta)<1e-12
            else: assert not r['pass']
    for k,b in g['blocks'].items():
        missing=[r['name'] for r in rows if r['required'] and r['block']==k and not r['pass']]
        assert b['total']==counts[k] and b['all']==(not missing)
        assert b['missing']==missing and b['passed']==counts[k]-len(missing)
    assert g['holm_hits']==sum(r['pass'] for r in rows)
    assert g['required_hits']==sum(r['required'] and r['pass'] for r in rows)
    shape=g['morphology']['B']
    n=shape['N768']
    assert shape['passed']==(n[0]<8 and shape['alive'][0]==128 and n[4]>=96 and shape['peak'][4]>=140)
    sc=0
    for w in sw['units']:
        s=[r for r in rows if r['name'].startswith(w['label']+'/')]
        assert len(s)==3
        sc+=int(all(i['pass'] for i in s) and min(w['lower'])>0)
    assert sc==g['switch_joint']==sw['joint_hits']
    assert g['science_conjunction']==(shape['passed'] and g['required_hits']==92 and sc>=4)
    return g

def trials(y,p,base):
    out=audit(y,p)
    assert (out['report_items'],out['scheduled_births'])==(20480,35360)
    assert np.all(y['A']['stamp']==y['B']['stamp'])
    for name in ('B','A'):
        u=y[name]
        assert u.shape==(5,6,128)
        for w in (3,4):
            a=deep(y,w)
            assert a.shape==(3,544) and np.all(a['history']==w)
            assert np.all(a['stamp']==np.arange(544)+base)
        assert not np.any(u['hard'][0]) and not np.any(u['acid'][:2]) and not np.any(u['broken'][0])
        assert np.all((u['muscles_at_peak']>=1)&(u['muscles_at_peak']<=16))
        assert np.all((u['edges_at_peak']>=0)&(u['edges_at_peak']<=16*u['peak']))
        assert np.all(u['receptor_count']<=np.minimum(u['peak'],160))
        assert np.all(u['path_bands']<=u['peak_bands']) and np.all(u['peak_bands']<=6)
        assert np.all(u['cell_ticks']>=u['steps'])
        assert np.all(u['cell_ticks']<=u['peak']*u['steps'])
        assert not (u[:,0]['links']|u[:,0]['births']|u[:,0]['deaths']).any()
    for name,off in [('solo',20000),('pvp',30000)]:
        m=group(y,name)
        assert np.array_equal(m['stamp'],base+off+np.arange(HISTORY))
        assert np.all(m['history']==np.resize([3,4],HISTORY))
        assert np.all(y[name]['peak'][8:10]==1)
        for e in range(len(ACTIONS)):
            z=group(y,name,e)
            assert len(z)==(512 if e==0 else 224 if e in EXTRA else 96)
            assert np.array_equal(z['first_steps'],np.minimum(z['steps'],384))
            assert np.all(z['stamp']==m['stamp'][:len(z)])
            assert np.all(z['post_gross']==z['energy']-z['first_e'])
            for field in ('broken','hard','acid','paid','cracks','sour'):
                assert np.all(z[field]>=z['first_'+field])
            for field,seg in [('hard','seg_h'),('acid','seg_a'),('broken','seg_b')]:
                assert np.array_equal(z['first_'+field],np.maximum.reduce([z[seg+(str(i) if i else '')] for i in range(4)]))
            if e in [22,23,24,32]:
                r=z[z['first_alive']>0]
                assert np.all(r['late_in']!=r['signed_in']) and np.all(r['late_out']!=r['signed_out'])
        if name=='pvp':
            for suffix in ('','_more','_rest'):
                pack=p[name+suffix]
                ix=pack['focus'][0]
                for w in (3,4):
                    assert np.all(np.bincount(ix[pack['mode'][0]==w],minlength=4)==len(ix)//8)
                rivals=np.arange(4)[None]!=ix[:,None]
                assert np.all(pack['dna'][:,rivals]==pack['dna'][0,rivals])
    return out

def dev_prefix():
    # The smaller development experiment is retained, including its failed criterion.
    # Verify that expanding the preselection panel preserved the entire 96-world prefix.
    from grades import grade
    g=np.fromfile(DEV/'candidate.bin','u1');p=bins([g,g,g],DEV_BASE)
    full=load((DEV/'preview.i64').read_bytes(),p)
    trials(full,p,DEV_BASE)
    ix=EXTRA.index(33)
    for n in ['solo_more','pvp_more']:p[n]=np.delete(p[n],ix,axis=0)
    small=load((DEV/'pilot96.i64').read_bytes(),p)
    for key in full:
        z=np.delete(full[key],ix,axis=0) if key.endswith('_more') else full[key]
        assert z.tobytes()==small[key].tobytes(),key
    old=get(DEV/'pilot96.graduation.json')
    assert old['required_hits']==91 and not old['science_conjunction']
    legacy={r['name']:r for r in get(DEV/'pilot96.tests.json')}
    for r in get(DEV/'tests.json'):
        if not r['name'].endswith('/PostCalibration'):
            prev=legacy[r['name']]
            for key in ('p','effect','se','n','wins','losses','ties'): assert prev[key]==r[key]
    return True
