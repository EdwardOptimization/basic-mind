"""Structural invariants and independent book-keeping beyond the frozen analysis."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from design import CAPS, MATRIX_N, EXTENSION, T, HISTORY_N, CUT_N, DUEL_N, ORBIT_N, pooled,deep
from evolve import WORLDS,GENS,POP,SITES,schedule,start
from inference import C,DEN

def schedule_audit():
    assert (SITES,GENS,POP,WORLDS)==(4,128,128,16)
    assert CAPS==[1,4,16,64,128,256] and HISTORY_N==1024 and CUT_N==128
    assert (MATRIX_N,EXTENSION,DUEL_N,ORBIT_N)==(256,640,128,192)
    ids=set()
    for site in range(1,SITES+1):
        assert start(site).view('i1').min()>=-64 and start(site).view('i1').max()<=63
        for g in range(GENS):
            indices,spec=schedule(site,g)
            assert np.all(np.sort(indices,axis=1)==np.arange(POP))
            assert spec.shape==(16,32,4)
            assert np.all(spec[:,:,1]==np.repeat(np.arange(5),[1,1,2,4,8])[:,None])
            assert np.all(np.sort(spec[:,:,3].reshape(4,4,-1),axis=1)==np.array([4,16,64,256])[None,:,None])
            ids.update(map(int,spec[:,0,0]))
    assert len(ids)==SITES*GENS*WORLDS and min(ids)>=1120000000 and max(ids)<1130000000
    assert np.array_equal(np.array([0,2,4,6,7,8]),np.log2(CAPS))
    assert np.allclose(C/DEN,np.linalg.pinv(np.column_stack([np.ones(6),np.log2(CAPS)]))[1],rtol=1e-14,atol=1e-14)
    return len(ids)

def science_check(scores):
    rows=json.loads(scores['tests.json']);g=json.loads(scores['graduation.json'])
    order=sorted(rows,key=lambda r:r['p'])
    assert len(rows)==g['family']==101
    assert sum(r['required'] for r in rows)==g['required']==58
    keys=set()
    for i,r in enumerate(order):
        keys.add(r['name'])
        assert r['n']==r['wins']+r['ties']+r['losses']
        assert r['n'] in (128,192,256,896,1024) and 0<r['p']<=1
        adj=min(1,max((len(rows)-j)*k['p'] for j,k in enumerate(order[:i+1])))
        assert adj==r['holm'] and bool(r['pass'])==(r['effect']>0 and adj<.05)
    assert len(keys)==len(rows)
    assert g['holm_hits']==sum(r['pass'] for r in rows)
    assert g['required_hits']==sum(r['required'] and r['pass'] for r in rows)
    shape=g['morphology']['B'];n=shape['means']
    assert shape['all']==(n[0]<10 and n[4]>=96 and shape['peaks'][4]>=140)
    assert g['science_conjunction']==(shape['all'] and all(r['pass'] for r in rows if r['required']))
    return g

def trials(y,p,base=1150000000):
    for name in ('B','A'):
        assert y[name].shape==(5,6,256)
        assert y[name+'_deep'].shape==(2,3,640)
        for m in (3,4):
            v=deep(y,name,m)
            assert np.all(v['history']==m)
            assert np.all(v['stamp']==np.arange(896)+base)
        u=y[name]
        assert not np.any(u['hard'][0]) and not np.any(u['acid'][:2])
        assert np.all((u['muscles_at_peak']>=1)&(u['muscles_at_peak']<=16))
        assert np.all(u['edges_at_peak']<=16*u['peak'])
        assert np.all(u['receptor_count']<=np.minimum(u['peak'],160))
        assert np.all(u['path_bands']<=u['peak_bands'])
        assert np.all(u['peak_bands']<=6)
        assert np.all(u['cell_ticks']>=u['steps'])
        assert np.all(u['cell_ticks']<=u['peak']*u['steps'])
        assert not (u[:,0]['links']|u[:,0]['births']|u[:,0]['deaths']).any()
    for name in ('solo','pvp'):
        m=pooled(y,name)
        assert len(np.unique(m['stamp']))==HISTORY_N and len(m)==HISTORY_N
        assert np.array_equal(m['first_steps'],np.minimum(m['steps'],384))
        assert np.all(m['history']==np.resize([3,4],len(m)))
        assert np.all(m['hard']>=m['first_hard']) and np.all(m['acid']>=m['first_acid'])
        assert np.all(p[name]['seed']==m['stamp'][:CUT_N])
        assert np.all(y[name]['peak'][8:10]==1)
        if name=='pvp':
            focus=p[name]['focus']
            for mode in (3,4):
                ix=p[name]['mode'][0]==mode
                assert np.all(np.bincount(focus[0,ix],minlength=4)==CUT_N//8)
            dna=p[name]['dna']
            rivals=np.arange(4)[None]!=focus[0,:,None]
            assert np.all(dna[:,rivals]==dna[0,rivals])
    assert np.array_equal(y['A']['stamp'],y['B']['stamp'])
    return True
