"""Shared assay binding. No holdout addresses or checkpoint selection live here."""
from pathlib import Path
import ctypes as ct, time
import numpy as np
HERE=Path(__file__).resolve().parent
CAPS=[1,4,16,64,128,256]
ACTIONS='Natural-B Sensory-Zero Permuted-Live Monochrome Spectrum-Scrambled Mid-Life-Cycle Plasticity-Off Random-DNA Unicell-Evo Unicellular-Clamp NoSynapse-Clamp NoSynapse-Birth NoDiff-Clamp StopRate-Clamp MonoRef LightRef SingleBandRef LearnRef ShallowRef ForceOff MechanicsOff FullPushRef Rewire RewireFixed RewireCut NoForecast NoStretch NoBouton ConstantPins NoSigned FixedTissue FixedPlexus RewireJunction PostCalibration'.split()
def enum():
    src=(HERE/'trial.cpp').read_text()
    names=src.split('enum Field{')[1].split('};')[0]
    fields=[]
    for item in names.split(','):
        k=item.strip()
        if k=='columns':break
        if '=' in k:
            _,spec=k.split('=')
            base,n=spec.split('+')
            fields.extend(base+str(j) for j in range(1,int(n)+1))
        else:fields.append(k)
    return np.dtype([(k,'<i8') for k in fields])
DT=enum()
taskspec=np.dtype([(k,'<i4') for k in 'seed mode players focus test cap orbit all'.split()]+[('dna','u1',(4,96))])
def tasks(dna,seed,n,mode,players=1,tests=(0,),caps=(256,),orbit=0):
    a=np.zeros((len(tests),len(caps),n),dtype=taskspec)
    a['seed']=np.arange(n)+seed
    a['mode']=np.resize(mode,n);a['players']=players
    a['focus']=(np.arange(n)//2+np.arange(n))%players
    a['test']=np.array(tests)[:,None,None]
    a['cap']=np.array(caps)[:,None];a['orbit']=orbit;a['dna']=dna
    for j,test in enumerate(tests):
        if test in (8,9):a['cap'][j]=1
    return a
def evaluate(lib,a,threads=16,verbose=False,all_seats=False):
    f=ct.CDLL(str(Path(lib).resolve()))
    assert f.size_report()==DT.itemsize
    a=np.ascontiguousarray(a)
    out=np.zeros((a.size,4),DT)
    t=time.monotonic()
    n=f.evaluate_trials(ct.c_void_p(a.ctypes.data),ct.c_void_p(out.ctypes.data),a.size,threads)
    assert n==threads
    elapsed=time.monotonic()-t
    if verbose:print('tasks',a.size,'sec',round(elapsed,3),flush=True)
    if all_seats:return out.reshape(a.shape+(4,))
    return out[np.arange(a.size),a['focus'].ravel()].reshape(a.shape)
