"""Exit 2 for an audited development stop, 1 for broken evidence."""
import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
if not sys.flags.dont_write_bytecode or os.environ.get('E1B_AUDIT_ENV')!='1':
    os.environ['E1B_AUDIT_ENV']='1'
    os.execv('/bin/bash',['bash','-c','source env.sh; exec "$1" -B verify.py','verify',sys.executable])
assert __debug__
from isolate import guard
guard()
import hashlib,json,re,csv
import numpy as np
from audit_data import compute,sha,rows,fields,arms,seeds
from lineage import check_lineage,equal
from sim import run,lib
import mujoco

def evidence():
    assert mujoco.__version__=='4.0.0' and lib.workers()==24
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['OMP_THREAD_LIMIT']=='24'
    assert sha('../l1b_living_quadruped/raw/warm.pt')=='d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d'
    for name in ['raw/pretrain.sha256','raw/predev.sha256','checksums.sha256']:
        files=set()
        for line in Path(name).read_text().splitlines():
            digest,file=line.split(None,1)
            assert file not in files and Path(file).resolve().is_relative_to(Path.cwd())
            files.add(file)
            assert sha(file)==digest,file
        if name=='checksums.sha256':
            actual={str(p) for p in Path('.').rglob('*') if p.is_file() and p.parts[0] not in ('tmp','.cache','__pycache__','checksums.sha256')}
            assert files==actual,files^actual
    core=Path('core.hpp').read_text()
    assert not re.search(r'(?i)torque|qfrc|actuator|mjData|mjModel|gear|mask|seed|\bcap\b|w_best|if\s*\([^)]*\b(speed|td|v|mean)\b|\bc\s*-\s*w\b',core)
    for f in 'core.hpp native.cpp prepare.py sim.py policy.py evolve.py validate.py development.py'.split():
        code=Path(f).read_text()
        assert not re.search(r'healthy_basis|\bsynergy_stream\b|import common|from common|\bGate\b|\b(svd|eigh|backward|autograd|w_best)\b|%\s*35\b|\b60[1-9]\b|\b61[0-6]\b',code),f
    assert 'mjCONE_ELLIPTIC' in Path('native.cpp').read_text()
    for name in ['common.py','synergy_stream.py','raw/healthy_basis.npz']:
        try:
            sys.audit('open',str(Path('../l1e_lowdim_synergy_stream')/name),'r',0)
        except PermissionError:
            continue
        raise AssertionError(name)
    assert set(json.loads(Path('raw/hand_hashes.json').read_text()))=={'common.py','synergy_stream.py','raw/healthy_basis.npz'}

def reproduce():
    for mode,arm in enumerate(('EvoDNA','Explore-Frozen','Frozen-Base','RandomDNA')):
        a=np.load(f'raw/{arm}.npz')
        d=a['dna']
        if mode<3: m,t=run(d,seeds,mode=mode,trace=True)
        else:
            data=[run(g,[s],trace=True) for g,s in zip(d,seeds)]
            m,t=(np.concatenate(x,axis=1) for x in zip(*data))
        equal(np.delete(m[0],15,axis=1),np.delete(a["metrics"],15,axis=1))
        equal(np.delete(t[0],8,axis=2),np.delete(a["trace"],8,axis=2))

def main():
    evidence()
    tables,result=compute()
    assert result==json.loads(Path('results/audit.json').read_text())
    assert result['symmetry']['double_check']<1e-6
    assert result['lineage']==check_lineage(deep=True)
    with open('results/dev_summary.csv') as f:
        reader=csv.reader(f)
        assert next(reader)==['arm','seed',*fields,'scored_pure','scored_pure_caps','scored_late','scored_early','scored_caps','scored_damage','climb']
        for got,expected in zip(reader,rows(tables),strict=True):
            assert got[0]==expected[0]
            equal(np.asarray(got[1:],float),expected[1:])
    reproduce()
    print('PASS: files, physics, lineage, prefix, control traces, safety and endpoint recomputation')
    for group in ('gate1','gate2'):
        print(group,'failed',[k for k,v in result[group].items() if not v['passed']])
    if not result['passed']:
        assert not Path('LOCK.md').exists() and not Path('raw/evo_dna.npz').exists()
        assert not any(any(w in p.name.lower() for w in ['hex12','formal','contrasts','unseen_rear']) for p in Path('.').rglob('*'))
        print('STOP at development gate')
        return 2
    raise RuntimeError("Formal audit pending")

if __name__=='__main__': sys.exit(main())
