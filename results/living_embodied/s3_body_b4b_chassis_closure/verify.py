"""Run from the B4b directory. Execute directly with the requested Python environment."""
from pathlib import Path
import os,sys,subprocess
root=Path(__file__).resolve().parent
os.chdir(root)
cache=root/'.cache'
cache.mkdir(exist_ok=True)
if not __debug__:raise RuntimeError('assertions required')
if os.environ.get('B4b_VERIFY')!=str(root):
    os.execv('/bin/bash',['bash','-ec','source ./env.sh; export B4b_VERIFY="$PWD"; exec "$P" -Bu verify.py'])
def main():
    def hashes(*names):
        for name in names:subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
    hashes('initial','champion','freeze','release','exam','archive')
    for target in ([],['gpu']):subprocess.run(['bash','build.sh',*target],check=True)
    import gate,fixtures,gpu_gate,native_gate,independent,trajectory,selection,exam,sealed,json,numpy as np
    assert json.loads(Path('results/gate.json').read_text())==gate.gate()
    fixtures.make(True)
    native_gate.run(True)
    checks=gpu_gate.fixtures()
    gate.parity(checks)
    assert checks==json.loads(Path('results/parity.json').read_text())
    print('Gate and native controls PASS')
    pool=independent.updates()
    assert pool.tobytes()==selection.reconstruct().tobytes()
    independent.check_selection(pool)
    trajectory.write(True)
    print('Independent PGPE replay 600/600 PASS')
    winners,indices,fit=selection.select(pool,True)
    assert winners.tobytes()==selection.champions().tobytes()
    for i,name in enumerate(selection.names):
        line=' '.join(['*',name,selection.labels[indices[i]],str(fit[i,indices[i]]),gate.sha('raw/'+name+'.bin')])
        assert line in Path('LOCK.md').read_text().splitlines()
    assert selection.post(winners)==json.loads(Path('results/post.json').read_text())
    print('Selection replay 1152/1152 PASS')
    sealed.check()
    exam.exam(sealed.bodies,True)
    independent.check_stats(sealed.bodies)
    total=0
    for f in Path('raw').glob('exam_*.npz'):
        with np.load(f) as r:
            for k in r:
                if k.startswith('hash_'):continue
                total+=int(np.prod(r[k].shape[:-1]))
                assert r[k][...,29].sum()==(0 if k=='sham' else 12000*np.prod(r[k].shape[:-1]))
    assert total==4608
    size=sum(p.stat().st_size for p in Path('raw').rglob('*') if p.is_file())
    assert size<15_000_000
    hashes('initial','champion','freeze','release','exam','archive')
    print('Blind replay',total,'PASS, exact signed ranks + Holm 72/72 PASS, raw bytes',size)
    print('B4b VERIFY PASS')
if __name__=='__main__':main()
