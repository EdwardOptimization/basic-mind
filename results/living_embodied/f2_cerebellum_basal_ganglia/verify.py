#!/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
"""Verify archived F2 gate-1 run. 2=scientific stop, 1=integrity failure."""
import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError('Run without -O')
os.environ.update(OMP_NUM_THREADS='28',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  TMPDIR=str(Path('tmp').resolve()),PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(Path('tmp').resolve()))
import contextlib, gzip, json, subprocess,tempfile
import run,audit

def replay():
    with tempfile.TemporaryDirectory(dir='tmp') as scratch:
        dest=Path(scratch)/'replay.so'
        cmd=Path('build.sh').read_text().replace('-o stage.so','-o '+str(dest))
        subprocess.run(['bash','-c',cmd],check=True)
        assert dest.read_bytes()==Path('stage.so').read_bytes()
    counts={}
    for phase in (0,1):
        for test in (1,3):
            with contextlib.ExitStack() as stack:
                refs={}
                for t in run.types:
                    name=run.filename(phase,test,t)
                    reader=gzip.open if name.endswith('.gz') else open
                    refs[t]=stack.enter_context(reader(name,'rt'))
                    assert next(refs[t]).strip()==run.head(8 if test==1 else 6,phase)[t]
                n=0
                for t,line in run.evaluate(test,phase):
                    ref=next(refs[t])
                    if t=='@':
                        assert line.rsplit(',',1)[0]==ref.rsplit(',',1)[0]
                    else:
                        assert line==ref,(phase,test,t,n)
                    n+=1
                assert all(not r.read() for r in refs.values())
                counts[('cal_' if not phase else 'gate_')+run.tests[test]]=n
    return counts

def validate():
    for f in ['initial','inputs','code','selected','gate']:run.check(f)
    a=audit.independent()
    from diagnostic import breakdown
    for row,ref in zip(breakdown(),audit.rows("descriptive"),strict=True):
        assert row["test"]==ref["test"]
        for key in row.keys()-{"test"}:audit.eq(row[key],ref[key])
    a['native_replay_rows']=replay()
    a.update(native_rebuild='byte identical',replay='all non-timing values exact, active counts exact',
             audit_pass=True,expected_exit=2,threads=28)
    return a
if __name__=='__main__':
    run.check('checksums')
    manifest={line[66:].removeprefix('./') for line in Path('checksums.sha256').read_text().splitlines()}
    actual={str(p) for p in Path('.').rglob('*') if p.is_file() and p.parts[0] not in ('tmp','__pycache__','checksums.sha256')}
    assert manifest==actual and sum(p.stat().st_size for p in Path('.').rglob('*') if p.is_file())<100000000
    result=validate()
    assert result==json.loads(Path('results/audit.json').read_text())
    print('PASS: hashes, rebuild, native replay, safety, independent statistics. Gate 1 STOP: direction. Blind unopened. Holm n=0.')
    sys.exit(2)
