"""No network, no GPU, no writes within the archive. Rebuild in a temporary directory."""
import argparse,os,sys
sys.dont_write_bytecode=True
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pin import SRC,ROOT,OUT,DOC,sha,snapshot
import tempfile, subprocess, json, time, stat
def load(f):
    return json.loads((OUT/f).read_text())
def files():
    return sorted([f for tree in (SRC,OUT) for f in tree.rglob('*') if f.is_file() and f!=OUT/'SHA256SUMS']+[DOC])
def manifest():
    return ''.join(sha(p)+'  '+str(p.relative_to(ROOT))+'\n' for p in files())
def sealed():
    assert (OUT/'SHA256SUMS').read_text()==manifest()
    for folder in (SRC,OUT):
        for p in [folder,*folder.rglob('*')]:
            assert not p.is_symlink() and stat.S_IMODE(p.stat().st_mode)==(0o555 if p.is_dir() else 0o444),p
    assert stat.S_IMODE(DOC.stat().st_mode)==0o444
def command(*args):
    subprocess.run([sys.executable,'-B',*map(str,args)],cwd=SRC,check=True)
def execute(full,read_only):
    from seal import verify_lock
    from fixtures import check
    from pedigree import finalize,read_files,ancestry
    from extra_cpu import reproduce
    import engineering
    import stats,visuals,confirm,supplement,verdict
    def msg(s):print(s,flush=True)
    t=time.monotonic()
    if read_only:sealed()
    verify_lock();check()
    before=load('upstream.before.json')
    assert snapshot()==before==load('upstream.after.json')
    msg('[1/8] upstream and exclusive primary locks verified')
    command(SRC/'tests/test_phase8b2_audit.py','-v')
    msg('[2/8] all ledger, chromosome and paired invariants passed')
    runs,seconds=read_files()
    ancestry(runs)
    msg('[3/8] replayed inheritance and both GPU ledgers on shared island, overlap %.3f s'%seconds)
    verdict.verify()
    if full:engineering.compute()
    msg('[4/8] compiler AST, ASan, UBSan, fixtures and one-thread audit')
    if full:command(SRC/'protocol.py','offline')
    msg('[5/8] two archived replay processes and offline trajectory comparison')
    if full:
        stats.audit_stats()
        supplement.go()
        confirm.run_audit()
        visuals.run_viz()
        command(SRC/'browser_audit.py')
    msg('[6/8] Holm family, pressure diagnostics and standalone evidence')
    with tempfile.TemporaryDirectory(prefix='phase8b2_read_') as tmp:
        r=finalize(tmp,full=full)
        if full:assert reproduce(tmp)==load('selection/OTHER_CPU.json')
    if full:msg('[7/8] scalar reconstruction of %d selection births and %d runoff births'%(r['selection_births'],r['runoff_births']))
    else:msg('[7/8] scalar runoff completed. For training replay use --full')
    if read_only:sealed()
    assert snapshot()==before
    msg('[8/8] PASS  read_only=%s  full=%s  files=%d  elapsed=%.1fs'%(read_only,full,len(files()),time.monotonic()-t))
if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--readonly',action='store_true',required=True)
    parser.add_argument('--full',action='store_true')
    a=parser.parse_args()
    execute(a.full,a.readonly)
