"""Network-free archive verification. Never runs training or writes a result."""
import argparse
import hashlib
import concurrent.futures as futures
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
from pin import SRC, ROOT, OUT, DOC, snapshot, sha
from seal import verify_lock
from engineering import compute
from protocol import SEL
from pedigree import finalize
from stats import audit_stats


from accounts import audit_accounts, audit_pressure
from overview import check as review_figure

SUMS=OUT/"SHA256SUMS"


def manifest():
    paths=[DOC]+[x for d in (SRC,OUT) for x in d.rglob('*') if x.is_file() and x!=SUMS]
    return ''.join(f"{sha(x)}  {x.relative_to(ROOT)}\n" for x in sorted(paths))


def protected():
    for d in (SRC,OUT):
        for p in [d,*d.rglob('*')]:
            assert not p.is_symlink() and (p.is_file() or p.is_dir()),p
            assert stat.S_IMODE(p.stat().st_mode)==(0o555 if p.is_dir() else 0o444),p
    assert not DOC.is_symlink() and stat.S_IMODE(DOC.stat().st_mode)==0o444
    assert SUMS.read_bytes()==manifest().encode()
    print('Sealed inventory',len(SUMS.read_text().splitlines()),'verified')


def upstream():
    before=(OUT/'upstream.before.json').read_bytes()
    assert before==(OUT/'upstream.after.json').read_bytes()
    obj=snapshot()
    assert obj==json.loads(before)
    print('Upstream unchanged',obj['public']['head'],len(obj['archive']),'archive directories')


def proof():
    # Recreate the C++17 side of the 4096-life CPU/GPU full-pool proof.
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'evidence.cpp'
        f.write_text('''#include "match.hpp"
#include <cstdio>
#include <cassert>
using namespace tide;
int main(){
    constexpr int n=4096;
    static DNA dna[n];static Spec specs[n/4];static Ledger result[n];static Pool states[n];
    assert(fread(dna,sizeof(DNA),n,stdin)==n && fread(specs,sizeof(Spec),n/4,stdin)==n/4);
#pragma omp parallel for num_threads(16) schedule(dynamic,4)
    for(int i=0;i<n;i+=4)scalar_match(dna+i,specs[i/4],result+i,states+i);
    fwrite(result,sizeof(result),1,stdout);
    fwrite(states,sizeof(states),1,stdout);
}
''')
        exe=Path(tmp)/'proof'
        subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-I',SRC,f,'-o',exe],check=True)
        gene=np.random.Generator(np.random.PCG64(1181517)).integers(256,size=(4096,80),dtype='uint8')
        idx=np.arange(1024)
        spec=np.column_stack([idx+1000400000,idx%3+1,idx*197,idx%2]).astype(np.int32)
        full=subprocess.check_output([exe],input=gene.tobytes()+spec.tobytes())
        m=4096*12*4
        assert len(full)==m+4096*8512
        for mach in ('local','cloud'):
            stamp=json.loads((SEL/mach/'receipt.json').read_text())['probe']
            assert stamp['count']==4096 and stamp['delta']==0
            assert stamp['sha256']==hashlib.sha256(full[:m]).hexdigest()
            assert stamp['pool_bytes']==len(full)-m and stamp['pool_sha256']==hashlib.sha256(full[m:]).hexdigest()
    print('4096 complete pools and ledgers reproduced against both GPU receipts')


def budget():
    frozen=verify_lock()
    for module in ('stats.py','graduation.py'):
        for old in ('phase8b9','phase8b10','phase8b11'):
            assert (SRC/module).read_bytes()==(SRC.parent/old/module).read_bytes()
    assert not any(k in (SRC/'kernel.hpp').read_text() for k in ('fiber','assimilation','tone','pump'))
    print('Identical 71-test and graduation code across four phases. Activity maturation absent.')
    fixture=json.loads((OUT/'fixtures.json').read_text())
    assert all(len(v['scan'])==160 and all(v['gates'].values()) for v in fixture['modes'].values())
    from start import stamp
    require=(OUT/'logs/a100_evolution_recovered.log').read_text()
    assert require.rstrip().endswith('RESULT8B12')
    receipt=json.loads((SEL/'cloud/receipt.json').read_text())
    assert json.loads(require.splitlines()[0])['utc_start']==receipt['utc_start']
    assert all(not any(x in str(p) for x in ['.html','.htm']) for p in (SRC.rglob('*')))
    lock=json.loads((OUT/"PRIMARY_STARTED.json").read_text())
    assert lock["files"]==stamp()
    assert fixture["utc"]<lock["utc"]<frozen["utc"]
    assert fixture["gates_seconds"]>=fixture["micro_seconds"]>0
    assert fixture["micro"]["pass"] and fixture["micro"]["generations"]==112
    sites=[]
    for tag,log,chip in [('local','local','sm_120'),('cloud','a100','sm_80')]:
        gpu=json.loads((SEL/tag/'receipt.json').read_text())
        msg=(OUT/'logs'/(log+'_compile.log')).read_text()
        assert chip in msg and "0 bytes spill stores, 0 bytes spill loads" in msg
        assert lock['utc']<gpu['utc_start']<gpu['utc_end']<frozen['utc']
        assert [g[0] for g in gpu['ticks']]==list(range(256))
        sites.extend(gpu['sites'])
    assert set(sites)==set(range(8)) and len(sites)==9 and sites.count(4)==2
    assert set(frozen['sha256'])>={str((SEL/k).relative_to(ROOT)) for k in ('DNA_B.bin','DNA_Unicell.bin')}
    assert sum(json.loads((SEL/'TIMING.json').read_text()).values())<15
    a=json.loads((OUT/'replay_audit.json').read_text())
    assert a['executions'][2]['utc']+a['executions'][2]['seconds']-a['executions'][1]['utc']<60
    for p in a['executions']:
        assert json.loads((OUT/'logs'/(p['name']+'.log')).read_text())==json.loads((OUT/(p['name']+'.json')).read_text())
    print('Locked inputs, physical gate, timing and two-GPU coverage checked')


def selection():
    with tempfile.TemporaryDirectory() as scratch:
        d=finalize(scratch,full=True)
    from pedigree import read_files
    import numpy as np
    v=json.loads((OUT/'fixtures.json').read_text())
    z=np.stack([pop['totals'][0,0,:,0] for pop in read_files()[0]])
    assert v['gen0']['sha256']==hashlib.sha256(z.tobytes()).hexdigest()
    assert v['gen0']['positive']==(z>0).sum(axis=1).tolist()
    assert int((z>0).sum())>=32 and (z.max(1)>0).sum()>=5
    print('Full Gen0 row scores match',int((z>0).sum()),'/ 1536')
    assert d['selection_births']==50331648 and d['overlap_generations']==512
    assert d['runoff_births']==32768 and d['cohorts']==8
    import habitat
    habitat.verify()


def replay():
    cmd=[sys.executable,'-B',SRC/'protocol.py','offline']
    raw=subprocess.check_output(cmd,cwd=SRC,text=True)
    d=json.loads(raw.strip().splitlines()[-1])
    ref=json.loads((OUT/'primary.json').read_text())
    assert d['threads']==24 and ref['threads']==16
    for k,v in ref.items():
        if k not in ('utc','seconds','program','pid','threads'):
            assert d[k]==v,k
    print('Complete additional offline 24-thread verification',d['lives'],'lives',d['ticks'],'active ticks',d['different_bytes'],'byte differences')


def verify_data(full, running=None):
    budget()
    import numpy as np
    from fixtures import check
    f=check()
    assert f['first']==1000200000 and f['passed']
    from evolve import schedule
    assert np.bincount(schedule(0,0)[1][:,0,1],minlength=4).tolist()==[8,0,28,28]
    assert np.bincount(schedule(0,256,32,512)[1][:,0,1],minlength=4).tolist()==[64,0,224,224]
    assert f['micro']['first']>schedule(7,255)[1][-1,0,0]
    assert f['micro']['paired_first']+64<1030000000
    print('Physical gates, Gen0 and 112-generation probe',f['gates_seconds'],f['micro_seconds'])
    assert all(sha(SRC/k)==v for k,v in f["code"].items())
    for mode,report in f['modes'].items():
        assert report["blind"]["lives"]==81920 and not report["blind"]["double_R"]
        assert report["blind"]["R"]<20
        for field in ("solo","four"):
            scans=report['SingleConeContactScan'][field]
            assert len(scans)==16 and max(t['R'] for t in scans)<850
            v=report[field]
            assert v["Idle"]["R"]==0 and max(v[x]["R"] for x in ("LightRef","MonoRef"))<100
            assert v["SingleConeRef"]["R"]<400 and v["ShallowRef"]["R"]<100
            assert v["LearnRef"]["R"]>max(25000,16*v["SingleConeRef"]["R"])
    test=(OUT/"logs/unit_pre.log").read_text()
    assert test.strip()==json.loads((OUT/"units.json").read_text())["sanitizers"]
    d=f["unit"]
    assert d==json.loads(test) and d["flips"]==36 and d["main"]>10000
    assert max(d["single"],d["isolate"],d["fixed"])<500 and all(f["micro"]["checks"].values())
    assert d["sync_means"]==[42,-83]
    assert d["peak_N"]>=6 and d["isolation"]==1536 and d["hard"]>0 and d["maps"]==63 and d["sync"]==d["wiring"]==768
    assert d["opposite_min"]>0 and d["coverage"]==512
    # No CUDA required and no generation-wide population re-simulation.
    with futures.ThreadPoolExecutor(6) as pool:
        early=running or {}
        pending=[early.get(upstream) or pool.submit(upstream)]
        from fixtures import mini_proof
        if full:pending.append(pool.submit(mini_proof,f,True))
        if full:
            pending.extend(early.get(fn) or pool.submit(fn) for fn in (replay,proof,selection,compute))
        import development_audit,horizon_audit
        development_audit.audit()
        horizon_audit.audit()
        import effort_witness
        effort_witness.verify()
        import substrate
        substrate.audit()
        import exposures
        exposures.check()
        import balance
        balance.compute()
        audit_stats()
        import graduation
        graduation.verify()
        audit_accounts()
        audit_pressure()
        review_figure()
        import mechanism
        mechanism.audit()
        import dissection
        dissection.audit()
        import slices
        slices.audit()
        import crosscheck
        crosscheck.audit()
        import contact_audit
        contact_audit.audit()
        a=json.loads((OUT/'selection_pressure.json').read_text())
        for label in ('Natural-B','Unicell-Evo'):
            row=a[label]
            assert row['effective_transitions']+row['redraws']==8*255
            assert row['birth_count']==25165824
            print(label, 'positive island-generations',row['nonzero_island_generations'],'/ 2048')


        for task in pending:task.result()



def main():
    t=time.perf_counter()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--readonly',required=True,action='store_true')
    cli.add_argument('--full',action='store_true')
    a=cli.parse_args()
    protected()
    with futures.ThreadPoolExecutor(3) as executor:
        # Start long disjoint checks while the seed and threshold proofs run.
        early={fn:executor.submit(fn) for fn in (upstream,compute,replay)} if a.full else {}
        verify_data(a.full,early)
    protected()
    assert time.perf_counter()-t<=25, "25s verification budget exceeded"
    print("PASS Phase 8B-12", "full" if a.full else "summary", "audit in %.3f s"%(time.perf_counter()-t))
if __name__=='__main__':main()
