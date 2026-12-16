"""CPU-only replay and audit. No network, accelerator, sampling of new addresses or source writes."""
import argparse, os, sys, tempfile, time, hashlib, json, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
BEGIN=time.monotonic()
sys.dont_write_bytecode=True
if not __debug__:
    raise RuntimeError("Run without -O to enable all verification guards")
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
os.environ['OMP_WAIT_POLICY']='PASSIVE'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
from pin import SRC,OUT,ROOT,sha,snapshot
import seal, fixtures, engineering, checks, photon, ast_gate, live_latency
from protocol import BASE,authorized
from pedigree import validate,canary,read_json,DNAS,SEL
from benchmark import independent,electrical
from design import bins,tape,load,audit
from stats import outputs

def transport():
    logs=OUT/'logs'
    # The first Colab channel lost its stream before cloud/ existed. No
    # uploaded artifact from that call is used as evidence of completed work.
    a100='a100_evolution.log'
    if (SEL/'connection.json').is_file():
        info=read_json(SEL/'connection.json')
        assert info['folder']==(logs/'launch.log').read_text().splitlines()[0].split()[-1]
        assert 'Connection was lost' in (logs/a100).read_text()
        assert 'CONNECTED ' in (logs/'a100_reconnect.log').read_text()
        assert 'cloud' not in (logs/'a100_reconnect.log').read_text().splitlines()[0]
        dig=info['sha256']
        for k in engineering.FILES:assert dig[k]==sha(SRC/k)
        assert dig['cloud/receipt.json']==sha(SEL/'cloud/receipt.json')
        a100='a100_resumed.log'
        assert dig['reconnect.log']==sha(logs/a100)
        for i in (3,4):
            name=f'island_{i}.npz'
            r=SEL/f'raw_{i}.npz'
            assert sha(r)==dig['cloud/'+name]
            with np.load(r,allow_pickle=False) as x,np.load(SEL/'cloud'/name,allow_pickle=False) as y:
                assert set(x.files)==set(y.files)-{'pop_hash'}
                for k in x.files:
                    assert x[k].dtype==y[k].dtype and x[k].shape==y[k].shape
                    assert x[k].tobytes()==y[k].tobytes()
    for file,trace in [('local_evolution.log','local'),(a100,'cloud')]:
        text=(logs/file).read_text()
        run=read_json(SEL/trace/'receipt.json')
        probe=next(json.loads(l) for l in text.splitlines() if l.startswith('{"probe"'))
        assert probe['probe']==run['probe'] and probe['utc_start']==run['utc_start']
        assert 'gen 127 secs' in text and len(run['ticks'])==128

def inventory(readonly):
    if readonly:print('sealed files and mode bits',seal.verify(),flush=True)
    assert (OUT/'upstream.before.json').read_bytes()==(OUT/'upstream.after.json').read_bytes()
    assert snapshot()==read_json(OUT/'upstream.before.json')
    assert (SRC/'poisson.inc').read_text()==photon.build()
    assert checks.schedule_audit()==8192
    assert read_json(OUT/'sanitized_slice.json')['delta']==0
    assert ast_gate.audit()==read_json(OUT/'development/online.json')
    fixtures.verify()
    checks.dev_prefix()
    from development_history import verify as calibration
    calibration()
    rec=validate()
    assert rec['scored']==3145728 and rec['common']['delta']==0
    assert all(0<n<=rec['scheduled_steps_per_arm'] for n in rec['live_steps'])
    assert rec['common']['scalar_births']==786432 and rec['common']['generations']==128
    transport()
    return rec

def recompute():
    d=authorized()
    p=bins(d,BASE)
    raw=(OUT/'worlds.i64').read_bytes()
    y=load(raw,p)
    assert tape(y)==raw
    witness=checks.trials(y,p,BASE)
    stats=outputs(d,p,y,(OUT/'switch.csv').read_bytes())
    result=checks.science_check(stats)
    for k,text in stats.items():assert (OUT/'score'/k).read_bytes()==text.encode('utf8'),k
    for rec in engineering.matches():
        for k,v in witness.items():assert rec[k]==v
    from diagnostics import reports
    more=reports(y)
    from spectral_accounting import ledger
    more.update(ledger(y))
    assert not (more.keys() & stats.keys())
    assert set(more)|set(stats)==set(p.name for p in (OUT/'score').iterdir())
    for k,text in more.items():assert (OUT/'score'/k).read_bytes()==text.encode('utf8'),k
    from overview import verify
    verify()
    return result

def latency_check(tmp,exe):
    p95=live_latency.verify(tmp)
    row=engineering.measure(exe,DNAS[0])
    old=read_json(OUT/'engineering.json')['activation']
    for v in old.values():assert v[1]['N_max']==256 and v[1]['p95_ns']<1500000
    for new,ref in zip(row,old['Natural-B']):
        for key in ('samples','N_max','checksum'):assert new[key]==ref[key]
    return p95,row[1]['p95_ns']/1000

def main(full,readonly):
    with tempfile.TemporaryDirectory(prefix='check-9a-') as temp:
        tmp=Path(temp)
        with ThreadPoolExecutor(max_workers=5) as jobs:
            build=jobs.submit(engineering.generate,tmp) if full else None
            files=jobs.submit(inventory,readonly)
            score=jobs.submit(recompute)
            if full:
                b=build.result()
                from echo import repeat
                echo=jobs.submit(repeat,tmp)
                latency=jobs.submit(latency_check,tmp,b['latency'])
                unit=jobs.submit(subprocess.check_output,[b['unit']])
                assert json.loads(unit.result())==read_json(OUT/'development/unit.json')
                latest=engineering.evidence(b)
                archived=read_json(OUT/'engineering.json')
                for k,v in latest.items():assert archived[k]==v
                count=canary(b['pool'])
                assert count==1824
                print('4096 regenerated pools, 3 backends,',count,'fresh scalar canaries,',
                      round(time.monotonic()-BEGIN,3),'s',flush=True)
                echo.result()
                assert electrical(b['switch'])==(OUT/'switch.csv').read_bytes()
                print('electrical bytes identical, p95 us (active, cold)',latency.result(),flush=True)
            g=score.result()
            print('Holm',g['holm_hits'],'/',g['family'],'required',g['required_hits'],'/',g['required'],
                  'switch',g['switch_joint'],'/ 6, science_conjunction',g['science_conjunction'],flush=True)
            if full:
                d,p,y,sec=independent(b['trial'])
                a=tape(y)
                assert a==(OUT/'worlds.i64').read_bytes()
                assert audit(y,p)['energy_delta']==0
                print('16-thread CPU regeneration',round(sec,3),'s, identical bytes',len(a),flush=True)
            rec=files.result()
            print('preflight, AST, seals, lineage, upstream and source accounting checked;',
                  rec['scored'],'births,',rec['common']['scalar_births'],'on shared island',flush=True)
    print('PASS 9A','readonly' if readonly else 'pre-seal','full' if full else 'ledgers',
          f'{time.monotonic()-BEGIN:.3f}s',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--readonly',action='store_true')
    p.add_argument('--full',action='store_true')
    x=p.parse_args()
    main(x.full,x.readonly)
