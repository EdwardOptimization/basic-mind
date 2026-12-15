#!/usr/bin/env python3
"""Offline verification. No service or GPU calls. Builds/replays only in an ephemeral directory."""
import sys
sys.dont_write_bytecode=True
import argparse, json, subprocess, tempfile, os, stat
from pathlib import Path

from pin import ROOT, OUT, SRC, DOC, sha, snapshot
from pedigree import finalize
from seal_inputs import verify_lock, exact, latency, execute, build
from readout import compute
from diagnose import diagnostics
from visuals import create
from supplement import supplementary
from passive import observe
from ast_gate import audit


def allfiles():
    return sorted([p for tree in (SRC,OUT) for p in tree.rglob("*")
                   if p.is_file() and p!=OUT/"SHA256SUMS"]+[DOC])


def check_manifest():
    for tree in (SRC,OUT):
        for p in [tree,*tree.rglob("*")]:
            assert not p.is_symlink(),p
            assert stat.S_IMODE(p.stat().st_mode)==(0o555 if p.is_dir() else 0o444),p
    assert stat.S_IMODE(DOC.stat().st_mode)==0o444
    path=OUT/"SHA256SUMS"
    expected=[line.split("  ",1) for line in path.read_text().splitlines()]
    assert [p for h,p in expected]==[str(p.relative_to(ROOT)) for p in allfiles()]
    for h,p in expected:
        assert sha(ROOT/p)==h,p
    return len(expected)


def verify_outputs(tmp):
    work=Path(tmp)
    dest=work/"score"
    verdict=compute(dest)
    diagnostics(dest)
    (work/"diagnostic").mkdir()
    for name in ("directions.csv","telemetry.json"):
        (work/"diagnostic"/name).write_bytes((OUT/"diagnostic"/name).read_bytes())
    create(dest,work)
    assert sorted(p.name for p in dest.iterdir())==sorted(p.name for p in (OUT/'score').iterdir())
    for p in dest.iterdir():exact(OUT/'score'/p.name,p)
    for p in ["evidence.html","curves.svg","microscope.svg"]:
        exact(OUT/p,work/p)
    print("Ledger, all 39 exact tests + Holm, bootstrap, life/death, histology and three offline views identical.",flush=True)
    return verdict


def independent(tmp):
    for test in json.loads((OUT/"fixtures.json").read_text()):
        name=test["test"]
        exe=build(name,tmp,test["sanitized"])
        args=[str(OUT/"selection/G.bin")] if name=="unit" else []
        t=subprocess.check_output([exe,*args],text=True,cwd=tmp)
        assert t==test["result"]
    print("C++17, ASan/UBSan, signed channel conjugacy, dynamics fixtures OK.",flush=True)
    lat=latency(tmp)
    print("p95 us", [r["p95_us"] for r in lat],flush=True)
    assert [r["checksum"] for r in lat]==[r["checksum"] for r in json.loads((OUT/"latency.json").read_text())]
    supplementary(tmp/"reproduce_wires",tmp)
    for name in ('balanced.csv','directions.csv'):exact(OUT/'diagnostic'/name,tmp/'reproduce_wires'/name)
    print('Supplemental input-reversal bench identical.',flush=True)
    out=tmp/'reproduction'; out.mkdir()
    runs=execute(tmp,out,16)
    for name in ["socket.csv","panel.bin"]:
        print(name,exact(OUT/"assay"/name,out/name),"bytes re-executed unchanged",flush=True)
    assert "workers 16" in runs[0]["stdout"]
    observe(tmp/'telemetry_check',tmp)
    for name in ('telemetry.csv','telemetry.json'):
        exact(OUT/'diagnostic'/name,tmp/'telemetry_check'/name)
    print("Passive observation identical, with original ledger preserved.",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--readonly",action="store_true",required=True)
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    if not __debug__:raise RuntimeError("Do not run the verifier with assertions disabled")
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                      OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    print("Readonly inventory",check_manifest(),flush=True)
    verify_lock()
    assert snapshot()==json.loads((OUT/"upstream.before.json").read_text())==json.loads((OUT/"upstream.after.json").read_text())
    print("North Star, D1-D194 archive fingerprints, CMG1-10, V4 and release HEAD unchanged.",flush=True)
    assert audit()==json.loads((OUT/"ast.json").read_text())
    with tempfile.TemporaryDirectory(prefix="verify-zygote-") as folder:
        tmp=Path(folder)
        subprocess.run([sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",
                        "--basetemp",str(tmp/"pytest"),str(SRC/"tests/test_phase8b_audit.py")],cwd=tmp,check=True)
        receipt=finalize(tmp,False,args.full)
        print("Selection and paired overlap verified",receipt["selection_births"],"births",flush=True)
        if args.full:independent(tmp)
        verdict=verify_outputs(tmp)
    verify_lock()
    print("PASS integrity / reproducibility. Total files",check_manifest(),flush=True)
    print("Separate scientific decision:",json.dumps({key:verdict[key] for key in [
        "criterion_7_2","active_adult_synapse_bytes_100x","adult_dynamic_scalars_100x",
        "any_main_division","calibrated_sockets","paired_rejections","family_size"]},sort_keys=True),flush=True)


if __name__=="__main__":main()
