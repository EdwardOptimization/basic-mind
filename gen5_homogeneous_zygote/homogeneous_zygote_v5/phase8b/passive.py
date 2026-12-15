"""Post-primary passive diagnostics. No new worlds or mutating hooks."""
import subprocess
from pathlib import Path
import tempfile
import mujoco
import numpy as np
from pin import OUT, SRC, sha, dump
from seal_inputs import verify_lock, exact, PAIR, PAN
from readout import records, DOMS


def insert_once(text, old, extension):
    assert text.count(old)==1
    return text.replace(old,old+'\n'+extension)


def summarize(path):
    x=np.genfromtxt(path,delimiter=",",names=True,dtype=np.int64)
    assert len(x)==1024
    panels=records()
    report={}
    for j,dom in enumerate(DOMS):
        y=panels[j][:,0]
        v=x[x['domain']==j]
        assert np.array_equal(v['uid'],y.uid[:,0])
        assert np.array_equal(v['observed'],y.issued.sum(1))
        assert np.array_equal(v['opportunities'],v['observed']-1)
        assert np.array_equal(v['lanes'],16*v['observed'])
        assert np.array_equal(v['after_n']+v['prior_n'],v['observed']*y.outputs[:,0])
        last=y[np.arange(256),y.active.sum(1).astype(int)-1]
        assert np.array_equal(v['weights'],last.edges*16)
        assert np.array_equal(v['traces'],last.plastic_moves)
        def total(field):return int(v[field].sum())
        def forces(phase):
            n=total(phase+'_n')
            return dict(count=n,mean_abs=total(phase+'_total')/(1024*n) if n else None,
                        at_limit=total(phase+'_clip')/n if n else None)
        report[dom]=dict(commands=total('observed'),eligible_ticks=total('opportunities'),
            positive_ticks=total('pressure_positive'),peak_pressure=int(max(v['pressure_max'])),
            min_cell_mean=int(min(v['mean_min'])),max_cell_mean=int(max(v['mean_max'])),
            nonzero_input=total('input_nonzero')/total('lanes'),rate_floor=total('floor_gate')/total('lanes'),
            weights_per_birth=total('weights')/256,weights_nonzero=total('nonzero')/total('weights'),
            quantized_nonzero=total('send_scale')/total('weights'),eligibility_nonzero=total('traces')/total('weights'),
            nonzero_synapse_bytes_per_DNA=4*(total('traces')+total('nonzero'))/(256*16),
            before_or_at_first_hit=forces('prior'),strictly_after_first_hit=forces('after'))
    return report


def observe(directory,tmp):
    assert mujoco.__version__=='4.0.0'
    verify_lock()
    directory.mkdir(exist_ok=True)
    mj=Path(mujoco.__file__).resolve().parent
    text=(SRC/'examine.cpp').read_text()
    text=insert_once(text,'struct GenomePair { DNA main,one; };','#include "tests/passive.hpp"')
    text=insert_once(text,'int charge=AWAKE,cracked=0,empty=0,real=0;',
                     'auto &watch=reader::slots[panel*PANEL+int(world%1000000u)];')
    text=insert_once(text,'Bill b=o.act(dna,cut,seen,buffer);',
                     'if(row==0)watch.observe(o,dna,buffer,last!=0);')
    text=insert_once(text,'}else s.census(o,r,trace);','if(row==0)watch.snapshot(o);')
    text=insert_once(text,'f.close();assert(f.good());','reader::write();')
    source=tmp/'passive.cpp'
    source.write_text(text)
    exe=tmp/'inspect'
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fno-fast-math','-fopenmp',
                    '-Wno-deprecated-declarations','-I',str(mj/'include'),'-I',str(SRC),source,
                    '-Wl,-rpath,'+str(mj),str(mj/'libmujoco.so.4.0.0'),'-lcrypto','-o',exe],check=True,cwd=tmp)
    output=tmp/'countercheck.bin'
    subprocess.run([exe,*PAIR,output,'16'],cwd=tmp,check=True)
    n=exact(PAN/'panel.bin',output)
    rows=summarize(tmp/'telemetry.csv')
    for k in ('H3','pasture'):
        # In these two systems "goal" has a different definition. Do not pool phases.
        for field in ('before_or_at_first_hit','strictly_after_first_hit'):
            del rows[k][field]
    result=dict(note='Additional read-only observation of the original main trial, no intervention or reselection.',
        panel_bytes=n,panel_sha256=sha(output),domains=rows)
    with (directory/'telemetry.csv').open('xb') as f:
        f.write((tmp/'telemetry.csv').read_bytes())
    dump(directory/'telemetry.json',result,True)
    verify_lock()
    return result


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(observe(OUT/'diagnostic',Path(tmp)))
