"""Post-primary unit check. Does signed alignment track a changing source channel?"""
import subprocess, json, tempfile
from pathlib import Path
import numpy as np
from pin import SRC,OUT,dump
from readout import bootstrap,write_csv


def supplementary(target,tmp):
    target.mkdir(exist_ok=True)
    exe=Path(tmp)/"dynamic"
    subprocess.run(["g++","-std=c++17","-O3","-I",SRC,SRC/"tests/switch_bench.cpp","-o",exe],check=True)
    filename=target/"balanced.csv"
    subprocess.run([exe,OUT/"selection/G.bin",filename],check=True,cwd=tmp)
    z=np.loadtxt(filename,delimiter=",",skiprows=1).reshape(3,256,2,2,8,8)
    x=z[...,5]/(1024*z[...,7])
    inv=z[...,6]/(1024*z[...,7])
    rows=[]
    for h,s in enumerate(("5/2","13/3","23/5")):
        inds=bootstrap(438+h)
        for epoch in range(2):
            def part(q,i,side):
                return q[h,:,i,epoch,side].mean(1)
            early=part(x,0,slice(2));late=part(x,0,slice(-2,None));off=part(x,1,slice(-2,None))
            delta=late-part(inv,0,slice(-2,None))
            assert np.all(x[h,:,1,epoch]==inv[h,:,1,epoch])
            lo=[float(np.quantile(d[inds].mean(1),.05/18)) for d in (late-early,late-off,delta)]
            rows.append(dict(shape=s,epoch=epoch,early=float(early.mean()),late=float(late.mean()),off=float(off.mean()),
                             same_history_cue_gap=float(delta.mean()),lower_time=lo[0],lower_off=lo[1],lower_gap=lo[2],
                             consistent=min(lo)>0))
    write_csv(target/'directions.csv',rows)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        supplementary(OUT/'diagnostic',tmp)
