import ctypes as C, subprocess, os
from pathlib import Path
import numpy as np
from interface import Motor,lib
from lives import arguments,path,ARMS
def instrument(folder):
    code=Path('brain.cpp').read_text().replace('struct Brain {','double peak=0; struct Brain {').replace('w[n]=clamp','peak=max(peak,abs(w[n])+abs(dw));w[n]=clamp')
    code+='\nextern "C" double maxabs(){ double p=peak;peak=0;return p;}\n'
    filename=str(Path(folder).absolute()/'bound.so')
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','-x','c++','-','-o',filename],input=code.encode(),check=True)
    dll=C.CDLL(filename)
    for k in ['make','release','tick','check']:
        getattr(dll,k).argtypes=getattr(lib,k).argtypes;getattr(dll,k).restype=getattr(lib,k).restype
    dll.maxabs.restype=C.c_double
    import interface
    interface.lib=dll
def measured(arg):
    import interface
    from replay import replay
    result=replay(arg)
    return result,interface.lib.maxabs()
if __name__=='__main__':
    from multiprocessing import Pool
    instrument('.cache')
    with Pool(12) as p:
        for r,x in p.imap_unordered(measured,arguments(range(3))):
            print(r['mode'],r['arm'],r['seed'],x,flush=True)
