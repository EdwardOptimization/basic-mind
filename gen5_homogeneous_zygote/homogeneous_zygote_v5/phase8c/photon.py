"""Deterministic Walker tables for independent Poisson photon counts.
Every intensity n/128 = floor(n/128) + (n mod 128)/128 is a sum
of two independent Poisson draws. Discrete CDF tails below 2e-13.
"""
from pathlib import Path
import math,sys
import numpy as np
HERE=Path(__file__).resolve().parent

def build():
    words=[];err=[]
    for i in range(128+97):
        lam=i/128 if i<128 else i-128
        n=16 if i<128 else 256
        f=[math.exp(-lam)]
        for j in range(1,n):f.append(f[-1]*lam/j)
        assert abs(1-sum(f))<2e-13
        # Largest remainder quantization of counts on a 32-bit source.
        x=[y/sum(f)*2**32 for y in f]
        a=[int(z) for z in x]
        for j in sorted(range(n),key=lambda j:a[j]-x[j])[:2**32-sum(a)]:a[j]+=1
        mass=2**32//n
        err.append(abs(sum(b*j for j,b in enumerate(a))/2**32-lam))
        small=[j for j,b in enumerate(a) if b<mass]
        big=[j for j,b in enumerate(a) if b>=mass]
        t=[j*mass for j in range(n)]
        while small:
            l=small.pop();b=big[-1]
            t[l]=a[l]+b*mass
            a[b]-=mass-a[l]
            if a[b]<mass:small.append(big.pop())
        assert all(a[j]==mass for j in big)
        words.extend(t)
    assert max(err)<3e-7
    return ''.join(','.join(str(v)+'u' for v in words[i:i+12])+',\n' for i in range(0,len(words),12))

if __name__=='__main__':
    where=HERE/'poisson.inc'
    if '--write' in sys.argv:where.write_text(build())
    assert where.read_text()==build()
