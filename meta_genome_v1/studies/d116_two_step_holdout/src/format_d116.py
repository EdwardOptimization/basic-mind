"""Preflight serialization/statistics on invented counts; no generation or simulation of any task."""
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product
import numpy as np
import run_d116 as run
import assess_d116 as analyze
import verify_d116 as verify
import confirm_d116 as confirm

def check():
    # Scalar parity on arbitrary integers outside the experiment manifest.
    v=np.asarray([0,1,2,31,999,2**32-1],dtype=np.uint32)
    for salt in (42,191,399):
        low=verify.rnd(v,0,salt)%128
        np.testing.assert_array_equal(low,[confirm.when(int(x),salt) for x in v])
        np.testing.assert_array_equal(low,[run.turn(x,salt) for x in v])
    # Decode each legal packed field. These are unrelated bit patterns without observations or states.
    items=list(product(range(6),range(6),range(4),range(64),range(3)))
    tape=np.zeros((1,1,2*len(items),16),np.uint32);expected=[]
    for i,(a,b,y,flags,n) in enumerate(items):
        for k,motor in enumerate((a,b)):
            tape[0,0,2*i+k,5]=motor+((flags>>(k+2))&1)*65536+((flags>>(k+4))&1)*2**24
            tape[0,0,2*i+k,6]=((flags>>k)&1)*2**26
        tape[0,0,2*i+1,13]=[4,2,24,208][y]+2**24*n
        expected.append(a+8*b+64*y+256*flags+16384*n)
    words=run.compact(tape)
    np.testing.assert_array_equal(words[0,0],expected)
    assert words.dtype==np.uint16
    print('packed format verified',len(expected),'tokens')
    # Dummy integer counts, including all-zero and tied contrasts.
    names=['v1','repeat24','narrow','loop24','sham','blank','tuned','cut_brake']+[str(i) for i in range(24)]+['fork_no_seek']
    for k in range(2):
        sums=np.zeros((16,33,64),np.int64)
        if k:
            sums[:]=np.random.default_rng(15).integers(-2000,2001,sums.shape)
            sums[:,0,27]=1
            sums[:,0,0]=4000
            sums[:,1,0]=4000
        items,weight=analyze.primary(names,sums)
        num,den=analyze.contrasts(names,sums)
        ok,_=confirm.tests(num/den,items)
        if not k:assert not any(ok) and all(r['tail']==65536 for r in items)
        else:assert ok[4] and ok[0] and not ok[3]
    print('paired tests agree on null and signed dummy counts')
    zeros=np.zeros((16,33,1,64),np.int32)
    labels=analyze.metrics(zeros,np.zeros((16,33,1,len(verify.AUX)),np.int32))
    zero={k:val.mean(0) for k,val in labels.items()}
    with TemporaryDirectory() as d:
        analyze.tables(Path(d),names,zero,analyze.pairwise(names,labels,weight))
        analyze.test_table(Path(d),items)
    print('serialization paths checked',len(labels),'metrics')
if __name__=='__main__':check()
