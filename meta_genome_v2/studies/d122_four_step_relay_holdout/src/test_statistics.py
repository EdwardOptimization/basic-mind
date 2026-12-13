from judgement import *
from attest122 import evidence
def check():
    rand=np.random.default_rng(1599)
    for run in range(2):
        r=rand.integers(50_000_000_000,size=(16,15))
        d=rand.integers(20_000_000_000,size=(16,15))
        if run==0:
            r[:,0]=int(5e9);r[:,1]=r[:,0]-1;r[:,2]=r[:,0];r[:,3]=r[:,0]+1
            d[4:,9]=d[4:,0]
        matrix,result,metadata=primary(r,d,3*512*64)
        second,fingerprint=evidence(matrix)
        eq(fingerprint,metadata['totals'])
        for row,other in zip(result,second):
            for name,value in other.items():assert np.isclose(value,row[name],rtol=1e-14,atol=1e-10)
        if not run:
            assert result[0]['tail']==1 and result[0]['passed']
            assert all(x['tail']==65536 and not x['passed'] for x in result[1:3])
    print('synthetic exact tails incl ties, 64-bit arithmetic and all paired bootstrap totals OK')
if __name__=='__main__':check() 
