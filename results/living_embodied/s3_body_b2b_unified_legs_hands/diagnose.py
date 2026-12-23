from host import *
import engine
for name in ['gpu','fma']:
 engine.gpu=ct.CDLL('./.cache/'+name+'.so')
 d=np.tile(samples()[:3],(2,1)); arms=[0]*3+[1]*3
 for body in ['quad','RoundedCube20']:
    z=np.load('raw/'+body+'_fixture.npz')
    y=z['y'];a=z['a']
    x=engine.fixture_gpu(d,arms,a,y)
    err=abs(x-np.stack([fixture(b,i,a,y) for b,i in zip(d,arms)]))
    print(name,body,err.reshape(6,5,-1).max(-1),np.unravel_index(err.argmax(),err.shape))
