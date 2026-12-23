from host import *
def make(replay=False):
 for name in ['quad','RoundedCube20']:
    n=train[name]
    y=np.zeros((500,3+3*n),'f')
    native(name,n,samples()[:1],[1],[8101],steps=500,record=y)
    a=schedule(8101,n)[:500]
    path='raw/'+name+'_fixture.npz'
    if replay:
        with np.load(path) as f:assert y.tobytes()==f['y'].tobytes() and a.tobytes()==f['a'].tobytes()
    else:np.savez_compressed(path,a=a,y=y)
if __name__=='__main__':make()
