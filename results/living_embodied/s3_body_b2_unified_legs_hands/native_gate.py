from host import *
seeds=[8101,8102]
def run(replay=False):
 d=samples()
 for body,n in train.items():
    f=Path('raw/'+body+'_native.npz')
    data={}
    if n in [8,20]:
        y=np.empty((500,3+2*n),'f')
        native(body,n,d[:1],[1],[8100],steps=500,record=y)
        data.update(a=schedule(8100,n)[:500],y=y)
    for mode in [2,7,8,6]:
        count=1 if mode in (2,7) else 16
        tr=np.empty((count,2,length(n),8)) if count>1 else None
        z,h=native(body,n,d[:count],[1]*count,seeds,mode,trace=tr)
        data['m'+str(mode)]=z;data['h'+str(mode)]=h
        if tr is not None:
            data['obs'+str(mode)]=tr[:,:,600:1200,:6].astype('f') if mode==8 else tr[:,:,600:1200,:6].astype('f')[:0]
            data['jump'+str(mode)]=tr[:,:,-1550:-1449,6]
            print(body,mode,'r',np.median(z[:,:,16]),'surp',np.median(z[:,:,20:22],axis=(0,1)),flush=True)
        else: print(body,mode,z[0,0,:8],flush=True)
    if replay:
        with np.load(f) as r:
            assert set(data)==set(r) and all(r[k].tobytes()==v.tobytes() for k,v in data.items())
    else:np.savez_compressed(f,**data)
if __name__=='__main__':run()
