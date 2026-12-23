from host import *
def samples():return ask(opt(777,384))[0]
def fixture_data(body,n):
 y=np.empty((500,3+2*n),'f')
 native(body,n,samples()[:1],[1],[8100],steps=500,record=y)
 a=schedule(8100,n)[:500]
 return a,y
if __name__=='__main__':
 d=samples()
 for body,n in zip(train,[8,6]):
    a,y=fixture_data(body,n)
    print(body,check(np.tile(d[:3],(2,1)),[0]*3+[1]*3,a,y))
    t=time.time()
    x,h=native(body,n,d[:16],[1]*16,range(8101,8105))
    z,_=native(body,n,d[:16],[1]*16,range(8101,8105),6)
    print(time.time()-t,np.median(x,axis=(0,1)),np.median(x[:,:,21]-z[:,:,21]),np.mean(x[:,:,21]>z[:,:,21]))
