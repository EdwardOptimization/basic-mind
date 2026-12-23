from protocol import *
from engine import Batch
import sys
def fixtures():
 from host import check
 d=np.tile(samples()[:4],(2,1))
 d[3::4,40:44]=[20,-20,20,20]
 d[3::4,80:84]=[-20,20,-20,-20]
 r={}
 for body in ['quad','crawler']:
    with np.load('raw/'+body+'_fixture.npz') as z:
        r[body]=check(d,[0]*4+[1]*4,z['a'],z['y'])
        print(body,r[body],flush=True)
 return r
def batch(body,p,k):
 w=6*k*p
 b=Batch(body,w,k)
 d=np.repeat(np.vstack([ask(opt(s,p))[0] for a,s in lines]),k,0)
 arms=(np.arange(w)//(w//2)).astype('i')
 t=time.monotonic()
 x=b.evaluate(d,arms,list(range(8101,8101+k)))
 sec=time.monotonic()-t
 print('TIMING',body,w,sec,x[:,[18,19,22,29]].max(0),'max K',x[:,0].reshape(2,-1,k).mean(-1).max(-1),flush=True)
 np.savez_compressed(f'raw/{body}_batch{k}.npz',x=x.astype('f'),sec=sec)
def zero(body):
 b=Batch(body,2,2)
 r={}
 for mode in (2,7):
    x=b.evaluate(samples()[:2],np.ones(2,'i'),[8101,8102],mode)
    print('zero',body,mode,x[:,:3],x[:,[18,19,22,29]].max(0),flush=True)
    r['m'+str(mode)]=x
 np.savez_compressed(f'raw/{body}_zero.npz',**r)
if __name__=='__main__':
 if sys.argv[1]=='fixtures':Path('results/parity.json').write_text(json.dumps(fixtures(),indent=2))
 elif sys.argv[1]=='zero':
    for body in train:zero(body)
 else:
    for body in train:batch(body,384,int(sys.argv[1]))
