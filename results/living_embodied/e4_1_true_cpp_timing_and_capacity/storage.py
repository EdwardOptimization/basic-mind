"""Block-size generation archive. Keep every score and violation count plus hashes of all genomes and state."""
from protocol import *
import zlib,struct
def hasharr(*arr):return hashlib.sha256(b''.join(x.tobytes() for x in arr)).digest()
def keep(p,state,dna,j,delay,bad,fall,sc,scores,sec,peak,oldhash):
 path=Path(p).with_suffix('.bin')
 buf=struct.pack('<dd?',sec,peak,delay)+hasharr(dna)+hasharr(*state)+hasharr(dna[j])+oldhash+hasharr(np.asarray(sc))
 buf+=np.array(bad,'u1').tobytes()+np.array(fall,'u1').tobytes()+np.array(scores,'<f8').tobytes()
 assert len(buf)<4096
 temp=Path('tmp/gen.bin')
 temp.write_bytes(buf);assert temp.read_bytes()==buf
 os.replace(temp,path)
 return buf
def load(p):
 x=Path(p).with_suffix('.bin').read_bytes()
 assert len(x)==3505
 sec,peak,delay=struct.unpack('<dd?',x[:17])
 return sec,peak,delay,[x[i:i+32] for i in range(17,177,32)],np.frombuffer(x,'u1',128,177),np.frombuffer(x,'u1',128,305),np.frombuffer(x,'<f8',384,433).reshape(128,3)
def pack():
 import verify
 for a in ['A','Atau','B']:
  for rep in range(3):
   state=init(a)
   for g in range(1,33):
    p=Path(f'raw/{a}_{rep}_g{g:02}.npz');sc=train(rep,g);e,d=propose(rep,g,state)
    if not p.exists():
     if not p.with_suffix('.bin').exists():break
     sec,peak,delay,hh,bad,fall,scores=load(p)
     ix=np.lexsort((np.arange(128),-scores.mean(1),fall,bad))
     state=advance(state,e,ix);assert hasharr(*state)==hh[1]
     continue
    with np.load(p) as f:
     x=np.zeros((128,4,28));x[:,:,f['cols']]=f['kept']
     assert np.array_equal(sc,f['sc']) and hasharr(d).hex()==str(f['dna_hash'])
     order,bad,fall,fit,scores=rank(x,sc)
     state=advance(state,e,order)
     assert all(np.array_equal(v,f[n]) for v,n in zip(state,['center','velocity','sd']))
     assert np.array_equal(order,f['order']) and np.array_equal(d[order[0]],f['elite'])
     alt=verify.order(x,sc)
     assert np.array_equal(alt[0],order) and np.array_equal(bad,alt[1]) and np.array_equal(fall,alt[2])
     verify.eq(alt[4],scores)
     keep(p,state,d,order[0],bool(f['delay']),bad,fall,sc,scores,float(f['seconds']),x[:,:,15].max(),bytes.fromhex(str(f['full_hash'])))
     z=load(p)
     assert z[3][0]==hasharr(d) and z[3][1]==hasharr(*state) and np.array_equal(z[-1],scores)
    p.unlink()
   print('packed',a,rep,flush=True)
if __name__=='__main__':pack()
