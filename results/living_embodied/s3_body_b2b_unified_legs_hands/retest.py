import engine
from selection import *
from gpu_gate import fixtures,Batch
engine.gpu=ct.CDLL('./.cache/instrument.so')
def test():
 validate('initial','resume','repair')
 par=fixtures();parity(par)
 assert par==json.loads(Path('results/parity.json').read_text())
 p=384
 d=np.tile(np.repeat(ask(opt(777,p))[0],2,0),(6,1))
 arms=np.repeat([0,1],6*p).astype('i')
 xs=[];data={}
 for name,n in train.items():
    z=Batch(name,2,2)
    for mode in [2,7]:
        x=z.evaluate(samples()[:2],np.ones(2,'i'),[8101,8102],mode)
        safe(x,n,2)
        assert (x[:,2]==1).all() and abs(x[:,[0,5]]).max()<.01
        data[name+str(mode)]=x
    b=Batch(name,p*12,2);t=time.monotonic()
    x=b.evaluate(d,arms,[8101,8102])
    print(name,safe(x,n,p*12),time.monotonic()-t,flush=True)
    data[name]=x.astype('f');xs.append(x.reshape(2,3,p,2,32))
 s=domains(np.stack(xs)).mean(2)
 assert (s>0).any(-1).all()
 print('positive S',(s>0).sum(-1))
 np.savez_compressed('raw/retest.npz',**data)
if __name__=='__main__':test()
