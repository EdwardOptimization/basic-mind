from exam import *
from review122 import verifier,restore,recover,idx
import judgement
import tempfile
def fixture(base):
    rng=np.random.default_rng(641310)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(max_workers=4) as pool:
        fn=verifier(tmp)
        t0=time.monotonic()
        for k in range(4):
            m=ROWS[k];plan=mapping()[:m]
            scene,bounds=register(k,82_000_000+10000*k,STEP)
            test=control(rng,(m,),12)
            test[4:6,200:]=0;test[5]=test[4]
            test[0,64::20]=[17,12,20,3,10,4,2,-8,-16,-14,6,8]
            test[9:]=test[0]
            proof,compact,snap,instant,raw,seconds=execute(tmp,pool,base/'gpu.so',base/'independent.so',test,plan,scene)
            receipt(Path(tmp),str(k),snap[0],compact,instant)
            q,s,flags=recover(Path(tmp),str(k),compact.shape[:-1])
            eq(s,snap[0]);eq(instant,flags);same(q,compact,'codec')
            x,r=restore(fn,scene,bounds,plan,q)
            eq(proof['stats'],x)
            profile=np.stack([np.bincount(flags[i:i+4].ravel(),minlength=64) for i in range(0,STEP,4)])
            packet(Path(tmp)/(PANELS[k]+'.npz'),stats=x,windows=r,diagnostic=profile)
            eq(s[:,952:956].copy().view('i4')[:,0],r[0,:,2,idx('begin')])
            if k==0:
                # Two deliberate corruptions. Neither can enter a packet.
                q[0,0,1,0]^=1<<4
                try:restore(fn,scene,bounds,plan,q)
                except RuntimeError:pass
                else:raise AssertionError('forged physical receipt accepted')
                q[0,0,1,0]^=1<<4
                bounds[0,0]+=1
                try:restore(fn,scene,bounds,plan,q)
                except RuntimeError:pass
                else:raise AssertionError('forged boundary accepted')
            print('synthetic ledger roundtrip',k,'OK',np.round(seconds,3),'elapsed',round(time.monotonic()-t0,1),flush=True)
            del proof,compact,snap,instant,raw,q,s,flags,r,x
        # Tiny dimension fixture for the descriptive writer, never persisted as an experiment.
        judgement.NO=STEP;judgement.PER=4
        import contextlib,io
        with contextlib.redirect_stdout(io.StringIO()):judgement.analyze(Path(tmp),Path(tmp))
        assert len(read(Path(tmp)/'verdict.json')['tests'])==10
        print('temporary reduced-array report path checked, discarded')
if __name__=='__main__':fixture(Path(sys.argv[1]).resolve())
