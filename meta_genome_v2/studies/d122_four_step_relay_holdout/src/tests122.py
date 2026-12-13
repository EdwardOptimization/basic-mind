"""Synthetic identifiers and unselected weights only. Never reads a finalist or a formal world."""
from stage122 import *
from ledger import audit
from instant import replay
def check(folder):
    tmp=Path(folder).resolve()
    libs=[tmp/(name+'.so') for name in ['independent','cpu','gpu']]
    gen=np.random.default_rng(812299)
    for k in range(4):
        m=ROWS[k];plan=mapping()[:m]
        scene,_=register(k,81_000_000+10000*k,32)
        test=control(gen,(m,),18)
        test[4:6,200:]=0;test[5]=test[4]
        test[0,:]=0
        test[0,64::20]=[17,12,20,3,10,4,2,-8,-16,-14,6,8]
        test[0,64+20*7+2]=12
        test[0,64+20*8+8]=12
        test[0,64+20*9+4]=9
        test[9:]=test[0]
        ref,_=run(libs[0],test,plan,scene)
        for lib in libs[1:]:
            got,elapsed=run(lib,test,plan,scene)
            compare(got,ref,str(lib))
            del got
        prefixes(ref,plan,scene)
        audit(tmp,ref[1],ref[0])
        replay(tmp,HERE,ref[1][0],np.tile(test[0],(32,1)))
        print('synthetic panel ABI',k,ref[1].shape,'fields, payload, same-history, post-death, cut checks passed',flush=True)
        del ref
if __name__=='__main__':check(sys.argv[1])
