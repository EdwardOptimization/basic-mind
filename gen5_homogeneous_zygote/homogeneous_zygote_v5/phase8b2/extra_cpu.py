"""Independent scalar reconstruction for the seven non-shared islands."""
from pedigree import read_files,hostlib,assess,equal,GENS,SITES,SEL,POP,WORLDS,dump
import hashlib,json,tempfile,time,sys

def reproduce(directory):
    runs,_=read_files()
    lib=hostlib(directory)
    start=time.time()
    digest=hashlib.sha256()
    steps=0
    sites=[i for i in range(SITES) if i!=4]
    for g in range(1,GENS-1):
        out,h=assess(lib,"cpu",[runs[i]["pop"][g] for i in sites],sites,g)
        for j,i in enumerate(sites):
            equal(out[j],runs[i]["totals"][g])
            equal(h[j],runs[i]["ledgers"][g])
        digest.update(h.tobytes())
        steps+=int(out[:,:,:,1].sum())
        if g%10==1:print('other CPU',g,'elapsed',round(time.time()-start,1),flush=True)
    return dict(first=1,last=GENS-2,sites=sites,steps=steps,births=(GENS-2)*len(sites)*2*POP*WORLDS,
                sha256=digest.hexdigest(),differences=0)

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        result=reproduce(tmp)
        path=SEL/"OTHER_CPU.json"
        if "--record" in sys.argv:dump(path,result,True)
        assert json.loads(path.read_text())==result
        print(result)
