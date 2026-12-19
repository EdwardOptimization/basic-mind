import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from models import *
import json, numpy as np, sys, hashlib
from pathlib import Path


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def suites():
    return (
        [(f"C{n}", n, "") for n in (2, 3, 4, 6, 8, 10)]
        + [("Y", 5, ""), ("Limbs", 7, "")]
        + [(f + str(n), n, f) for f in faults for n in (3, 6)]
    )


def save(path, d):
    np.savez("raw/" + path + ".npz", **d)


def signature(model):
    return hashlib.sha256(
        b"".join(x.cpu().numpy().tobytes() for x in model.parameters())
    ).hexdigest()


class Guard:
    def __init__(self, kind):
        self.calls = {}
        self.kind = kind

    def __enter__(self):
        self.old = []

        def hook(name, fn):
            self.calls[name] = 0

            def call(*a, **kw):
                self.calls[name] += 1
                assert self.kind == "BP"
                return fn(*a, **kw)

            return call

        for obj, key in [
            (t.Tensor, "backward"),
            (t.autograd, "backward"),
            (t.autograd, "grad"),
        ]:
            self.old.append((obj, key, getattr(obj, key)))
            setattr(obj, key, hook(obj.__name__ + "." + key, getattr(obj, key)))
        return self

    def __exit__(self, *args):
        for obj, key, fn in self.old:
            setattr(obj, key, fn)


B = Path("../b1_morph_soup_model")
base = json.loads((B / "frozen.json").read_text())
assert digest("soup_env.py") == digest(B / "soup_env.py") == base["sha"]["soup_env.py"]
assert t.get_default_dtype() == t.float32 and t.are_deterministic_algorithms_enabled()
assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32
import itertools,shutil
C=Path('../b1c_residual_fastweights')
grid=list(itertools.product([.2,.5],[1.5,2.5],[.02,.05]))
def sources():
    hashes={}
    for root,files in [(B,['soup_env.py']+[f'raw/{s}_NoZ.pt' for s in base['seeds']]+[f'raw/{n}.npz' for n in base['test']]),
                       (C,['models.py','train_eval.py','REPORT.md','analysis.py','results/per_seed.csv','results/curves.csv','raw/dev1.pt','raw/dev2.pt'])]:
        manifest=root/'checksums.sha256'
        hashes[str(manifest)]=digest(manifest)
        known={p:h for h,p in map(str.split,manifest.read_text().splitlines())}
        for p in files+['frozen.json']:
            assert digest(root/p)==known[p]
            hashes[str(root/p)]=known[p]
    return hashes

def load(path):
    net=GraphWorldModel(2,False).to(D)
    net.load_state_dict(t.load(path,map_location=D,weights_only=True))
    return net.eval().requires_grad_(False)

@t.no_grad()
def run(data,net,hp,freeze=False):
    S,U,A=data
    model=Residual(S[0],net,hp)
    w=signature(net)
    P,R,O,W,H,M=[],[],[],[model.W],[model.b],[]
    with Guard('NLMS') as guard:
        for i,(s,a) in enumerate(zip(S,U)):
            assert not t.is_grad_enabled()
            p,r=model.predict(s,a,A)
            P.append(p); R.append(r)
            if i%10==0:
                v=p
                for u in U[i+1:i+10]:
                    v,_=model.predict(v,u,A)
                O.append(v)
            if not freeze or i<100:
                label=(reflex(S[i+1])>=.5).float()
                M.append(model.learn(features(s,a,A),cat(S[i+1]-p,(label-r)[...,None]),i))
            W.append(model.W); H.append(model.b)
    out={k:t.stack(v).cpu().numpy() for k,v in zip('prowhm',[P,R,O,W,H,M])}
    assert all(np.isfinite(x).all() and x.dtype==np.float32 for x in out.values())
    assert signature(net)==w and not any(p.requires_grad for p in net.parameters())
    return out,dict(calls=guard.calls,weights=w,finite=True)

def best():
    rows=[json.loads(x) for x in open('dev.jsonl')]
    assert len(rows)==32
    def score(h):
        a=[r for r in rows if tuple(r['hp'])==h]
        assert len(a)==4 and all(not any(r['calls'].values()) for r in a)
        return sum((r['one']+r['ten'])/2+r['post'] for r in a)
    return min(grid,key=score)

def dev():
    sha=sources()
    with open('dev.jsonl','x') as f:
        for seed in [1,2]:
            net=load(C/f'raw/dev{seed}.pt')
            for fault in ('','train'):
                data=sim(10000+seed+10*bool(fault),3,64,200,fault)[:3]
                S=data[0].cpu().numpy()
                for hp in grid:
                    out,log=run(data,net,hp)
                    rms=lambda x:float(np.sqrt(np.mean(x.astype(float)**2)))
                    e=out['p']-S[1:]
                    print(json.dumps(dict(seed=seed,fault=fault,hp=hp,one=rms(e),ten=rms(out['o']-S[10::10]),post=rms(e[100:150,:32]) if fault else 0,**log)),file=f,flush=True)
    hp=best()
    print(hp,flush=True)
    with open('LOCK.md','a') as f: print('\n锁定 ηmax、τ、α',hp,file=f)
    for p in ['LOCK.md','soup_env.py','models.py','train_eval.py','dev.jsonl']:
        sha[p]=digest(p)
    json.dump(dict(test=base['test'],seeds=base['seeds'],best=hp,sha=sha),open('frozen.json','x'),indent=2)

def formal():
    cfg=json.load(open('frozen.json'))
    assert all(digest(p)==h for p,h in cfg['sha'].items())
    with open('raw/events.jsonl','x') as f:
        print(json.dumps(dict(lock=digest('frozen.json'),gpu=t.cuda.get_device_name(),torch=t.__version__)),file=f)
        for name,n,fault in suites():
            path=f'raw/{name}.npz'
            shutil.copyfile(B/path,path)
            assert digest(path)==cfg['sha'][str(B/path)]
            with np.load(path) as z: data=[t.tensor(z[k],device=D) for k in ['s','a','adj']]
            for seed in cfg['seeds']:
                net=load(B/f'raw/{seed}_NoZ.pt')
                for k in ['Mod','Logit']+(['Frozen'] if fault else []):
                    out,log=run(data,net,None if k=='Logit' else cfg['best'],k=='Frozen')
                    tag=f'{name}_{seed}_{k}'
                    save(tag,out)
                    print(json.dumps(dict(tag=tag,sha=digest('raw/'+tag+'.npz'),**log)),file=f,flush=True)
            print(name,flush=True)
        print(json.dumps(dict(peak=t.cuda.max_memory_reserved())),file=f)
if __name__=='__main__':
    dev()
    formal()
