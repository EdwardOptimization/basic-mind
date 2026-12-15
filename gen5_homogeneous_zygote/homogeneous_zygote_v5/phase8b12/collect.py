"""Resume just the results download after an interrupted client connection.
Never execute training here. The original cloud population digest is mandatory.
"""
from train_pair import CB,SESSION,OUT,sha,dump,FILES,SRC
from evolve import start,generation,GENS
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import hashlib,json,sys,tempfile,subprocess,shutil

def collect():
    sel=OUT/'selection'
    info=json.loads((sel/'INPUTS.json').read_text())
    for p in FILES: assert sha(SRC/p)==info[p]
    base={p:info[p] for p in [*FILES,'EVAL_PLAN.md']}
    d=hashlib.sha256(json.dumps(base,sort_keys=True).encode()).hexdigest()
    root='/content/tide8b12_'+d[:14]+'/cloud/'
    target=sel/'cloud'
    assert not target.exists()
    with tempfile.TemporaryDirectory() as td:
        def get(name):
            for k in range(4):
                z=Path(td)/(str(k)+name)
                x=subprocess.run([CB,'download','-s',SESSION,root+name,str(z)])
                if x.returncode==0:
                    z.rename(Path(td)/name)
                    return
            raise RuntimeError(name)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(get,['receipt.json']+[f'island_{i}.npz' for i in range(4,8)]))
        box=Path(td)/'verify';box.mkdir()
        shutil.copyfile(Path(td)/'receipt.json',box/'receipt.json')
        for i in range(4,8):
            name=f'island_{i}.npz'
            with np.load(Path(td)/name,allow_pickle=False) as z:x=dict(z)
            x['totals']=x['totals'].astype(np.int64)
            pop=[np.stack([start(i)]*2)]
            for gen in range(GENS-1):pop.append(generation(pop[-1],x['totals'][gen],gen,i))
            x['pop']=np.array(pop)
            assert hashlib.sha256(x['pop'].tobytes()).hexdigest()==str(x['pop_hash'])
            np.savez_compressed(box/name,**x)
        shutil.copytree(box,target)
    print('verified downloaded cloud population digests',root)
if __name__=='__main__':collect()
