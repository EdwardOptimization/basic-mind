"""Thin CLI for frozen functions, including an idempotent Colab receipt download.

The frozen scalar.py script entrance used sys without importing it. The run function
is independent of that name. This module supplies argv parsing for both auditors.
It never launches selection or changes a genome, score, seed, or frozen input.
"""
from pathlib import Path
import subprocess,sys,json,tempfile,time,hashlib,shutil
import numpy as np
from train_pair import CB,SESSION,FILES
from protocol import check
from pin import dump,sha,OUT
from pedigree import SEL,GENS,start,generation,SITES
def fetch():
    check()
    meta=json.loads((SEL/'INPUTS.json').read_text())
    keys={k:meta[k] for k in FILES+['EVAL_PLAN.md']}
    token=hashlib.sha256(json.dumps(keys,sort_keys=True).encode()).hexdigest()
    remote='/content/tide8c_'+token[:14]+'/cloud/'
    assert token in (OUT/'logs/launch.log').read_text()
    assert (SEL/'local/receipt.json').is_file() and (SEL/'scalar_4.json').is_file()
    if (SEL/'cloud').is_dir():
        print('Receipts already present.')
        return
    with tempfile.TemporaryDirectory(prefix='8c-fetch-') as tmp:
        t=Path(tmp)
        for name in ('receipt.json','island_3.npz','island_4.npz'):
            for attempt in range(3):
                path=t/name
                cmd=[CB,'download','-s',SESSION,remote+name,str(path)]
                s=subprocess.run(cmd,capture_output=True,text=True)
                if not s.returncode and path.exists():break
                path.unlink(missing_ok=True)
                print('transfer',name,'attempt',attempt+1,'rc',s.returncode,flush=True)
                time.sleep(1)
            else:raise RuntimeError(name)
        receipt=json.loads((t/'receipt.json').read_text())
        assert receipt['sites']==[3,4] and len(receipt['ticks'])==GENS
        package=t/'verified'
        package.mkdir()
        shutil.copyfile(t/'receipt.json',package/'receipt.json')
        for i in (3,4):
            name=f'island_{i}.npz'
            with np.load(t/name,allow_pickle=False) as z: x=dict(z)
            x['totals']=x['totals'].astype(np.int64)
            pop=[np.stack([start(i)]*3)]
            for g in range(GENS-1):pop.append(generation(pop[-1],x['totals'][g],g,i))
            x['pop']=np.array(pop)
            assert hashlib.sha256(x['pop'].tobytes()).hexdigest()==str(x['pop_hash'])
            np.savez_compressed(package/name,**x)
            print(name,'source_sha256',sha(t/name),'pop_sha256',x['pop_hash'])
        shutil.copytree(package,SEL/'cloud')
def main():
    if sys.argv[1]=='fetch':
        fetch()
    elif sys.argv[1]=='scalar':
        from scalar import run
        run(sys.argv[2])
    elif sys.argv[1]=='runoff':
        from pedigree import cross
        check()
        cross(Path(sys.argv[2]).resolve())
    else:raise ValueError(sys.argv)
if __name__=='__main__':main()
