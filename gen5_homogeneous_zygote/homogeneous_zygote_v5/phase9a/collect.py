"""Transport fallback for the disconnected Colab log stream.

Neither site is started here. Fetch the original uncompressed island checkpoints
and verify their digests on both hosts before adding the population hash expected
by pedigree.island. The selection kernel, inputs and schedule stay frozen.
"""
import subprocess as sp, sys, json, time, tempfile, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from train_pair import CB, SESSION, FILES
from protocol import check
from pedigree import SEL,read_json,GENS,start,generation,OUT,sha,dump,digest

def cmd(action,*args):
    return [CB,action,'-s',SESSION,*map(str,args)]
def fetch(folder,wp):
    names=['cloud/receipt.json','cloud/island_3.npz','cloud/island_4.npz','reconnect.log']
    with tempfile.TemporaryDirectory(prefix='9a-result-') as t:
        path=Path(t);script=path/'confirm.py'
        script.write_text(f"""
def verify_packets_9a():
    import hashlib,json
    from pathlib import Path
    d=Path({folder!r})
    print('DIGEST9A '+json.dumps({{key:hashlib.sha256((d/key).read_bytes()).hexdigest() for key in {names+FILES!r}}}))
verify_packets_9a()
""")
        result=sp.check_output(cmd('exec','--timeout',120,'-f',script),text=True)
        dig=json.loads(next(a[9:] for a in result.splitlines() if a.startswith('DIGEST9A ')))
        for k in FILES:assert dig[k]==read_json(SEL/'INPUTS.json')[k]
        def get(k):
            temp=path/Path(k).name
            for attempt in range(4):
                if temp.exists():temp.unlink()
                r=sp.run(cmd('download',folder+'/'+k,temp))
                if r.returncode==0 and sha(temp)==dig[k]:return
            raise RuntimeError(k)
        with ThreadPoolExecutor(3) as pool:list(pool.map(get,names))
        rec=read_json(path/'receipt.json')
        assert rec['sites']==[3,4] and len(rec['ticks'])==GENS
        dest=path/'verified';dest.mkdir()
        for site in (3,4):
            key=f'island_{site}.npz'
            with np.load(path/key,allow_pickle=False) as z: x=dict(z)
            p=np.stack([start(site)]*3)
            for i in range(GENS):
                np.testing.assert_array_equal(p,x['pop'][i])
                p=generation(p,x['totals'][i],i,site)
            fp=digest(x['pop'].tobytes())
            np.savez_compressed(dest/key,pop_hash=fp,**x)
            shutil.copyfile(path/key,wp/f'raw_{site}.npz')
        shutil.copyfile(path/'receipt.json',dest/'receipt.json')
        shutil.copyfile(path/'reconnect.log',OUT/'logs/a100_resumed.log')
        shutil.copytree(dest,wp/'cloud')
        dump(wp/'connection.json',dict(sha256=dig,folder=folder,utc_verified=time.time()),True)
        print('Verified Colab bundle against source and destination',flush=True)

def main():
    check()
    folder=(OUT/'logs/launch.log').read_text().splitlines()[0].split()[-1]
    assert folder.startswith('/content/tide9a_') and not (SEL/'cloud').exists()
    assert 'CONNECTED' in (OUT/'logs/a100_reconnect.log').read_text()
    t=time.monotonic()
    while time.monotonic()-t<1800:
        ls=sp.run(cmd('ls',folder+'/cloud'),capture_output=True,text=True)
        if 'receipt.json' in ls.stdout:
            print('found receipt',ls.stdout,flush=True)
            fetch(folder,SEL)
            return
        time.sleep(30)
    raise TimeoutError('no remote receipt after 30 min')
if __name__=='__main__':main()
