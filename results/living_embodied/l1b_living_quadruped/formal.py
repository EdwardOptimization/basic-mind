from run_l1b import *
import multiprocessing as mp
def job(pair):
    arm,s=pair
    path=Path(f'raw/{arm}_{s}.npz')
    assert not path.exists()
    data=run(arm,s,lock['configs'].get(arm,{}))
    np.savez_compressed(path,**data)
    print(path,flush=True)
if __name__=='__main__':
    lock=json.load(open('frozen.json'))
    assert lock['gate'] and all(sha(p)==h for p,h in lock['hashes'].items())
    with mp.get_context('fork').Pool(8) as pool:
        pool.map(job,[(a,s) for s in range(101,111) for a in ARMS],chunksize=1)
