from isolate import guard
guard()
from sim import np,weather,run,decode
from policy import VALID,GEN,POP,physical
from pathlib import Path

def main():
    d=np.load("raw/evo_dna_warp_aligned.npz")["dna"]
    assert not Path("raw/validation.npz").exists()
    z=np.random.default_rng(771633).normal(0,.36,(48,52))
    ids=np.arange(16,GEN+1,16)
    centers=np.stack([np.load(f"raw/generations/{k:03}.npz")["center"] for k in ids])
    genes=np.vstack((decode(z),decode(centers),d))
    data=weather(VALID,16500)
    a=np.concatenate([run(genes[i:i+12],VALID,data=data) for i in range(0,len(genes),12)])
    np.savez("raw/validation.npz",seeds=VALID,ids=ids,z=z,dna=genes,metrics=a)
    pure=physical(a)[:,:,0]
    print('Gen-0, selected, gain',pure[:48].mean(),pure[-1].mean(),pure[-1].mean()-pure[:48].mean())

if __name__=='__main__': main()
