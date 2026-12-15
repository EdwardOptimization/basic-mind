"""Split the already evaluated, balanced runoff by habitat, without reranking."""
from pedigree import *
from stats import csv_bytes
def verify(write=False):
    data=json.loads((SEL/'GENOMES.json').read_text())
    rows=[]
    with np.load(OUT/'selection_slices.npz',allow_pickle=False) as file:
        ordered=file['runoff']
        modes=schedule(0,GENS,32,512)[1][None,:,:,1]
        assert ordered.shape==(2,512,32,12) and np.all(modes==modes[:,:,:1])
        assert ordered.sum(1).tolist()==data['runoff_ledger']
        for i,arm in enumerate(['Natural-B','Unicell-Evo']):
            j=data['winners'][['DNA_B.bin','DNA_Unicell.bin'][i]]['index']
            assert np.frombuffer(hashlib.sha256(ordered[i].tobytes()).digest(),'u1').tolist()==data['runoff_hashes'][0][i]
            for k in (0,2,3):
                a=ordered[i,modes[0,:,0]==k,j,:]
                rows.append(dict(arm=arm,mode=k,n=len(a),positive=int((a[:,0]>0).sum()),sum_R=int(a[:,0].sum()),share_R=a[:,0].sum()/ordered[i,:,j,0].sum(),**dict(zip(STATS,a.mean(0)))))
    path=OUT/'runoff_habitats.csv'
    if write:
        with path.open('xb') as f:f.write(csv_bytes(rows))
    assert path.read_bytes()==csv_bytes(rows)
if __name__=='__main__':verify('--write' in sys.argv)
