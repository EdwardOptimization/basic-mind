from study import *
def stable(name):
    subprocess.run(['bash','build.sh','stable_native',name],check=True)
    return ct.CDLL('./tmp/'+name+'.so')
def review(lib,verify=False):
    check('original_gate','precision','recovery','initial','training','frozen','champion')
    panel=np.load('raw/panel.npz')['dna']
    saved=np.load('raw/champions.npz')
    records=[]
    for a in range(4):
        j=saved['index'][a]
        scores=[]
        for body in TRAIN:
            full=run(lib,body,a,SIZES[a],0,panel[a].reshape(8,72).repeat(16,0),False)
            rep=run(lib,body,a,SIZES[a],0,saved['dna'][a:a+1].repeat(16,0),False)
            for k in ['sha','bouts']:
                assert rep[k].tobytes()==full[k][16*j:16*j+16].tobytes()
            path=f'raw/ordered_{ARMS[a]}_{body}.npz'
            if verify:compare(path,full)
            else:np.savez_compressed(path,**full)
            b=full['bouts']
            u=(b[:,:,0]*b[:,:,11]).sum(1)/9000
            scores.append((u*np.maximum(0,.30*b[:,:16,1].mean(1)+.70*b[:,16:,1].mean(1))).reshape(8,16))
        avg=np.stack(scores).mean((0,2))
        for i,val in enumerate(avg):records.append([ARMS[a],i,val,int(i==j),int(i==avg.argmax())])
        print(utc(),ARMS[a],j,avg.argmax(),avg,flush=True)
    if not verify:table('results/ordered_validation.csv','arm index score frozen highest',records)
def release():
    for stage in ['pre','champion']:
        v=json.loads(Path('results/stable_'+stage+'.json').read_text())
        assert v['passed'] and len(v['arms'])==4 and v['ticks']==500
    review(stable('ordered'))
    import shutil
    shutil.copyfile('results/stable_champion.json','results/champion.json')
    seal('unseal',['results/champion.json','frozen.sha256','precision.sha256','review.py','results/stable_champion.json','results/stable_pre.json','results/ordered_validation.csv',*sorted(Path('raw').glob('ordered*.npz'))])
    blind(stable('ordered_exam'))
if __name__=='__main__':release()
