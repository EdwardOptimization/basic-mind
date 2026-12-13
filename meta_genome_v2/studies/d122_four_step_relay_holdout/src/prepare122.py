"""Freeze the materials. No execution of a policy or scoring of any world."""
from stage122 import *
import shutil
REG='9da6f39d445da90ca4ac0a4d1347fb02d590eeb519164a42169d39925bdf6a19'
EARLY='488a60eb5d03d2daa1d0761606cc2a17a36fd6726e9e613c2bd9f5b0571e222c'
FINAL='2d94ca6f00ed007cf80944b779b5db0c42520e1400ccaa7851e3045dd88e99b5'
HISTORY='43bbcd35108c0b7735a60c7a3d691ac72a01e414cdf83c808934152fb9e85738'
OLD='6d01eb921b029f225c27fa17dd40e92c2b8014cef8f8be29efd51597ed3b424a'
def freeze(root,early,deploy,d115,d118):
    dest=root/'inputs';assert not list(dest.iterdir())
    assert sha(root/'registration.sha256')==REG
    subprocess.run(['sha256sum','-c','--quiet','registration.sha256'],cwd=root,check=True)
    assert sha(root/'HOLDOUT.md')==sha(early/'HOLDOUT.md')
    for directory,expected in ((early,EARLY),(deploy,FINAL),(d118,HISTORY)):
        assert sha(directory/'SHA256SUMS')==expected
        subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=directory,check=True)
    for filename in ('cell.h','branch.h','scalar.h'):
        assert sha(HERE/'legacy'/filename)==sha(d118/'src'/filename)
    for name in ['mg2.h','energy.h','witness.h','forge.py','remote.py','ship.sh']:
        assert sha(HERE/name)==sha(early/'src'/name)==sha(deploy/'src'/name)
    for name in ['instant.cc','instant.py','ledger.cc','ledger.py','readback.h','readback.cc']:
        assert sha(HERE/name)==sha(deploy/'audit'/name)
    release=read(deploy/'release.json')
    assert release['order']==['v2','fixed','repeat','fixed24','sham','blank','tuned']
    assert sha(deploy/'deployment.npy')==release['deployment']
    g=np.load(deploy/'deployment.npy',allow_pickle=False)
    assert digest(g)==release['weights']=='9eb160daa4fea6859850bbebda6c06d3ef7eeeaca03a42bd76920d1d88e2e8f9'
    assert sha(d115/'v1_all.bin')==OLD
    prior=np.fromfile(d115/'v1_all.bin','i1').reshape(16,200)
    genes=assemble(g,prior)
    assert (genes[:,9:]==genes[:,0:1]).all()
    assert not genes[:,4:6,200:].any()
    assert digest(genes[:,4,:200])==digest(genes[:,5,:200])==OLD
    eq(genes[:,0],np.fromfile(deploy/'observer/v2_all.bin','i1').reshape(16,304))
    own=mapping()
    def write(name,array):
        with (dest/(name+'.npy')).open('xb') as f:np.save(f,array,allow_pickle=False)
    write('programs',genes);write('forks',own)
    schedules=[];panels={};seeds=[];noise=[]
    for panel,label in enumerate(PANELS):
        start=100000000+panel*1000000
        w,switch=register(panel,start,NO)
        assert np.all(np.diff(switch,axis=1)>=161)
        assert np.all(w[:,7]==switch[:,0])
        schedules.append(switch)
        write(label,w)
        seeds.extend(w[:,0]);noise.extend(w[:,6])
        panels[label]=dict(panel=panel,first=start,last=start+NO-1,n=NO,attempts=LENGTHS[panel],
                           arms=NAMES[:ROWS[panel]],table=digest(w),edges=digest(switch))
    # R(.,0,402) is a permutation on uint32. The tables cannot repeat a world or coin stream.
    assert len(set(seeds))==4*NO==len(set(noise))
    write('edges',np.stack(schedules))
    spec=dict(arms=NAMES,worlds=panels,case=mapping().tolist(),v2=FINAL,earliest=EARLY,old=OLD,
              eligibility=REG,archive=HISTORY,columns=LABELS,genome=digest(genes),fork=digest(own),
              order=CANDIDATE,block=STEP,seed=122013,clusters=SEEDS,worlds_per_cluster=PER)
    save(root/'design.json',spec)
    files={str(p.relative_to(root)):sha(p) for folder in [root/'src',dest] for p in sorted(folder.rglob('*')) if p.is_file()}
    for name,model in (('local','5080'),('cloud','A100')):
        save(root/(name+'.json'),dict(stage=122,script='exam.py',gpu=model,keep=name=='local',files=files,
                                      design=sha(root/'design.json'),lock=FINAL))
    print('first-exposure design',sha(root/'design.json'),'worlds',len(seeds),'forks',digest(own))
    print('genomes',digest(genes),'profiles',[(k,v['table']) for k,v in panels.items()])
if __name__=='__main__':freeze(*(Path(d).resolve() for d in sys.argv[1:]))

