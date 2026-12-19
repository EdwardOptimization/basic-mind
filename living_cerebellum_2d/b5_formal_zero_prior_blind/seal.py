from run_b5 import *
import hashlib,re
devdir=Path('../b5_zero_prior_blind_loco')
def spec():
    g=json.loads(re.search(r'^\|g0\|(\[.*?\])', (devdir/'REPORT.md').read_text(),re.M)[1])
    assert g==[1.05,16,1.65,0.1,0.001,8,0.08]
    paths=[Path('seal.py'),Path('LOCK.md'),Path('../b1_morph_soup_model/soup_env.py'),Path('../b1d_surprise_nlms/frozen.json')]
    for name in 'run_b5 soup_step models controllers guard blind_wrapper claimer cortex_l2 additive'.split():
        p=Path(name+'.py')
        assert sha(p)==sha(devdir/p)
        paths.extend([p,devdir/p])
    paths.extend(devdir/p for p in ['LOCK.md','REPORT.md','results/audit.json','dev.py','scan4.py'])
    for s,h in json.loads((devdir/'results/audit.json').read_text())['weights'].items():
        p=Path(f'../b1_morph_soup_model/raw/{s}_NoZ.pt')
        assert sha(p)==h
        paths.append(p)
    return dict(chosen=g,g0_sha256=hashlib.sha256(json.dumps(g).encode()).hexdigest(),cases=list(map(list,cases())),arms=arms,sha={str(p):sha(p) for p in paths})
if __name__=='__main__':
    assert not list(Path('raw').iterdir())
    with open('frozen.json','x') as out: json.dump(spec(),out,indent=2)
    assert validate()==spec()
    print(spec()['g0_sha256'])
