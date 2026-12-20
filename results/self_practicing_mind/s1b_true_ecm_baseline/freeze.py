from pathlib import Path
import hashlib,json,datetime
paths = 'LOCK.md models.py envs_3d.py analysis.py run_s1b.py counter.py calibration.log freeze.py'.split()
assert not Path('raw').exists() and len(list(Path('calibration').glob('*.npz'))) == 20
with open('frozen.json','x') as f:
    json.dump(dict(locked=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        dev_seeds=[1,2],seeds=list(range(101,113)),modes=[0,1,3,4,5],
        ecm=dict(beta_m=.9,beta_v=.92,eps_v=1e-12,S_max=5,beta_ecm=.8,tau_c=300,
                 initial=.25,c_min=.1,eps_step=1e-7,lr=[.00055,.00006],clip=.002),
        hash={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}),f,indent=2)
