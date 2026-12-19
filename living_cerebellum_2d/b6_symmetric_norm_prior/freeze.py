from prior import *
b=Path('../b5_formal_zero_prior_blind')
files=list(map(Path,'LOCK.md fit.py prior.py models.py soup_env.py soup_step.py fastenv.py blind_wrapper.py guard.py controllers.py claimer.py cortex_l2.py'.split()))+list(Path('raw').glob('fit[12]_*.json'))+[Path('../b1d_surprise_nlms/frozen.json')]
for root,ls in [(B1,['soup_env.py','models.py','train_eval.py','frozen.json']+[f'raw/{s}_NoZ.pt' for s in seeds]),(b,['frozen.json','controllers.py','claimer.py','cortex_l2.py','run_b5.py','blind_wrapper.py','guard.py','models.py','soup_step.py'])]:
    ref={p:h for h,p in map(str.split,(root/'checksums.sha256').read_text().splitlines())}
    for f in ls:
        assert sha(root/f)==ref[f]
        files.append(root/f)
json.dump(dict(seeds=seeds,lr=.003,steps=480,models=names,g0=json.load(open(b/'frozen.json'))['chosen'],sha={str(p):sha(p) for p in files}),open('frozen.json','x'),indent=2)
