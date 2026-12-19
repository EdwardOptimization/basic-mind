from run_b7 import *
paths=sorted(Path('dev').glob('*.npz'))
assert len(paths)==4
scores=[]
for p in paths:
 d=np.load(p)
 v=d['dx'][700:].mean((0,2))*50
 r=d['red'][700:].mean((0,2,3))
 scores.append((v-8*np.maximum(r-.08,0)**2).tolist())
cfg=options[np.argmax(np.mean(scores,0))]
assert g0==json.load(open(root/'frozen.json'))['g0']
files=[*paths,*map(Path,'run_b7.py freeze.py controllers.py engine.py prior.py graph_cpg.py export.py models.py soup_step.py soup_env.py cortex_l2.py guard.py weights.sha256 LOCK.md'.split()),B1/'soup_env.py',D1/'frozen.json',*[p for p,h in weights.values()]]
for p,h in weights.values():assert sha(p)==h
with open('frozen.json','x') as f:json.dump(dict(cfg=cfg,options=options,dev=scores,arms=arms,labels=labels,g0=g0,sha={str(p):sha(p) for p in files}),f,indent=2)
print(cfg,scores)
