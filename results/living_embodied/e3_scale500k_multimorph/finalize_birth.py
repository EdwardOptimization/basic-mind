from pathlib import Path
code=Path('ppo.py').read_text()
exec(code[:code.index('for it in range(steps):')])
actor.cpu()
d=np.load('raw/actor520.npz')
for i,v in enumerate(actor.parameters()):v.data.copy_(t.from_numpy(d[f'arr_{i}']))
exec(code[code.index('\nactor.cpu()'):])
