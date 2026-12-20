from pathlib import Path
import sys
code=Path('ppo.py').read_text()
exec(code[:code.index('for it in range(steps):')])
d=np.load('raw/actor520.npz')
for i,v in enumerate(actor.parameters()):v.data.copy_(t.from_numpy(d[f'arr_{i}']))
exec(code[code.index('for it in range(steps):'):].replace('sd=.42-.27*min(it/(steps*.9),1.)','sd=.18').replace('=.00055*(1-.82*it/steps)','= .00012*(1-.75*it/steps)'))
