import runtime
from pathlib import Path
from contextlib import ExitStack
with ExitStack() as stack:
    path=Path('results/bouts.csv')
    if path.exists():
        f=stack.enter_context(path.open('rb'))
        out={body:stack.enter_context(Path('results/bouts_'+body+'.csv').open('wb')) for body in ['quad','crawler','hex']}
        header=next(f)
        for fp in out.values():fp.write(header)
        n=0
        for line in f:
            out[line.split(b',',1)[0].decode()].write(line)
            n+=1
        assert n==2112*96
        path.rename('tmp/bouts.csv')
