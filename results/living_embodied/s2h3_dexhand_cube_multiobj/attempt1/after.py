from pipeline import *
import verify
if __name__=='__main__':
    check('initial','native')
    verify.replay_pgpe()
    seal('training',['raw/evolution.npz','results/timing.json','results/evolution.csv',*sorted(Path('raw').glob('g[0-9]*.npz'))])
    health()
    blind()
    import analysis
    analysis.analyze()
