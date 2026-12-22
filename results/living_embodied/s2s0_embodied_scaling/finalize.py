from analysis import *
def extra():
    curve=[]
    for a in ARMS:
        log=[r for r in rows('results/evolution.csv') if r['arm']==a]
        for k in range(5):
            chunk=log[30*k:30*k+30]
            curve.append([a,k*15+1,k*15+15,*[np.mean([float(x[f]) for x in chunk]) for f in ['mean','K_p1','K_p2','signed','active']]])
    table('results/epochs.csv','arm start end fitness K_p1 K_p2 signed active',curve)
    eq=[]
    for a in 'CD':
        for body in BODIES:
            ref=np.load(f'raw/blind_{body}_{a}4.npz')
            x=ref['trace'];u=ref['bouts']
            for m in CAPS:
                z=np.load(f'raw/blind_{body}_{a}{m}.npz')
                y=z['trace'];v=z['bouts']
                eq.append([a,body,m,y[:,:,0].max(),(y[:,15999,0]>16).sum(),int(x.tobytes()==y.tobytes()),int(u.tobytes()==v.tobytes()),abs(x-y).max(),abs(v-u).max()])
    table('results/identity.csv','arm body M max_active above16_seeds trace_identical_to_4 bouts_identical_to_4 trace_error bout_error',eq)
    genomes=np.load('raw/champions.npz')['dna']
    table('results/thresholds.csv','arm g70 theta',[[ARMS[i],v,.02+.58*(.5+.5*np.tanh(2*np.tanh(.5*v)))] for i in [2,3] for v in [float(genomes[i,70])]])
    for stage in ['pre','champion']:
        g=json.loads(Path(f'results/stable_{stage}.json').read_text())
        table(f'results/{stage}_scaling.csv','arm n group factor tick0 full after_first',([a,*d.values()] for a in ARMS for d in g['arms'][a]['scaling']))
if __name__=='__main__':extra()
