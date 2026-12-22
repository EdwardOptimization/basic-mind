from replay import *
def evolution():
    lines=list(csv.DictReader(open('results/evolution.csv')))
    series=[]
    for g in range(1,76):
        ref=np.load(f'raw/gen{g:02d}.npz')
        for a,r in np.ndindex(4,2):
            row=lines[8*(g-1)+2*a+r].copy()
            h=ref['hist'][a,r].astype(float)
            gene=ref['mean'][a,r,70]
            row.update(g70=gene,theta=.02+.38*(.5+.5*np.tanh(2*np.tanh(gene/2))),
                 one=(h[...,3]==1).mean(),multi=(h[...,3]>1).mean(),full=(h[...,3]==16).mean())
            series.append(row)
    with open('results/recruitment.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(series[0]))
        w.writeheader();w.writerows(series)
    return {key:np.array([float(x[key]) for x in series]).reshape(75,4,2) for key in series[0] if key!='arm'}
if __name__=='__main__':
    d=evolution()
    for k in ('active','theta','K_p2','mean'):
        print(k,d[k][-1],d[k][-10:].mean(0))
