from tables import *
h=Path('../s2h1_dexhand_inhand_rotation')
out=[]
for arm in A:
    for root,label in [(h,'S2-H1'),(Path('.'),'S2-H2')]:
        with np.load(root/'raw/blind_input.npz') as x,np.load('raw/blind_input.npz') as y:
            assert all(np.array_equal(x[k],y[k]) for k in ('targets','order','masks'))
        m=np.stack([np.load(root/f'raw/blind_{n}_{arm}.npz')['metrics'][:,28:42] for n in (16,20,24)])
        ids=m[...,7]
        for group,mask in [('All',ids>=0),('X',(ids==0)|(ids==3)),('Y',(ids==1)|(ids==4)),('Z',(ids==2)|(ids==5)),('Diagonal',ids>=6)]:
            a=m[mask]
            out.append(dict(arm=arm,study=label,scope=group,K=a[:,1].mean(),cos=a[:,2].mean(),strict=int(a[:,3].sum()),N=len(a),passed=a[:,3].mean()))
with open('results/h1_descriptive.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
