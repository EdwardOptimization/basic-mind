import runtime
from pipeline import *
from analysis import write
check('blind','frozen','champion')
order=np.load('raw/blind_input.npz')['order']
passed=[];extra=[]
for i,a in enumerate(arms):
    for n in hands:
        with np.load(filename(True,n,i)) as f:
            m=f['metrics']
            read=m[:,64:96,:]
            for s,t in np.argwhere(read[:,:,4]):
                passed.append(dict(arm=a,n=n,seed=8101+s,index=t,state=order[s,t+64],K=read[s,t,1],rel_err=read[s,t,3],previous_K=m[s,63+t,1]))
            for k,v in enumerate(['online_1','online_2','recall']):
                mask=order[:,32*k:32*(k+1)]!=12
                r=m[:,32*k:32*(k+1)][mask]
                extra.append(dict(arm=a,n=n,phase=v,moving_K=r[:,1].mean(),signed_K=r[:,9].mean(),cos=r[:,2].mean(),passes=int(r[:,4].sum())))
write('pass_events',passed)
write('moving',extra)
