from analysis import *
def axes():
    check('frozen','hand24','blind')
    z=np.load('raw/blind_input.npz')['targets']
    rows=[]
    for a in range(4):
        for n in hands:
            data=np.load(filename(True,n,a))
            m=data['metrics'][:,28:42]
            w=data['series'][:,9100:11900,:3].reshape(32,14,200,3)
            for j,t in enumerate(z):
                sel=m[...,7]==j
                assert np.all(sel.sum(1)==1)
                r=m[sel];v=w[sel]
                rows.append(dict(arm=arms[a],hand=n,id=j,wx=t[0],wy=t[1],wz=t[2],K=r[:,1].mean(),cos=r[:,2].mean(),n_pass=int(r[:,3].sum()),pass_rate=r[:,3].mean(),speed=np.linalg.norm(v,axis=-1).mean(),projected_turns=(v@t).sum(-1).mean()*.02/(2*np.pi)))
    write('axis_read',rows)
if __name__=='__main__':axes()
def components():
    rows=[]
    z=np.load('raw/blind_input.npz')['targets']
    for i in range(4):
        m=[];w=[]
        for n in hands:
            d=np.load(filename(True,n,i))
            m.append(d['metrics'][:,28:42]);w.append(d['series'][:,9100:11900].reshape(32,14,200,6))
        m=np.concatenate(m);w=np.concatenate(w)
        goal=z[m[...,7].astype(int)][:,:,None]
        k=2*w[...,:3]*goal*w[...,3:4]/((w[...,:3]**2+goal**2).sum(-1,keepdims=True)+1e-8)
        np.testing.assert_allclose(k.sum(-1).mean(-1),m[...,1],atol=1e-13)
        for group,ids in [('X',[0,3]),('Y',[1,4]),('Z',[2,5]),('Diagonal',list(range(6,14))),('All',list(range(14)))]:
            flag=np.isin(m[...,7],ids)
            q=k[flag];v=m[flag]
            rows.append(dict(arm=arms[i],group=group,n=len(v),passes=int(v[:,3].sum()),cos=v[:,2].mean(),K=v[:,1].mean(),Kx=q[...,0].mean(),Ky=q[...,1].mean(),Kz=q[...,2].mean(),K_1s=q[:,:50].sum(-1).mean(),K_4s=q[:,-50:].sum(-1).mean(),max_clone_velocity_difference=np.abs(w[...,:3]-w[:,:1,:,:3]).max()))
    write('components',rows)
if __name__=='__main__':components()
