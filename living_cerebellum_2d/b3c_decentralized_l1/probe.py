from guard import *
net=load(1)
for n in [3,4,5,6,7,8,10]:
 for m,k in [(2*n+1,[3,4,5]),(64,[1,2,4,5])]:
    s=t.randn(m,5,24,n,8,device=D)
    a=t.randn_like(s[...,0])
    A=matrices(tree(n))[0]
    def run(i):
        x=s[:,:i].contiguous()
        return net(x,a[:,:i].contiguous(),t.zeros_like(x),A)[0][:,0]
    z=[run(i) for i in k]
    print(n,m,[(z[0]-x).abs().max().item() for x in z])
