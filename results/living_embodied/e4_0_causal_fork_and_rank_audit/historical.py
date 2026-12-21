from common import *
m=sim(8)
seeds=list(range(101,109))
data=m.weather(seeds,16500)
variants={'E1c':'../e1c_warp_aligned/native.so','E3':str(B/'native8.so'),**{v:f'./{v}.so' for v in ('native8','contract','vector','errno','fastvec','fastall')}}
traces={}
for name,path in variants.items():
    m.lib=ct.CDLL(path)
    assert m.lib.init()==0
    # Original batch API. Use a 3000-tick stride and exactly the original long prefix.
    w,g,no=data
    w=w[:,:3000].copy();no=no[:,:3000].copy()
    y=np.empty((8,22)); t=np.empty((8,3000,32)); x=dna[:1].astype(float);c=cfg(8)
    m.lib.batch(1,8,3000,13500,15000,m.ptr(w),m.ptr(g),ct.c_void_p(no.ctypes.data),m.ptr(c),m.ptr(x),2,m.ptr(y),m.ptr(t))
    traces[name]=t[:,:,[0,1,2,9,10,11,*range(16,24)]].copy()
    print(name,t[:,:1500,0].mean()*1000)
with open('results/build.csv','w') as f:
    o=csv.writer(f);o.writerow(['variant','seed','healthy','storm','first_action_diff_tick_vs_E3','maxdiff_E3','maxdiff_E1c','bitdiff_E3','bitdiff_E1c'])
    for name,t in traces.items():
        for i,s in enumerate(seeds):
            a=t[i];b=traces['E3'][i];c=traces['E1c'][i]
            diff=np.flatnonzero((a[:,6:].view('u8')!=b[:,6:].view('u8')).any(1))
            o.writerow([name,s,*[1000*v[:,0].mean() for v in np.split(a,2)],diff[0] if len(diff) else -1,abs(a-b).max(),abs(a-c).max(),(a.view('u8')!=b.view('u8')).sum(),(a.view('u8')!=c.view('u8')).sum()])
