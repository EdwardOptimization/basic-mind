"""Secondary policy robustness checks. No selection code, no test addresses."""
import numpy as np,subprocess as sp, tempfile,io
from pin import SRC,OUT,Path
from stats import encode

def sensitivity(tmp):
    # Same afferents and hardware. Replace only the allowed FIR of
    # detached pilots in a private build. Evaluate a uniformly weighted
    # kernel and one fixed signed kernel with causal record truncation.
    src=(SRC/'history.cpp').read_text()
    i=src.index('        if(H>8)fast=')
    j=src.index('        now=limit',i)
    src=src[:i]+'''        int h=H%1000;
        i=t%h;
        if(h>=16)fast=fast-ring[(t+h-16)%h]+a;
        if(h>=64)mid=mid-ring[(t+h-64)%h]+a;
        sum=sum-ring[i]+a;ring[i]=y;
        V b=scale(sum,1,lo(t+1,h));
        if(H>=1000){
            V v=h<16?b:scale(fast,1,lo(t+1,16));
            V m=h<64?b:scale(mid,1,lo(t+1,64));
            b=v-scale(m,1,4)+scale(b,2,4);
        }
''' + src[j:]
    src=src.replace('if(H==-1){','if(H==-5)x=V{384,0};\n        if(H==-1){')
    src=src.replace('0,-1,-2,-3,-4,1,8,64,512','-5,1,8,64,512,1001,1008,1064,1512')
    src=src.replace('drift,wander,periodic,cruise,opposite,H1,H8,H64,H512','body_cruise,M1,M8,M64,M512,F1,F8,F64,F512')
    src=src.replace('for(int m:{1,3,4})','for(int m:{3,4})')
    cpp=tmp/'sens.cpp';cpp.write_text(src)
    sp.run(['g++','-std=c++17','-O3','-march=native','-I'+str(SRC),'-fopenmp',cpp,'-o',tmp/'sens'],check=True)
    raw=sp.check_output([tmp/'sens','2048','1970000000'])
    x=np.genfromtxt(io.BytesIO(raw),delimiter=',',names=True,dtype=np.int64)
    output={}
    for m in [3,4]:
        a=x[x['mode']==m]
        assert len(a)==2048
        d={k:float(a[k].mean()) for k in x.dtype.names[2:]}
        for p in ['F','M']:
            diff=a[p+'512']-a[p+'1']
            d[p+'_gain']=float(diff.mean())
            d[p+'_paired_se']=float(diff.std(ddof=1)/np.sqrt(len(diff)))
        output['T'+str(m)]=d
    return {'sensitivity.csv':raw,'sensitivity.json':encode(output).encode()}

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        for k,b in sensitivity(Path(d)).items():
            with (OUT/'score'/k).open('xb') as f:f.write(b)
