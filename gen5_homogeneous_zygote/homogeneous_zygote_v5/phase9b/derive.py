"""Mechanical port of the 8C shared operator. No dependency at runtime.
Socket geometry, per-cell location of metabolic bookkeeping and the sparse
untied contacts are the only changes to the 8C neural equations.
"""
import hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
def derive():
    s=(here.parent/'phase8c/kernel.hpp').read_text()
    assert hashlib.sha256(s.encode()).hexdigest()=='70fb1a7a1fabbc784750bc996b24f303a1d737587c77680118c6f4b49dc5b3da'
    def edit(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    edit('constexpr int CAP=256,','''#ifndef ARENA_CELLS
#define ARENA_CELLS 1024
#endif
#ifndef UNTIED
#define UNTIED 1
#endif
constexpr int CAP_EVO=16,CAP=ARENA_CELLS,''')
    edit('M_UNITS=16','M_UNITS=4')
    edit('NoMod,StopRate','NoMod,StopRate,TiedClamp')
    edit('struct Edge{I src,w,mu,trace,rw,rm;};','''struct Edge{I src,w,mu,trace,rw,rm;
#if UNTIED
    // One direct and one oblique bouton on each of four neurites.
    I weight[8],elig[8];
#endif
};''')
    edit('Edge aff,out,in[FAN];','''Edge aff,out,in[FAN];
    int flow_ema,synthesis,net;''')
    edit('uint64_t sensory[3]','U sensory')
    edit('frac,flow_ema,internal_cost,recycled','frac,recycled')
    edit('c.out=Edge{};p.muscular++;','''c.out=Edge{};
#if UNTIED
    c.out.src=p.muscular;
#endif
    p.muscular++;''')
    s=s[:s.index('HD void attach')]+'''// 10 primary roots and six independent repeated apertures. Physical root
// numbers are local addresses of the original 8C receptor transducer.
HD int slot(int ix){return ix/16+D*((ix&15)!=0);}
HD int aperture(int id){return id<D?id*16:(id-D)*16+8;}
HD void attach(Pool& p,Cell& c,int& bill,int stock,const Cell* mother=nullptr){
    if(!c.na&&stock>bill+4*TERMINAL){
        int start=roll(p.rng)%D,id=-1;
        // Compete for unoccupied root families before parallel apertures.
        for(int j=0;j<BUNDLES;j++){
            int i=j<D?(start+j)%D:D+(start+j-D)%(BUNDLES-D);
            if(!(p.sensory&(1u<<i))){id=i;break;}
        }
        if(id>=0){
            c.aff={I(aperture(id))};c.na=4;
            if(mother&&mother->na&&c.aff.src/16==mother->aff.src/16){
                c.aff.w=mother->aff.w;c.aff.mu=mother->aff.mu;
            }
            p.sensory|=1u<<id;
            p.created+=4;bill+=4*TERMINAL;
        }
    }
    if(c.na&&!c.no&&!p.muscular&&stock>bill+4*TERMINAL)terminal(p,c,bill);
}
''' +s[s.index('HD void germ'):]
    edit('for(auto& bits:p.sensory)bits=0;','p.sensory=0;')
    edit('p.frac=p.internal_cost=p.recycled=0;p.flow_ema','p.frac=p.recycled=0;p.z[0].flow_ema')
    edit('p.sensory[a.aff.src/64]&=~(uint64_t(1)<<(a.aff.src%64));','p.sensory&=~(1u<<slot(a.aff.src));')
    edit('t=Cell{};p.divisions++','t=Cell{};t.flow_ema=c.flow_ema;p.divisions++')
    edit('if(p.muscular<M_UNITS','if(t.na && p.muscular<M_UNITS')
    edit('int cap,int net,int stock','int cap,int stock')
    edit('Cell& c=p.z[i];U draw','Cell& c=p.z[i];int net=c.net;U draw')
    edit('''int net=bound(de+p.internal_cost-p.flow_ema/32,2048),n=p.n,echo=0;
    p.flow_ema+=bound(net,128);''','''int n=p.n,echo=0;''')
    edit('integrate(p.z[i],g,p,f,net,cut','''Cell& self=p.z[i];
        self.net=bound(de+self.synthesis-self.flow_ema/32,2048);
        self.flow_ema+=bound(self.net,128);
        integrate(p.z[i],g,p,f,self.net,cut''')
    edit('send(c.out,g,x,c.activity,echo,net,','send(c.out,g,x,c.activity,echo,c.net,')
    edit('''develop(p,g,cap,net,stock,level,bill);
    p.internal_cost=bill-oldbill;''','''develop(p,g,cap,stock,level,bill);
    for(int i=0;i<p.n;i++)p.z[i].synthesis=bill-oldbill;''')
    edit('int supply=0){','int supply,const I* membrane){')
    edit('    m+=(mod*mean','''#if UNTIED
    // Each residual contact samples only its own presynaptic potential
    // and the local postsynaptic membrane. Both signs can be reinforced.
    // Each endpoint has its own incident oblique current, including the
    // four muscle endplates. Tying clamps both the write and the current.
    if(cut!=TiedClamp){
        const int alt=1+int(e.src)%3;
        const int teacher=bound(net+net*ab(net)/256,1536);
        for(int k=0;k<M;k++){
            int j=(k+alt)&3;
            for(int d=0;d<2;d++){
                int b=k+d*M, voltage=x[d?j:k];
                if(cut!=Fixed){
                    int coincidence=bound(voltage*int(membrane[k])/512,2048);
                    int update=teacher*int(e.elig[b])*(128+g[8])/33554432;
                    e.weight[b]=bound(int(e.weight[b])+update,192);
                    e.elig[b]=bound((int(e.elig[b])*(220+g[26]/5)+coincidence*43)/256,2048);
                }
                a[k]+=voltage*int(e.weight[b])/4;
            }
        }
    }
#endif
    m+=(mod*mean''')
    assert s.count('(c.last_ca+17));c.ca_max')==3
    s=s.replace('(c.last_ca+17));c.ca_max','(c.last_ca+17),c.s);c.ca_max')
    return s
if __name__=='__main__':
    import sys
    out=here/'kernel.hpp'
    if '--check' in sys.argv:assert out.read_text()==derive()
    else:out.write_text(derive())
