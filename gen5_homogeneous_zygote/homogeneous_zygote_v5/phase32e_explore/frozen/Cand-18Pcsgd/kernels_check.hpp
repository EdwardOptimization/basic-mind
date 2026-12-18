#pragma once
#include "base.hpp"
namespace pc_base { using namespace tide;
// A common cell in each build. No state outside the cellular tissue.
#ifndef ARENA_CELLS
#define ARENA_CELLS 1024
#endif
#ifndef UNTIED
#define UNTIED 1
#endif
constexpr int CAP_EVO=16,CAP=ARENA_CELLS,M=4,A=4,FAN=16,O=4,LENGTH=80,RADIX=512;
constexpr int M_UNITS=1,ROOTS=4*(BUNDLES+M_UNITS),CELL_RENT=1,PERIPH_RENT=1,INTERNAL_RENT=1;
constexpr int SPLIT=10,AXON=1,TERMINAL=2;
struct DNA{int8_t x[LENGTH];};
enum Cut{Intact,Single,Isolate,Synchronize,Fixed,NoMod,StopRate,NoAssoc,NoValue,Silent};
struct Edge{I src;
    I weight[16],elig[16],rem[16],phase_rem[16];
};
struct Cell{
    I s[M],alpha[M],carry[M],quad[M],activity,dend,noise,na,degree,no;
    Edge aff,out,in[FAN];
    I charge[4],axial[4];
    int flow_ema,synthesis; I net,refractory;
    I ac[4],mus[4],recent[4],pre[4];
    U oscillator;
};
struct Pool{
    Cell z[CAP];Motor copy;U rng;int muscular;U sensory;
    int n,divisions,deaths,bonded,pruned,created,lost,frac,recycled;
};
HD int squash(int x){return bound(x,1024);}
HD int receptor(const Cell& c,int k){
    return (c.aff.src/16)*K+16*c.quad[k]+(c.aff.src&15);
}
HD int used_sites(unsigned n){
#ifdef __CUDA_ARCH__
    return __popc(n);
#else
    return __builtin_popcount(n);
#endif
}
HD void appose(Edge& e,const I* into,const I* from){
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        V a=cardinal(into?into[i]:i), b=cardinal(from?from[j]:j);
        e.weight[4*i+j]=I(dot(a,b)/4096);
    }
}
// Bipolar receptive fields on neighbouring, independently shuffled
// membranes. Contacts in every row and column sum to zero at sprouting.
HD void sprout(Edge& e,const Cell& c,const Cell& b){
    U texture=mix(c.oscillator^b.oscillator);
    int main=10+int(texture%5);
    int side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(c.quad[i])-int(b.quad[j]))&3;
        e.weight[i*4+j]=I((d&1?side:main)*(d>1?-1:1));
    }
}
HD void terminal(Pool& p, Cell& c,int& bill){
    c.no=4;c.out=Edge{};
    U u=mix(c.oscillator ^ 0x9e3779b9u);
    I out_quad[4]={};
    for(int k=0;k<4;k++){int q=int(roll(u)%U(k+1));out_quad[k]=out_quad[q];out_quad[q]=I(k);}
    U texture=mix(u);
    int main=10+int(texture%5),side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(out_quad[i])-int(c.quad[j]))&3;
        c.out.weight[4*i+j]=I((d&1?side:main)*(d>1?-1:1));
    }
    p.muscular++;
    p.created+=4;bill+=4*TERMINAL;
}
// Six optical/chemical arrays, a mechanoreceptor and a force array.
HD int slot(int ix){return ix/16-2*(ix/16>=8);}
HD int aperture(int id){return 16*(id+2*(id>=6));}
HD void attach(Pool& p,Cell& c,int& bill,int stock){
    if(!c.na&&stock>bill+4*TERMINAL){
        int start=roll(p.rng)%BUNDLES,id=-1;
        // Compete for unoccupied root families before parallel apertures.
        for(int j=0;j<BUNDLES;j++){
            int i=(start+j)%BUNDLES;
            if(!(p.sensory&(1u<<i))){id=i;break;}
        }
        if(id>=0){
            c.aff={I(aperture(id))};c.na=4;
            appose(c.aff,c.quad,nullptr);
            p.sensory|=1u<<id;
            p.created+=4;bill+=4*TERMINAL;
        }
    }
    if(!c.no&&!p.muscular&&stock>bill+4*TERMINAL)terminal(p,c,bill);
}
HD void germ(Pool& p,U key){
    p.n=1;p.rng=mix(key);p.z[0]=Cell{};p.copy={};p.muscular=0; p.sensory=0;
    p.divisions=p.deaths=p.bonded=p.pruned=p.created=p.lost=p.frac=p.recycled=0;p.z[0].flow_ema=-32*BASE;
    for(int i=0;i<M;i++){
        int j=roll(p.rng)%(i+1);
        p.z[0].quad[i]=p.z[0].quad[j];p.z[0].quad[j]=i;
    }
    p.z[0].oscillator=mix(key^1737);
    int bill=0;attach(p,p.z[0],bill,BIRTH);p.created=0;
}
HD I accumulate(I old,int step,I& rest,int limit,int ligand=0,int trace=0){
    // A single fixed-point reduction after multiplying both factors.
    // Electrical error and ligand modulation share a signed sub-LSB remainder.
    int a=step+rest+(ligand*trace)/65536,z=old+a/1024;
    rest=I(ab(z)<limit?a%1024:0);
    return I(bound(z,limit));
}
// Each cell has homologous electrical and ligand-mediated currents.
// Local contact matrices are indexed post x pre. A signed, sub-LSB
// update includes a two-factor residual and a chemical eligibility term.
HD void contacts(Edge& e,const int* x,const int* aff,const I* post,
              int* drive,int* ac,const int8_t* g,int chem,int rate,int cut,int gain=0){
    int total=1;
    for(int j=0;j<4;j++)total+=sq(aff[j]);
    int step=rate*1048576/(65536+total);
    int residual[4];
    for(int i=0;i<4;i++){
        int a=0,y=0;
        for(int j=0;j<4;j++){
            int w=e.weight[i*4+j];
            a+=w*x[j];y+=w*aff[j];
        }
        // The receptor and the motor are single junctions. Distributed
        // dendrites return signed Q8 currents to one somatic accumulator.
        if(gain){drive[i]+=gain*a;ac[i]+=gain*y;}
        else {drive[i]+=a/256;ac[i]+=y/256;}
        residual[i]=cut==NoAssoc?0:bound(int(post[i])-y/256,1024)*step;
    }
    if(cut==Fixed)return;
    int plastic=cut==NoValue?0:chem;
    // max |step * err * aff| <= 334 * 2048 * 1024 by AM-GM
#ifndef __CUDACC__
#pragma GCC ivdep
#endif
    for(int b=0;b<16;b++){
        int j=b%4,i=b/4;
        // Q3 eligibility, residual retained before a single reduction.
        // 3/2048 = 8 * 48 / (256 * 1024). Preserve the old physical units.
        int raw=bound(x[j]*int(post[i]),1048576);
        int q=e.elig[b]*(208+g[26]/10)*8+3*raw+e.phase_rem[b];
        int delta=residual[i]*aff[j]/256+e.rem[b]+int(L(plastic)*e.elig[b]*(16+(128+int(g[66]))/2)/524288);
        int v=e.weight[b]+delta/16384;
        e.rem[b]=I(ab(v)<352?delta%16384:0);
        e.weight[b]=I(bound(v,352));
        e.elig[b]=I(bound(q/2048,16384));
        e.phase_rem[b]=I(q%2048);
    }
}
HD int resistance(int conduct){return 1;}
HD int reduce_current(int x,I& rem){
    int total=x+rem;rem=I(total%256);
    return total/256;
}
// Somatic electrotonic integration of neighbouring signals only.
HD void integrate(Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    int a[M]={},ac[M]={},z[M]={};
    int teacher=bound(net+net*ab(net)/128,1536);
    int chem=teacher*(128+g[15]);
    if(c.na){
        Edge& e=c.aff;
        int v[4],x[4],r[4],dc=0;
        for(int j=0;j<4;j++){
            int k=(e.src/16)*K+16*j+(e.src&15);
            v[j]=channel(f,k,wire);
            dc+=v[j];
        }
        dc/=4;
        for(int j=0;j<4;j++){
            int diff=v[j]-dc;
            x[j]=bound(dc*int(g[0])/32+diff*(96+int(g[3])/2)/32,2048);
            r[j]=bound(diff,1024);
        }
        contacts(e,x,r,c.s,a,ac,g,chem,4+(128+int(g[8])),cut);
    }
    int shunt=0,shunt_sum=0,conduct_sum=0,active_deg=0,z_sum[M]={},routed_sum[M]={};
    int degree=cut==Isolate?0:c.degree;
    for(int j=0;j<degree;j++){
        Edge& e=c.in[j];const Cell& b=p.z[e.src];
        if(cut==Silent && !b.na && !b.no)continue;
        int x[4],r[4];
        for(int k=0;k<4;k++){x[k]=b.s[k];r[k]=b.ac[k];}
        int conduct=0;for(int v=0;v<16;v++)conduct+=ab(e.weight[v]);conduct/=4;
        int sh=lo(256,b.activity*12)*conduct/(64+conduct);
        conduct_sum+=conduct;shunt_sum+=sh;++active_deg;
        contacts(e,x,r,c.s,z_sum,routed_sum,g,chem,4+(128+int(g[10])),cut,1);
    }
    if(active_deg>0){
        shunt=shunt_sum*32/(48+conduct_sum);
        for(int k=0;k<M;k++){
            z[k]=reduce_current(int(L(z_sum[k])*32/(48+conduct_sum)),c.charge[k]);
            ac[k]+=reduce_current(int(L(routed_sum[k])*32/(48+conduct_sum)),c.axial[k]);
        }
    }
    int act=0,wide=0;for(int k=0;k<4;k++)wide=hi(wide,ab(a[k]+z[k]));
    for(int k=0;k<4;k++){
        int q=(a[k]+z[k]*(128+g[62]/8)/128)*1890/hi(1890,wide);
        int raw=g[30]+c.noise*int(g[34])/192+(g[31]*c.s[k]+g[32]*q+g[33]*c.dend+g[34]*c.noise+g[35]*net+g[36]*c.activity+g[64]*level)/4096;
        int h=128+bound(raw,127);
        c.alpha[k]=cut==StopRate?129:1+(h*h*2)/(256+shunt*shunt/260);
        int dx=(bound(q+c.s[k]*g[39]/1024,2048)-c.s[k])*c.alpha[k]+c.carry[k];
        next[k]=c.s[k]+dx/RADIX;c.carry[k]=dx%RADIX;
        act+=ab(next[k]);c.ac[k]=bound(ac[k],624);
    }
    c.dend=bound(act/4-c.activity,2048);c.activity=act/4;
}
HD void contract(Cell& c,const int8_t* g,int cut,int* sum,const Wiring* wire){
    int r[4],x[4],a[4]={},vel[4]={},power=0;
    for(int i=0;i<4;i++){r[i]=c.ac[i];x[i]=c.s[i];}
    for(auto w:c.out.weight)power+=w*w;
    int scale=power/1024;
    int rate=(270+g[9]/2)*1900/(1900+sq(lo(scale,1000)));
    contacts(c.out,x,r,c.recent,a,vel,g,c.net*(128+g[16]),rate,cut);
    for(int k=0;k<4;k++)c.mus[k]=bound(a[k]*(96+g[77]/2)/4,26000);
    int den=1;
    for(int k=0;k<4;k++)den+=sq(c.mus[k]/4);
    int norm0=hi(1,root(den)*4);
    for(int k=0;k<4;k++){
        int j=wire?wire->out[k]:k,v=c.mus[k];
        sum[j]+=v;
        c.pre[k]+=(v*260/norm0-c.pre[k])/6;
        c.recent[k]+=(c.pre[k]-c.recent[k])/9;
    }
}
HD void remove_cell(Pool& p,int i){
    Cell& a=p.z[i];
    if(a.na)p.sensory&=~(1u<<slot(a.aff.src));
    if(a.no)--p.muscular;
    int top=--p.n;p.deaths++;p.pruned+=a.degree;p.lost+=a.na+a.no;
    if(i!=top)a=p.z[top];
    for(int j=0;j<p.n;j++){
        Cell& c=p.z[j];
        for(int l=c.degree-1;l>=0;l--){
            if(c.in[l].src==i){
                --c.degree;c.in[l]=c.in[c.degree];p.pruned++;
            }else if(c.in[l].src==top)c.in[l].src=i;
        }
    }
}
HD int peripheral(const Pool& p){return 8+p.created-p.lost;}
HD int upkeep(const Pool& p){
    return p.frac+CELL_RENT*p.n+PERIPH_RENT*peripheral(p)+INTERNAL_RENT*4*(p.bonded-p.pruned);
}
// Competition on the postsynaptic membrane. Never discard a high
// conductance contact just because its index was sampled.
HD int strength(const Edge& e){
    int q=0;for(int k=0;k<16;k++)q+=16*ab(e.weight[k])+ab(e.elig[k])/8;
    return q;
}
HD bool removable(const Pool& p,const Cell& c,const Edge& e){
    return true;
}
HD int weakest(const Pool& p,const Cell& c){
    int low=-1,score=0;
    for(int k=0;k<c.degree;k++)if(removable(p,c,c.in[k])){
        int v=strength(c.in[k]);
        if(low<0||v<score){low=k;score=v;}
    }
    return low;
}
HD void dock(Pool& p,Cell& c,int j,int& bill){
    int d=c.degree;
    if(d==FAN){
        d=weakest(p,c);
        if(d<0)return;
        if(strength(c.in[d])>=16*(24+lo(104,p.z[j].activity)))return;
        p.pruned++;
    }else ++c.degree;
    c.in[d]={I(j)};sprout(c.in[d],c,p.z[j]);
    p.bonded++;bill+=AXON;
}
HD void divide_cell(Pool& p,Cell& c,int i,int& bill,int stock,const int8_t* g){
    int j=p.n++;Cell& t=p.z[j];t=Cell{};t.flow_ema=c.flow_ema;p.divisions++;bill+=SPLIT;
    int dv=24+ab(int(g[60]));
    int interval=4+(128+g[53])/36;
    t.refractory=interval+int(roll(p.rng)%7);
    c.refractory=interval+int(roll(p.rng)%7);
    t.noise=bound(c.noise+dv,512);c.noise=bound(c.noise-dv,512);
    for(int k=0;k<M;k++){
        int delta=(int(roll(p.rng)%65)-32)*(1+ab(int(g[61])))/64;
        t.s[k]=squash(c.s[k]+delta);c.s[k]=squash(c.s[k]-delta);
        t.alpha[k]=c.alpha[k];t.quad[k]=c.quad[k];
    }
    t.oscillator=mix(p.rng);
    U w=t.oscillator;
    for(int k=0;k<M;k++){
        int j=roll(w)%(k+1);t.quad[k]=t.quad[j];t.quad[j]=I(k);
    }
    attach(p,t,bill,stock);
    dock(p,t,i,bill);dock(p,p.z[i],j,bill);
    if(j>1){
        int prev=-1;
        for(int rep=0;rep<2;rep++){
            int l=int(roll(w)%U(j));
            if(l!=i&&l!=prev){
                prev=l;
                if(int(roll(w)%256u)<12*(FAN+1-p.z[l].degree)){
                    dock(p,p.z[l],j,bill);
                    dock(p,t,l,bill);
                }
            }
        }
    }
}
HD void develop(Pool& p,const int8_t* g,int cap,int stock,int level,int& bill){
    int prior_deaths=p.deaths;
    for(int i=p.n-1;i>=0;i--){
        Cell& c=p.z[i];int net=c.net;U draw=roll(p.rng);
        // Usable chemical potential per unit of membrane and translation
        // machinery. Demand is intensive; no preferred number of cells.
        int energy=pos(stock-bill);
        int energy_density=pos(energy-BIRTH)/(1+(upkeep(p)-p.frac)/4);
        int strain=pos(BIRTH-energy)/32;
        int enzyme=lo(96,40+g[48]/6+g[51]*c.dend/4096);
        // A short, finite cleavage reserve. No ongoing stimulation by
        // constant illuminance. Anabolism requires positive energy density.
        int basal=lo(1024,lo(2850,pos(energy-BIRTH+2850))*64/(64+(upkeep(p)-p.frac)));
        int supply=pos(BASE+c.flow_ema/32);
        int coverage=lo(1024,supply*38);
        int funding=coverage*210/(100+upkeep(p)-p.frac);
        int fuel=lo(1024,basal+funding+lo(1620,energy_density)*(148+g[52])/128);
        int divide=lo(42+lo(50,energy_density),pos(enzyme+g[49]/8+g[50]*c.activity/4096))*fuel/256;
        int deficit=lo(1024,strain*(1024-coverage)/1024);
        int die=lo(8000,pos(deficit-205)*(245+g[54])/38)+pos(g[55]*c.activity+g[56]*c.dend+g[57]*net)/8192;
        if(p.n>1 && int(draw&65535u)<die){
            bill-=SPLIT/2;p.recycled++;
            remove_cell(p,i);continue;
        }
        if(c.refractory>0)--c.refractory;
        else if(p.n<cap && stock>bill+SPLIT+2*AXON+8*TERMINAL && int(draw>>16)<
            131*divide
        ){
            divide_cell(p,c,i,bill,stock,g);
        }
        int drop=g[68]-124+(g[69]*c.activity+g[70]*c.dend+g[71]*level)/2048;
        if(c.degree&&int((draw>>4)&8191)<drop){
            int l=weakest(p,c);if(l>=0){--c.degree;c.in[l]=c.in[c.degree];p.pruned++;}
        }
        int q=g[72]-120+(g[73]*c.activity+g[74]*level+g[75]*c.dend+g[76]*net)/512;
        if(p.n>1&&stock>bill+AXON&&int((draw>>9)&16383)<q){
            int j=roll(p.rng)%p.n,ok=i!=j;
            for(int l=0;l<c.degree;l++)ok&=j!=c.in[l].src;
            if(ok)dock(p,c,j,bill);
        }
    }
    if((p.deaths!=prior_deaths||!p.muscular)&&peripheral(p)<ROOTS)
        for(int j=0;j<p.n&&peripheral(p)<ROOTS;j++)
            if(p.z[j].na<A||p.z[j].no<O)attach(p,p.z[j],bill,stock);
}
HD void synchronize(Pool& p){
    if(p.n>1){
        int total=0,local=0,coord[M]={},rate[M]={},fraction[M]={};
        for(int i=0;i<p.n;i++){total+=p.z[i].activity;local+=p.z[i].dend;}
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            coord[k]+=p.z[i].s[k];rate[k]+=p.z[i].alpha[k];fraction[k]+=p.z[i].carry[k];
        }
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            Cell& c=p.z[i];c.noise=0;c.activity=total/p.n;c.dend=local/p.n;
            c.s[k]=coord[k]/p.n;c.alpha[k]=rate[k]/p.n;c.carry[k]=fraction[k]/p.n;
        }
    }
}
HD Motor tick(Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill,const Wiring* wire=nullptr){
    auto g=dna.x;
    int n=p.n,echo=0;
    int level=lo(2800,root(pos(stock-BIRTH)*5))-lo(1024,pos(BIRTH-stock)/32);
    int sum[M]={},avg[M]={},rates[M]={};
    I next[M];
    for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/2048;p.frac=cost%2048;
    // Serial membrane relaxation. New branches conduct into older
    // neighbours in the same interval; feedback traverses one delay.
    for(int i=n-1;i>=0;i--){
        Cell& self=p.z[i];
        self.net=bound(de+self.synthesis-self.flow_ema/32,2048);
        self.flow_ema+=bound(self.net,128);
        integrate(p.z[i],g,p,f,self.net,cut,next,echo,level,wire);
        for(int k=0;k<M;k++)p.z[i].s[k]=next[k];
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=next[k];rates[k]+=p.z[i].alpha[k];}
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.s[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
        }
        if(c.no){
            contract(c,g,cut,sum,wire);
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        sum[k]=sum[k]/hi(1,p.muscular);
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    const int lim=lo(416,264+g[6]);
    const int scale0=hi(lim,root(s2+sq(96)));
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes synthesis from the external teaching flux.
    int oldbill=bill;
    develop(p,g,cap,stock,level,bill);
    for(int i=0;i<p.n;i++)p.z[i].synthesis=bill-oldbill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
}

#pragma once
#include "base.hpp"
namespace pcs_test { using namespace tide;
// A common cell in each build. No state outside the cellular tissue.
#ifndef ARENA_CELLS
#define ARENA_CELLS 1024
#endif
#ifndef UNTIED
#define UNTIED 1
#endif
constexpr int CAP_EVO=16,CAP=ARENA_CELLS,M=4,A=4,FAN=16,O=4,LENGTH=80,RADIX=512;
constexpr int M_UNITS=1,ROOTS=4*(BUNDLES+M_UNITS),CELL_RENT=1,PERIPH_RENT=1,INTERNAL_RENT=1;
constexpr int SPLIT=10,AXON=1,TERMINAL=2;
struct DNA{int8_t x[LENGTH];};
enum Cut{Intact,Single,Isolate,Synchronize,Fixed,NoMod,StopRate,NoAssoc,NoValue,Silent};
struct Edge{I src;
    I weight[16],elig[16],rem[16],phase_rem[16];
};
struct Cell{
    I s[M],alpha[M],carry[M],quad[M],activity,dend,noise,na,degree,no;
    Edge aff,out,in[FAN];
    I charge[4],axial[4];
    int flow_ema,synthesis; I net,refractory;
    I ac[4],mus[4],recent[4],pre[4];
    U oscillator;
};
struct Pool{
    Cell z[CAP];Motor copy;U rng;int muscular;U sensory;
    int n,divisions,deaths,bonded,pruned,created,lost,frac,recycled;
};
HD int squash(int x){return bound(x,1024);}
HD int receptor(const Cell& c,int k){
    return (c.aff.src/16)*K+16*c.quad[k]+(c.aff.src&15);
}
HD int used_sites(unsigned n){
#ifdef __CUDA_ARCH__
    return __popc(n);
#else
    return __builtin_popcount(n);
#endif
}
HD void appose(Edge& e,const I* into,const I* from){
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        V a=cardinal(into?into[i]:i), b=cardinal(from?from[j]:j);
        e.weight[4*i+j]=I(dot(a,b)/4096);
    }
}
// Bipolar receptive fields on neighbouring, independently shuffled
// membranes. Contacts in every row and column sum to zero at sprouting.
HD void sprout(Edge& e,const Cell& c,const Cell& b){
    U texture=mix(c.oscillator^b.oscillator);
    int main=10+int(texture%5);
    int side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(c.quad[i])-int(b.quad[j]))&3;
        e.weight[i*4+j]=I((d&1?side:main)*(d>1?-1:1));
    }
}
HD void terminal(Pool& p, Cell& c,int& bill){
    c.no=4;c.out=Edge{};
    U u=mix(c.oscillator ^ 0x9e3779b9u);
    I out_quad[4]={};
    for(int k=0;k<4;k++){int q=int(roll(u)%U(k+1));out_quad[k]=out_quad[q];out_quad[q]=I(k);}
    U texture=mix(u);
    int main=10+int(texture%5),side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(out_quad[i])-int(c.quad[j]))&3;
        c.out.weight[4*i+j]=I((d&1?side:main)*(d>1?-1:1));
    }
    p.muscular++;
    p.created+=4;bill+=4*TERMINAL;
}
// Six optical/chemical arrays, a mechanoreceptor and a force array.
HD int slot(int ix){return ix/16-2*(ix/16>=8);}
HD int aperture(int id){return 16*(id+2*(id>=6));}
HD void attach(Pool& p,Cell& c,int& bill,int stock){
    if(!c.na&&stock>bill+4*TERMINAL){
        int start=roll(p.rng)%BUNDLES,id=-1;
        // Compete for unoccupied root families before parallel apertures.
        for(int j=0;j<BUNDLES;j++){
            int i=(start+j)%BUNDLES;
            if(!(p.sensory&(1u<<i))){id=i;break;}
        }
        if(id>=0){
            c.aff={I(aperture(id))};c.na=4;
            appose(c.aff,c.quad,nullptr);
            p.sensory|=1u<<id;
            p.created+=4;bill+=4*TERMINAL;
        }
    }
    if(!c.no&&!p.muscular&&stock>bill+4*TERMINAL)terminal(p,c,bill);
}
HD void germ(Pool& p,U key){
    p.n=1;p.rng=mix(key);p.z[0]=Cell{};p.copy={};p.muscular=0; p.sensory=0;
    p.divisions=p.deaths=p.bonded=p.pruned=p.created=p.lost=p.frac=p.recycled=0;p.z[0].flow_ema=-32*BASE;
    for(int i=0;i<M;i++){
        int j=roll(p.rng)%(i+1);
        p.z[0].quad[i]=p.z[0].quad[j];p.z[0].quad[j]=i;
    }
    p.z[0].oscillator=mix(key^1737);
    int bill=0;attach(p,p.z[0],bill,BIRTH);p.created=0;
}
HD I accumulate(I old,int step,I& rest,int limit,int ligand=0,int trace=0){
    // A single fixed-point reduction after multiplying both factors.
    // Electrical error and ligand modulation share a signed sub-LSB remainder.
    int a=step+rest+(ligand*trace)/65536,z=old+a/1024;
    rest=I(ab(z)<limit?a%1024:0);
    return I(bound(z,limit));
}
// Each cell has homologous electrical and ligand-mediated currents.
// Local contact matrices are indexed post x pre. A signed, sub-LSB
// update includes a two-factor residual and a chemical eligibility term.
HD void contacts(Edge& e,const int* x,const int* aff,const I* post,
              int* drive,int* ac,const int8_t* g,int chem,int rate,int cut,int gain=0){
    int total=1;
    for(int j=0;j<4;j++)total+=sq(aff[j]);
    int plastic=cut==NoValue?0:chem;
    int quiet=16+(128+int(g[67]));
    int mod=lo(256,quiet+ab(plastic)/512);
    int step=int(L(rate)*mod*4096/(65536+total));
    int residual[4];
    for(int i=0;i<4;i++){
        int a=0,y=0;
        for(int j=0;j<4;j++){
            int w=e.weight[i*4+j];
            a+=w*x[j];y+=w*aff[j];
        }
        // The receptor and the motor are single junctions. Distributed
        // dendrites return signed Q8 currents to one somatic accumulator.
        if(gain){drive[i]+=gain*a;ac[i]+=gain*y;}
        else {drive[i]+=a/256;ac[i]+=y/256;}
        residual[i]=cut==NoAssoc?0:bound(int(post[i])-y/256,1024)*step;
    }
    if(cut==Fixed)return;
    // max |step * err * aff| <= 334 * 2048 * 1024 by AM-GM
#ifndef __CUDACC__
#pragma GCC ivdep
#endif
    for(int b=0;b<16;b++){
        int j=b%4,i=b/4;
        // Q3 eligibility, residual retained before a single reduction.
        // 3/2048 = 8 * 48 / (256 * 1024). Preserve the old physical units.
        int raw=bound(x[j]*int(post[i]),1048576);
        int q=e.elig[b]*(208+g[26]/10)*8+3*raw+e.phase_rem[b];
        int delta=residual[i]*aff[j]/256+e.rem[b]+int(L(plastic)*e.elig[b]*(16+(128+int(g[66]))/2)/524288);
        int v=e.weight[b]+delta/16384;
        e.rem[b]=I(ab(v)<352?delta%16384:0);
        e.weight[b]=I(bound(v,352));
        e.elig[b]=I(bound(q/2048,16384));
        e.phase_rem[b]=I(q%2048);
    }
}
HD int resistance(int conduct){return 1;}
HD int reduce_current(int x,I& rem){
    int total=x+rem;rem=I(total%256);
    return total/256;
}
// Somatic electrotonic integration of neighbouring signals only.
HD void integrate(Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    int a[M]={},ac[M]={},z[M]={};
    int teacher=bound(net+net*ab(net)/128,1536);
    int chem=teacher*(128+g[15]);
    if(c.na){
        Edge& e=c.aff;
        int v[4],x[4],r[4],dc=0;
        for(int j=0;j<4;j++){
            int k=(e.src/16)*K+16*j+(e.src&15);
            v[j]=channel(f,k,wire);
            dc+=v[j];
        }
        dc/=4;
        for(int j=0;j<4;j++){
            int diff=v[j]-dc;
            x[j]=bound(dc*int(g[0])/32+diff*(96+int(g[3])/2)/32,2048);
            r[j]=bound(diff,1024);
        }
        contacts(e,x,r,c.s,a,ac,g,chem,4+(128+int(g[8])),cut);
    }
    int shunt=0,shunt_sum=0,conduct_sum=0,active_deg=0,z_sum[M]={},routed_sum[M]={};
    int degree=cut==Isolate?0:c.degree;
    for(int j=0;j<degree;j++){
        Edge& e=c.in[j];const Cell& b=p.z[e.src];
        if(cut==Silent && !b.na && !b.no)continue;
        int x[4],r[4];
        for(int k=0;k<4;k++){x[k]=b.s[k];r[k]=b.ac[k];}
        int conduct=0;for(int v=0;v<16;v++)conduct+=ab(e.weight[v]);conduct/=4;
        int sh=lo(256,b.activity*12)*conduct/(64+conduct);
        conduct_sum+=conduct;shunt_sum+=sh;++active_deg;
        contacts(e,x,r,c.s,z_sum,routed_sum,g,chem,4+(128+int(g[10])),cut,1);
    }
    if(active_deg>0){
        shunt=shunt_sum*32/(48+conduct_sum);
        for(int k=0;k<M;k++){
            z[k]=reduce_current(int(L(z_sum[k])*32/(48+conduct_sum)),c.charge[k]);
            ac[k]+=reduce_current(int(L(routed_sum[k])*32/(48+conduct_sum)),c.axial[k]);
        }
    }
    int act=0,wide=0;for(int k=0;k<4;k++)wide=hi(wide,ab(a[k]+z[k]));
    for(int k=0;k<4;k++){
        int q=(a[k]+z[k]*(128+g[62]/8)/128)*1890/hi(1890,wide);
        int raw=g[30]+c.noise*int(g[34])/192+(g[31]*c.s[k]+g[32]*q+g[33]*c.dend+g[34]*c.noise+g[35]*net+g[36]*c.activity+g[64]*level)/4096;
        int h=128+bound(raw,127);
        c.alpha[k]=cut==StopRate?129:1+(h*h*2)/(256+shunt*shunt/260);
        int dx=(bound(q+c.s[k]*g[39]/1024,2048)-c.s[k])*c.alpha[k]+c.carry[k];
        next[k]=c.s[k]+dx/RADIX;c.carry[k]=dx%RADIX;
        act+=ab(next[k]);c.ac[k]=bound(ac[k],624);
    }
    c.dend=bound(act/4-c.activity,2048);c.activity=act/4;
}
HD void contract(Cell& c,const int8_t* g,int cut,int* sum,const Wiring* wire){
    int r[4],x[4],a[4]={},vel[4]={},power=0;
    for(int i=0;i<4;i++){r[i]=c.ac[i];x[i]=c.s[i];}
    for(auto w:c.out.weight)power+=w*w;
    int scale=power/1024;
    int rate=(270+g[9]/2)*1900/(1900+sq(lo(scale,1000)));
    contacts(c.out,x,r,c.recent,a,vel,g,c.net*(128+g[16]),rate,cut);
    for(int k=0;k<4;k++)c.mus[k]=bound(a[k]*(96+g[77]/2)/4,26000);
    int den=1;
    for(int k=0;k<4;k++)den+=sq(c.mus[k]/4);
    int norm0=hi(1,root(den)*4);
    for(int k=0;k<4;k++){
        int j=wire?wire->out[k]:k,v=c.mus[k];
        sum[j]+=v;
        c.pre[k]+=(v*260/norm0-c.pre[k])/6;
        c.recent[k]+=(c.pre[k]-c.recent[k])/9;
    }
}
HD void remove_cell(Pool& p,int i){
    Cell& a=p.z[i];
    if(a.na)p.sensory&=~(1u<<slot(a.aff.src));
    if(a.no)--p.muscular;
    int top=--p.n;p.deaths++;p.pruned+=a.degree;p.lost+=a.na+a.no;
    if(i!=top)a=p.z[top];
    for(int j=0;j<p.n;j++){
        Cell& c=p.z[j];
        for(int l=c.degree-1;l>=0;l--){
            if(c.in[l].src==i){
                --c.degree;c.in[l]=c.in[c.degree];p.pruned++;
            }else if(c.in[l].src==top)c.in[l].src=i;
        }
    }
}
HD int peripheral(const Pool& p){return 8+p.created-p.lost;}
HD int upkeep(const Pool& p){
    return p.frac+CELL_RENT*p.n+PERIPH_RENT*peripheral(p)+INTERNAL_RENT*4*(p.bonded-p.pruned);
}
// Competition on the postsynaptic membrane. Never discard a high
// conductance contact just because its index was sampled.
HD int strength(const Edge& e){
    int q=0;for(int k=0;k<16;k++)q+=16*ab(e.weight[k])+ab(e.elig[k])/8;
    return q;
}
HD bool removable(const Pool& p,const Cell& c,const Edge& e){
    return true;
}
HD int weakest(const Pool& p,const Cell& c){
    int low=-1,score=0;
    for(int k=0;k<c.degree;k++)if(removable(p,c,c.in[k])){
        int v=strength(c.in[k]);
        if(low<0||v<score){low=k;score=v;}
    }
    return low;
}
HD void dock(Pool& p,Cell& c,int j,int& bill){
    int d=c.degree;
    if(d==FAN){
        d=weakest(p,c);
        if(d<0)return;
        if(strength(c.in[d])>=16*(24+lo(104,p.z[j].activity)))return;
        p.pruned++;
    }else ++c.degree;
    c.in[d]={I(j)};sprout(c.in[d],c,p.z[j]);
    p.bonded++;bill+=AXON;
}
HD void divide_cell(Pool& p,Cell& c,int i,int& bill,int stock,const int8_t* g){
    int j=p.n++;Cell& t=p.z[j];t=Cell{};t.flow_ema=c.flow_ema;p.divisions++;bill+=SPLIT;
    int dv=24+ab(int(g[60]));
    int interval=4+(128+g[53])/36;
    t.refractory=interval+int(roll(p.rng)%7);
    c.refractory=interval+int(roll(p.rng)%7);
    t.noise=bound(c.noise+dv,512);c.noise=bound(c.noise-dv,512);
    for(int k=0;k<M;k++){
        int delta=(int(roll(p.rng)%65)-32)*(1+ab(int(g[61])))/64;
        t.s[k]=squash(c.s[k]+delta);c.s[k]=squash(c.s[k]-delta);
        t.alpha[k]=c.alpha[k];t.quad[k]=c.quad[k];
    }
    t.oscillator=mix(p.rng);
    U w=t.oscillator;
    for(int k=0;k<M;k++){
        int j=roll(w)%(k+1);t.quad[k]=t.quad[j];t.quad[j]=I(k);
    }
    attach(p,t,bill,stock);
    dock(p,t,i,bill);dock(p,p.z[i],j,bill);
    if(j>1){
        int prev=-1;
        for(int rep=0;rep<2;rep++){
            int l=int(roll(w)%U(j));
            if(l!=i&&l!=prev){
                prev=l;
                if(int(roll(w)%256u)<12*(FAN+1-p.z[l].degree)){
                    dock(p,p.z[l],j,bill);
                    dock(p,t,l,bill);
                }
            }
        }
    }
}
HD void develop(Pool& p,const int8_t* g,int cap,int stock,int level,int& bill){
    int prior_deaths=p.deaths;
    for(int i=p.n-1;i>=0;i--){
        Cell& c=p.z[i];int net=c.net;U draw=roll(p.rng);
        // Usable chemical potential per unit of membrane and translation
        // machinery. Demand is intensive; no preferred number of cells.
        int energy=pos(stock-bill);
        int energy_density=pos(energy-BIRTH)/(1+(upkeep(p)-p.frac)/4);
        int strain=pos(BIRTH-energy)/32;
        int enzyme=lo(96,40+g[48]/6+g[51]*c.dend/4096);
        // A short, finite cleavage reserve. No ongoing stimulation by
        // constant illuminance. Anabolism requires positive energy density.
        int basal=lo(1024,lo(2850,pos(energy-BIRTH+2850))*64/(64+(upkeep(p)-p.frac)));
        int supply=pos(BASE+c.flow_ema/32);
        int coverage=lo(1024,supply*38);
        int funding=coverage*210/(100+upkeep(p)-p.frac);
        int fuel=lo(1024,basal+funding+lo(1620,energy_density)*(148+g[52])/128);
        int divide=lo(42+lo(50,energy_density),pos(enzyme+g[49]/8+g[50]*c.activity/4096))*fuel/256;
        int deficit=lo(1024,strain*(1024-coverage)/1024);
        int die=lo(8000,pos(deficit-205)*(245+g[54])/38)+pos(g[55]*c.activity+g[56]*c.dend+g[57]*net)/8192;
        if(p.n>1 && int(draw&65535u)<die){
            bill-=SPLIT/2;p.recycled++;
            remove_cell(p,i);continue;
        }
        if(c.refractory>0)--c.refractory;
        else if(p.n<cap && stock>bill+SPLIT+2*AXON+8*TERMINAL && int(draw>>16)<
            131*divide
        ){
            divide_cell(p,c,i,bill,stock,g);
        }
        int drop=g[68]-124+(g[69]*c.activity+g[70]*c.dend+g[71]*level)/2048;
        if(c.degree&&int((draw>>4)&8191)<drop){
            int l=weakest(p,c);if(l>=0){--c.degree;c.in[l]=c.in[c.degree];p.pruned++;}
        }
        int q=g[72]-120+(g[73]*c.activity+g[74]*level+g[75]*c.dend+g[76]*net)/512;
        if(p.n>1&&stock>bill+AXON&&int((draw>>9)&16383)<q){
            int j=roll(p.rng)%p.n,ok=i!=j;
            for(int l=0;l<c.degree;l++)ok&=j!=c.in[l].src;
            if(ok)dock(p,c,j,bill);
        }
    }
    if((p.deaths!=prior_deaths||!p.muscular)&&peripheral(p)<ROOTS)
        for(int j=0;j<p.n&&peripheral(p)<ROOTS;j++)
            if(p.z[j].na<A||p.z[j].no<O)attach(p,p.z[j],bill,stock);
}
HD void synchronize(Pool& p){
    if(p.n>1){
        int total=0,local=0,coord[M]={},rate[M]={},fraction[M]={};
        for(int i=0;i<p.n;i++){total+=p.z[i].activity;local+=p.z[i].dend;}
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            coord[k]+=p.z[i].s[k];rate[k]+=p.z[i].alpha[k];fraction[k]+=p.z[i].carry[k];
        }
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            Cell& c=p.z[i];c.noise=0;c.activity=total/p.n;c.dend=local/p.n;
            c.s[k]=coord[k]/p.n;c.alpha[k]=rate[k]/p.n;c.carry[k]=fraction[k]/p.n;
        }
    }
}
HD Motor tick(Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill,const Wiring* wire=nullptr){
    auto g=dna.x;
    int n=p.n,echo=0;
    int level=lo(2800,root(pos(stock-BIRTH)*5))-lo(1024,pos(BIRTH-stock)/32);
    int sum[M]={},avg[M]={},rates[M]={};
    I next[M];
    for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/2048;p.frac=cost%2048;
    // Serial membrane relaxation. New branches conduct into older
    // neighbours in the same interval; feedback traverses one delay.
    for(int i=n-1;i>=0;i--){
        Cell& self=p.z[i];
        int slew=32+3*(128+int(g[11]));
        self.net=bound(de+self.synthesis-self.flow_ema/32,2048);
        self.flow_ema+=bound(self.net,slew);
        integrate(p.z[i],g,p,f,self.net,cut,next,echo,level,wire);
        for(int k=0;k<M;k++)p.z[i].s[k]=next[k];
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=next[k];rates[k]+=p.z[i].alpha[k];}
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.s[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
        }
        if(c.no){
            contract(c,g,cut,sum,wire);
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        sum[k]=sum[k]/hi(1,p.muscular);
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    const int lim=lo(416,264+g[6]);
    const int scale0=hi(lim,root(s2+sq(96)));
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes synthesis from the external teaching flux.
    int oldbill=bill;
    develop(p,g,cap,stock,level,bill);
    for(int i=0;i<p.n;i++)p.z[i].synthesis=bill-oldbill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
}

#pragma once
#include "base.hpp"
namespace pcsg_test { using namespace tide;
// A common cell in each build. No state outside the cellular tissue.
#ifndef ARENA_CELLS
#define ARENA_CELLS 1024
#endif
#ifndef UNTIED
#define UNTIED 1
#endif
constexpr int CAP_EVO=16,CAP=ARENA_CELLS,M=4,A=4,FAN=16,O=4,LENGTH=80,RADIX=512;
constexpr int M_UNITS=1,ROOTS=4*(BUNDLES+M_UNITS),CELL_RENT=1,PERIPH_RENT=1,INTERNAL_RENT=1;
constexpr int SPLIT=10,AXON=1,TERMINAL=2;
struct DNA{int8_t x[LENGTH];};
enum Cut{Intact,Single,Isolate,Synchronize,Fixed,NoMod,StopRate,NoAssoc,NoValue,Silent};
struct Edge{I src;
    I weight[16],elig[16],rem[16],phase_rem[16];
};
struct Cell{
    I s[M],alpha[M],carry[M],quad[M],activity,dend,noise,na,degree,no;
    Edge aff,out,in[FAN];
    I charge[4],axial[4];
    int flow_ema,synthesis; I net,refractory;
    I ac[4],mus[4],recent[4],pre[4];
    U oscillator;
};
struct Pool{
    Cell z[CAP];Motor copy;U rng;int muscular;U sensory;
    int n,divisions,deaths,bonded,pruned,created,lost,frac,recycled;
};
HD int squash(int x){return bound(x,1024);}
HD int receptor(const Cell& c,int k){
    return (c.aff.src/16)*K+16*c.quad[k]+(c.aff.src&15);
}
HD int used_sites(unsigned n){
#ifdef __CUDA_ARCH__
    return __popc(n);
#else
    return __builtin_popcount(n);
#endif
}
HD void appose(Edge& e,const I* into,const I* from){
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        V a=cardinal(into?into[i]:i), b=cardinal(from?from[j]:j);
        e.weight[4*i+j]=I(dot(a,b)/4096);
    }
}
// Bipolar receptive fields on neighbouring, independently shuffled
// membranes. Contacts in every row and column sum to zero at sprouting.
HD void sprout(Edge& e,const Cell& c,const Cell& b){
    U texture=mix(c.oscillator^b.oscillator);
    int main=10+int(texture%5);
    int side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(c.quad[i])-int(b.quad[j]))&3;
        e.weight[i*4+j]=I((d&1?side:main)*(d>1?-1:1));
    }
}
HD void terminal(Pool& p, Cell& c,int& bill){
    c.no=4;c.out=Edge{};
    U u=mix(c.oscillator ^ 0x9e3779b9u);
    I out_quad[4]={};
    for(int k=0;k<4;k++){int q=int(roll(u)%U(k+1));out_quad[k]=out_quad[q];out_quad[q]=I(k);}
    U texture=mix(u);
    int main=10+int(texture%5),side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(out_quad[i])-int(c.quad[j]))&3;
        c.out.weight[4*i+j]=I((d&1?side:main)*(d>1?-1:1));
    }
    p.muscular++;
    p.created+=4;bill+=4*TERMINAL;
}
// Six optical/chemical arrays, a mechanoreceptor and a force array.
HD int slot(int ix){return ix/16-2*(ix/16>=8);}
HD int aperture(int id){return 16*(id+2*(id>=6));}
HD void attach(Pool& p,Cell& c,int& bill,int stock){
    if(!c.na&&stock>bill+4*TERMINAL){
        int start=roll(p.rng)%BUNDLES,id=-1;
        // Compete for unoccupied root families before parallel apertures.
        for(int j=0;j<BUNDLES;j++){
            int i=(start+j)%BUNDLES;
            if(!(p.sensory&(1u<<i))){id=i;break;}
        }
        if(id>=0){
            c.aff={I(aperture(id))};c.na=4;
            appose(c.aff,c.quad,nullptr);
            p.sensory|=1u<<id;
            p.created+=4;bill+=4*TERMINAL;
        }
    }
    if(!c.no&&!p.muscular&&stock>bill+4*TERMINAL)terminal(p,c,bill);
}
HD void germ(Pool& p,U key){
    p.n=1;p.rng=mix(key);p.z[0]=Cell{};p.copy={};p.muscular=0; p.sensory=0;
    p.divisions=p.deaths=p.bonded=p.pruned=p.created=p.lost=p.frac=p.recycled=0;p.z[0].flow_ema=-32*BASE;
    for(int i=0;i<M;i++){
        int j=roll(p.rng)%(i+1);
        p.z[0].quad[i]=p.z[0].quad[j];p.z[0].quad[j]=i;
    }
    p.z[0].oscillator=mix(key^1737);
    int bill=0;attach(p,p.z[0],bill,BIRTH);p.created=0;
}
HD I accumulate(I old,int step,I& rest,int limit,int ligand=0,int trace=0){
    // A single fixed-point reduction after multiplying both factors.
    // Electrical error and ligand modulation share a signed sub-LSB remainder.
    int a=step+rest+(ligand*trace)/65536,z=old+a/1024;
    rest=I(ab(z)<limit?a%1024:0);
    return I(bound(z,limit));
}
// Each cell has homologous electrical and ligand-mediated currents.
// Local contact matrices are indexed post x pre. A signed, sub-LSB
// update includes a two-factor residual and a chemical eligibility term.
HD void contacts(Edge& e,const int* x,const int* aff,const I* post,
              int* drive,int* ac,const int8_t* g,int chem,int rate,int cut,int gain=0){
    int total=1;
    for(int j=0;j<4;j++)total+=sq(aff[j]);
    int plastic=cut==NoValue?0:chem;
    int quiet=16+(128+int(g[67]));
    int mod=lo(256,quiet+ab(plastic)/512);
    int step=int(L(rate)*mod*4096/(65536+total));
    int residual[4];
    for(int i=0;i<4;i++){
        int a=0,y=0;
        for(int j=0;j<4;j++){
            int w=e.weight[i*4+j];
            a+=w*x[j];y+=w*aff[j];
        }
        // The receptor and the motor are single junctions. Distributed
        // dendrites return signed Q8 currents to one somatic accumulator.
        if(gain){drive[i]+=gain*a;ac[i]+=gain*y;}
        else {drive[i]+=a/256;ac[i]+=y/256;}
        residual[i]=cut==NoAssoc?0:bound(int(post[i])-y/256,1024)*step;
    }
    if(cut==Fixed)return;
    // max |step * err * aff| <= 334 * 2048 * 1024 by AM-GM
#ifndef __CUDACC__
#pragma GCC ivdep
#endif
    for(int b=0;b<16;b++){
        int j=b%4,i=b/4;
        // Q3 eligibility, residual retained before a single reduction.
        // 3/2048 = 8 * 48 / (256 * 1024). Preserve the old physical units.
        int raw=bound(x[j]*int(post[i]),1048576);
        int q=e.elig[b]*(208+g[26]/10)*8+3*raw+e.phase_rem[b];
        int delta=residual[i]*aff[j]/256+e.rem[b]+int(L(plastic)*e.elig[b]*(16+(128+int(g[66]))/2)/524288);
        int v=e.weight[b]+delta/16384;
        e.rem[b]=I(ab(v)<352?delta%16384:0);
        e.weight[b]=I(bound(v,352));
        e.elig[b]=I(bound(q/2048,16384));
        e.phase_rem[b]=I(q%2048);
    }
}
HD int resistance(int conduct){return 1;}
HD int reduce_current(int x,I& rem){
    int total=x+rem;rem=I(total%256);
    return total/256;
}
// Somatic electrotonic integration of neighbouring signals only.
HD void integrate(Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    int a[M]={},ac[M]={},z[M]={};
    int teacher=bound(net+net*ab(net)/128,1536);
    int chem=teacher*(128+g[15]);
    if(c.na){
        Edge& e=c.aff;
        int v[4],x[4],r[4],dc=0;
        for(int j=0;j<4;j++){
            int k=(e.src/16)*K+16*j+(e.src&15);
            v[j]=channel(f,k,wire);
            dc+=v[j];
        }
        dc/=4;
        for(int j=0;j<4;j++){
            int diff=v[j]-dc;
            x[j]=bound(dc*int(g[0])/32+diff*(96+int(g[3])/2)/32,2048);
            r[j]=bound(diff,1024);
        }
        contacts(e,x,r,c.s,a,ac,g,chem,4+(128+int(g[8])),cut);
    }
    int shunt=0,shunt_sum=0,conduct_sum=0,active_deg=0,z_sum[M]={},routed_sum[M]={};
    int degree=cut==Isolate?0:c.degree;
    for(int j=0;j<degree;j++){
        Edge& e=c.in[j];const Cell& b=p.z[e.src];
        if(cut==Silent && !b.na && !b.no)continue;
        int x[4],r[4];
        for(int k=0;k<4;k++){x[k]=b.s[k];r[k]=b.ac[k];}
        int conduct=0;for(int v=0;v<16;v++)conduct+=ab(e.weight[v]);conduct/=4;
        int sh=lo(256,b.activity*12)*conduct/(64+conduct);
        conduct_sum+=conduct;shunt_sum+=sh;++active_deg;
        contacts(e,x,r,c.s,z_sum,routed_sum,g,chem,4+(128+int(g[10])),cut,1);
    }
    int rec_num=32+2*pos(int(g[12]));
    if(active_deg>0){
        shunt=shunt_sum*32/(48+conduct_sum);
        for(int k=0;k<M;k++){
            z[k]=reduce_current(int(L(z_sum[k])*rec_num/(48+conduct_sum)),c.charge[k]);
            ac[k]+=reduce_current(int(L(routed_sum[k])*rec_num/(48+conduct_sum)),c.axial[k]);
        }
    }
    int act=0,wide=0;for(int k=0;k<4;k++)wide=hi(wide,ab(a[k]+z[k]));
    for(int k=0;k<4;k++){
        int q=(a[k]+z[k]*(128+g[62]/8)/128)*1890/hi(1890,wide);
        int raw=g[30]+c.noise*int(g[34])/192+(g[31]*c.s[k]+g[32]*q+g[33]*c.dend+g[34]*c.noise+g[35]*net+g[36]*c.activity+g[64]*level)/4096;
        int h=128+bound(raw,127);
        c.alpha[k]=cut==StopRate?129:1+(h*h*2)/(256+shunt*shunt/260);
        int dx=(bound(q+c.s[k]*g[39]/1024,2048)-c.s[k])*c.alpha[k]+c.carry[k];
        next[k]=c.s[k]+dx/RADIX;c.carry[k]=dx%RADIX;
        act+=ab(next[k]);c.ac[k]=bound(ac[k],624);
    }
    c.dend=bound(act/4-c.activity,2048);c.activity=act/4;
}
HD void contract(Cell& c,const int8_t* g,int cut,int* sum,const Wiring* wire){
    int r[4],x[4],a[4]={},vel[4]={},power=0;
    for(int i=0;i<4;i++){r[i]=c.ac[i];x[i]=c.s[i];}
    for(auto w:c.out.weight)power+=w*w;
    int scale=power/1024;
    int rate=(270+g[9]/2)*1900/(1900+sq(lo(scale,1000)));
    contacts(c.out,x,r,c.recent,a,vel,g,c.net*(128+g[16]),rate,cut);
    for(int k=0;k<4;k++)c.mus[k]=bound(a[k]*(96+g[77]/2)/4,26000);
    int den=1;
    for(int k=0;k<4;k++)den+=sq(c.mus[k]/4);
    int norm0=hi(1,root(den)*4);
    for(int k=0;k<4;k++){
        int j=wire?wire->out[k]:k,v=c.mus[k];
        sum[j]+=v;
        c.pre[k]+=(v*260/norm0-c.pre[k])/6;
        c.recent[k]+=(c.pre[k]-c.recent[k])/9;
    }
}
HD void remove_cell(Pool& p,int i){
    Cell& a=p.z[i];
    if(a.na)p.sensory&=~(1u<<slot(a.aff.src));
    if(a.no)--p.muscular;
    int top=--p.n;p.deaths++;p.pruned+=a.degree;p.lost+=a.na+a.no;
    if(i!=top)a=p.z[top];
    for(int j=0;j<p.n;j++){
        Cell& c=p.z[j];
        for(int l=c.degree-1;l>=0;l--){
            if(c.in[l].src==i){
                --c.degree;c.in[l]=c.in[c.degree];p.pruned++;
            }else if(c.in[l].src==top)c.in[l].src=i;
        }
    }
}
HD int peripheral(const Pool& p){return 8+p.created-p.lost;}
HD int upkeep(const Pool& p){
    return p.frac+CELL_RENT*p.n+PERIPH_RENT*peripheral(p)+INTERNAL_RENT*4*(p.bonded-p.pruned);
}
// Competition on the postsynaptic membrane. Never discard a high
// conductance contact just because its index was sampled.
HD int strength(const Edge& e){
    int q=0;for(int k=0;k<16;k++)q+=16*ab(e.weight[k])+ab(e.elig[k])/8;
    return q;
}
HD bool removable(const Pool& p,const Cell& c,const Edge& e){
    return true;
}
HD int weakest(const Pool& p,const Cell& c){
    int low=-1,score=0;
    for(int k=0;k<c.degree;k++)if(removable(p,c,c.in[k])){
        int v=strength(c.in[k]);
        if(low<0||v<score){low=k;score=v;}
    }
    return low;
}
HD void dock(Pool& p,Cell& c,int j,int& bill){
    int d=c.degree;
    if(d==FAN){
        d=weakest(p,c);
        if(d<0)return;
        if(strength(c.in[d])>=16*(24+lo(104,p.z[j].activity)))return;
        p.pruned++;
    }else ++c.degree;
    c.in[d]={I(j)};sprout(c.in[d],c,p.z[j]);
    p.bonded++;bill+=AXON;
}
HD void divide_cell(Pool& p,Cell& c,int i,int& bill,int stock,const int8_t* g){
    int j=p.n++;Cell& t=p.z[j];t=Cell{};t.flow_ema=c.flow_ema;p.divisions++;bill+=SPLIT;
    int dv=24+ab(int(g[60]));
    int interval=4+(128+g[53])/36;
    t.refractory=interval+int(roll(p.rng)%7);
    c.refractory=interval+int(roll(p.rng)%7);
    t.noise=bound(c.noise+dv,512);c.noise=bound(c.noise-dv,512);
    for(int k=0;k<M;k++){
        int delta=(int(roll(p.rng)%65)-32)*(1+ab(int(g[61])))/64;
        t.s[k]=squash(c.s[k]+delta);c.s[k]=squash(c.s[k]-delta);
        t.alpha[k]=c.alpha[k];t.quad[k]=c.quad[k];
    }
    t.oscillator=mix(p.rng);
    U w=t.oscillator;
    for(int k=0;k<M;k++){
        int j=roll(w)%(k+1);t.quad[k]=t.quad[j];t.quad[j]=I(k);
    }
    attach(p,t,bill,stock);
    dock(p,t,i,bill);dock(p,p.z[i],j,bill);
    if(j>1){
        int prev=-1;
        for(int rep=0;rep<2;rep++){
            int l=int(roll(w)%U(j));
            if(l!=i&&l!=prev){
                prev=l;
                if(int(roll(w)%256u)<12*(FAN+1-p.z[l].degree)){
                    dock(p,p.z[l],j,bill);
                    dock(p,t,l,bill);
                }
            }
        }
    }
}
HD void develop(Pool& p,const int8_t* g,int cap,int stock,int level,int& bill){
    int prior_deaths=p.deaths;
    for(int i=p.n-1;i>=0;i--){
        Cell& c=p.z[i];int net=c.net;U draw=roll(p.rng);
        // Usable chemical potential per unit of membrane and translation
        // machinery. Demand is intensive; no preferred number of cells.
        int energy=pos(stock-bill);
        int energy_density=pos(energy-BIRTH)/(1+(upkeep(p)-p.frac)/4);
        int strain=pos(BIRTH-energy)/32;
        int enzyme=lo(96,40+g[48]/6+g[51]*c.dend/4096);
        // A short, finite cleavage reserve. No ongoing stimulation by
        // constant illuminance. Anabolism requires positive energy density.
        int basal=lo(1024,lo(2850,pos(energy-BIRTH+2850))*64/(64+(upkeep(p)-p.frac)));
        int supply=pos(BASE+c.flow_ema/32);
        int coverage=lo(1024,supply*38);
        int funding=coverage*210/(100+upkeep(p)-p.frac);
        int fuel=lo(1024,basal+funding+lo(1620,energy_density)*(148+g[52])/128);
        int divide=lo(42+lo(50,energy_density),pos(enzyme+g[49]/8+g[50]*c.activity/4096))*fuel/256;
        int deficit=lo(1024,strain*(1024-coverage)/1024);
        int die=lo(8000,pos(deficit-205)*(245+g[54])/38)+pos(g[55]*c.activity+g[56]*c.dend+g[57]*net)/8192;
        if(p.n>1 && int(draw&65535u)<die){
            bill-=SPLIT/2;p.recycled++;
            remove_cell(p,i);continue;
        }
        if(c.refractory>0)--c.refractory;
        else if(p.n<cap && stock>bill+SPLIT+2*AXON+8*TERMINAL && int(draw>>16)<
            131*divide
        ){
            divide_cell(p,c,i,bill,stock,g);
        }
        int drop=g[68]-124+(g[69]*c.activity+g[70]*c.dend+g[71]*level)/2048;
        if(c.degree&&int((draw>>4)&8191)<drop){
            int l=weakest(p,c);if(l>=0){--c.degree;c.in[l]=c.in[c.degree];p.pruned++;}
        }
        int q=g[72]-120+(g[73]*c.activity+g[74]*level+g[75]*c.dend+g[76]*net)/512;
        if(p.n>1&&stock>bill+AXON&&int((draw>>9)&16383)<q){
            int j=roll(p.rng)%p.n,ok=i!=j;
            for(int l=0;l<c.degree;l++)ok&=j!=c.in[l].src;
            if(ok)dock(p,c,j,bill);
        }
    }
    if((p.deaths!=prior_deaths||!p.muscular)&&peripheral(p)<ROOTS)
        for(int j=0;j<p.n&&peripheral(p)<ROOTS;j++)
            if(p.z[j].na<A||p.z[j].no<O)attach(p,p.z[j],bill,stock);
}
HD void synchronize(Pool& p){
    if(p.n>1){
        int total=0,local=0,coord[M]={},rate[M]={},fraction[M]={};
        for(int i=0;i<p.n;i++){total+=p.z[i].activity;local+=p.z[i].dend;}
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            coord[k]+=p.z[i].s[k];rate[k]+=p.z[i].alpha[k];fraction[k]+=p.z[i].carry[k];
        }
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            Cell& c=p.z[i];c.noise=0;c.activity=total/p.n;c.dend=local/p.n;
            c.s[k]=coord[k]/p.n;c.alpha[k]=rate[k]/p.n;c.carry[k]=fraction[k]/p.n;
        }
    }
}
HD Motor tick(Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill,const Wiring* wire=nullptr){
    auto g=dna.x;
    int n=p.n,echo=0;
    int level=lo(2800,root(pos(stock-BIRTH)*5))-lo(1024,pos(BIRTH-stock)/32);
    int sum[M]={},avg[M]={},rates[M]={};
    I next[M];
    for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/2048;p.frac=cost%2048;
    // Serial membrane relaxation. New branches conduct into older
    // neighbours in the same interval; feedback traverses one delay.
    for(int i=n-1;i>=0;i--){
        Cell& self=p.z[i];
        int slew=32+3*(128+int(g[11]));
        self.net=bound(de+self.synthesis-self.flow_ema/32,2048);
        self.flow_ema+=bound(self.net,slew);
        integrate(p.z[i],g,p,f,self.net,cut,next,echo,level,wire);
        for(int k=0;k<M;k++)p.z[i].s[k]=next[k];
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=next[k];rates[k]+=p.z[i].alpha[k];}
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.s[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
        }
        if(c.no){
            contract(c,g,cut,sum,wire);
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        sum[k]=sum[k]/hi(1,p.muscular);
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    const int lim=lo(416,264+g[6]);
    const int scale0=hi(lim,root(s2+sq(96)));
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes synthesis from the external teaching flux.
    int oldbill=bill;
    develop(p,g,cap,stock,level,bill);
    for(int i=0;i<p.n;i++)p.z[i].synthesis=bill-oldbill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
}

#pragma once
#include "base.hpp"
namespace pcsg_reference { using namespace tide;
// A common cell in each build. No state outside the cellular tissue.
#ifndef ARENA_CELLS
#define ARENA_CELLS 1024
#endif
#ifndef UNTIED
#define UNTIED 1
#endif
constexpr int CAP_EVO=16,CAP=ARENA_CELLS,M=4,A=4,FAN=16,O=4,LENGTH=80,RADIX=512;
constexpr int M_UNITS=1,ROOTS=4*(BUNDLES+M_UNITS),CELL_RENT=1,PERIPH_RENT=1,INTERNAL_RENT=1;
constexpr int SPLIT=10,AXON=1,TERMINAL=2;
struct DNA{int8_t x[LENGTH];};
enum Cut{Intact,Single,Isolate,Synchronize,Fixed,NoMod,StopRate,NoAssoc,NoValue,Silent};
struct Edge{I src;
    I weight[16],elig[16],rem[16],phase_rem[16];
};
struct Cell{
    I s[M],alpha[M],carry[M],quad[M],activity,dend,noise,na,degree,no;
    Edge aff,out,in[FAN];
    I charge[4],axial[4];
    int flow_ema,synthesis; I net,refractory;
    I ac[4],mus[4],recent[4],pre[4];
    U oscillator;
};
struct Pool{
    Cell z[CAP];Motor copy;U rng;int muscular;U sensory;
    int n,divisions,deaths,bonded,pruned,created,lost,frac,recycled;
};
HD int squash(int x){return bound(x,1024);}
HD int receptor(const Cell& c,int k){
    return (c.aff.src/16)*K+16*c.quad[k]+(c.aff.src&15);
}
HD int used_sites(unsigned n){
#ifdef __CUDA_ARCH__
    return __popc(n);
#else
    return __builtin_popcount(n);
#endif
}
HD void appose(Edge& e,const I* into,const I* from){
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        V a=cardinal(into?into[i]:i), b=cardinal(from?from[j]:j);
        e.weight[4*i+j]=I(dot(a,b)/4096);
    }
}
// Bipolar receptive fields on neighbouring, independently shuffled
// membranes. Contacts in every row and column sum to zero at sprouting.
HD void sprout(Edge& e,const Cell& c,const Cell& b){
    U texture=mix(c.oscillator^b.oscillator);
    int main=10+int(texture%5);
    int side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(c.quad[i])-int(b.quad[j]))&3;
        e.weight[i*4+j]=I((d&1?side:main)*(d>1?-1:1));
    }
}
HD void terminal(Pool& p, Cell& c,int& bill){
    c.no=4;c.out=Edge{};
    U u=mix(c.oscillator ^ 0x9e3779b9u);
    I out_quad[4]={};
    for(int k=0;k<4;k++){int q=int(roll(u)%U(k+1));out_quad[k]=out_quad[q];out_quad[q]=I(k);}
    U texture=mix(u);
    int main=10+int(texture%5),side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(out_quad[i])-int(c.quad[j]))&3;
        c.out.weight[4*i+j]=I((d&1?side:main)*(d>1?-1:1));
    }
    p.muscular++;
    p.created+=4;bill+=4*TERMINAL;
}
// Six optical/chemical arrays, a mechanoreceptor and a force array.
HD int slot(int ix){return ix/16-2*(ix/16>=8);}
HD int aperture(int id){return 16*(id+2*(id>=6));}
HD void attach(Pool& p,Cell& c,int& bill,int stock){
    if(!c.na&&stock>bill+4*TERMINAL){
        int start=roll(p.rng)%BUNDLES,id=-1;
        // Compete for unoccupied root families before parallel apertures.
        for(int j=0;j<BUNDLES;j++){
            int i=(start+j)%BUNDLES;
            if(!(p.sensory&(1u<<i))){id=i;break;}
        }
        if(id>=0){
            c.aff={I(aperture(id))};c.na=4;
            appose(c.aff,c.quad,nullptr);
            p.sensory|=1u<<id;
            p.created+=4;bill+=4*TERMINAL;
        }
    }
    if(!c.no&&!p.muscular&&stock>bill+4*TERMINAL)terminal(p,c,bill);
}
HD void germ(Pool& p,U key){
    p.n=1;p.rng=mix(key);p.z[0]=Cell{};p.copy={};p.muscular=0; p.sensory=0;
    p.divisions=p.deaths=p.bonded=p.pruned=p.created=p.lost=p.frac=p.recycled=0;p.z[0].flow_ema=-32*BASE;
    for(int i=0;i<M;i++){
        int j=roll(p.rng)%(i+1);
        p.z[0].quad[i]=p.z[0].quad[j];p.z[0].quad[j]=i;
    }
    p.z[0].oscillator=mix(key^1737);
    int bill=0;attach(p,p.z[0],bill,BIRTH);p.created=0;
}
HD I accumulate(I old,int step,I& rest,int limit,int ligand=0,int trace=0){
    // A single fixed-point reduction after multiplying both factors.
    // Electrical error and ligand modulation share a signed sub-LSB remainder.
    int a=step+rest+(ligand*trace)/65536,z=old+a/1024;
    rest=I(ab(z)<limit?a%1024:0);
    return I(bound(z,limit));
}
// Each cell has homologous electrical and ligand-mediated currents.
// Local contact matrices are indexed post x pre. A signed, sub-LSB
// update includes a two-factor residual and a chemical eligibility term.
HD void contacts(Edge& e,const int* x,const int* aff,const I* post,
              int* drive,int* ac,const int8_t* g,int chem,int rate,int cut,int gain=0){
    int total=1;
    for(int j=0;j<4;j++)total+=sq(aff[j]);
    int plastic=cut==NoValue?0:chem;
    int quiet=16+(128+int(g[67]));
    int mod=lo(256,quiet+ab(plastic)/512);
    int step=int(L(rate)*mod*4096/(65536+total));
    int residual[4];
    for(int i=0;i<4;i++){
        int a=0,y=0;
        for(int j=0;j<4;j++){
            int w=e.weight[i*4+j];
            a+=w*x[j];y+=w*aff[j];
        }
        // The receptor and the motor are single junctions. Distributed
        // dendrites return signed Q8 currents to one somatic accumulator.
        if(gain){drive[i]+=gain*a;ac[i]+=gain*y;}
        else {drive[i]+=a/256;ac[i]+=y/256;}
        residual[i]=cut==NoAssoc?0:bound(int(post[i])-y/256,1024)*step;
    }
    if(cut==Fixed)return;
    // max |step * err * aff| <= 334 * 2048 * 1024 by AM-GM
#ifndef __CUDACC__
#pragma GCC ivdep
#endif
    for(int b=0;b<16;b++){
        int j=b%4,i=b/4;
        // Q3 eligibility, residual retained before a single reduction.
        // 3/2048 = 8 * 48 / (256 * 1024). Preserve the old physical units.
        int raw=bound(x[j]*int(post[i]),1048576);
        int q=e.elig[b]*(208+g[26]/10)*8+3*raw+e.phase_rem[b];
        int delta=residual[i]*aff[j]/256+e.rem[b]+int(L(plastic)*e.elig[b]*(16+(128+int(g[66]))/2)/524288);
        int v=e.weight[b]+delta/16384;
        e.rem[b]=I(ab(v)<352?delta%16384:0);
        e.weight[b]=I(bound(v,352));
        e.elig[b]=I(bound(q/2048,16384));
        e.phase_rem[b]=I(q%2048);
    }
}
HD int resistance(int conduct){return 1;}
HD int reduce_current(int x,I& rem){
    int total=x+rem;rem=I(total%256);
    return total/256;
}
// Somatic electrotonic integration of neighbouring signals only.
HD void integrate(Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    int a[M]={},ac[M]={},z[M]={};
    int teacher=bound(net+net*ab(net)/128,1536);
    int chem=teacher*(128+g[15]);
    if(c.na){
        Edge& e=c.aff;
        int v[4],x[4],r[4],dc=0;
        for(int j=0;j<4;j++){
            int k=(e.src/16)*K+16*j+(e.src&15);
            v[j]=channel(f,k,wire);
            dc+=v[j];
        }
        dc/=4;
        for(int j=0;j<4;j++){
            int diff=v[j]-dc;
            x[j]=bound(dc*int(g[0])/32+diff*(96+int(g[3])/2)/32,2048);
            r[j]=bound(diff,1024);
        }
        contacts(e,x,r,c.s,a,ac,g,chem,4+(128+int(g[8])),cut);
    }
    int shunt=0,shunt_sum=0,conduct_sum=0,active_deg=0,z_sum[M]={},routed_sum[M]={};
    int degree=cut==Isolate?0:c.degree;
    for(int j=0;j<degree;j++){
        Edge& e=c.in[j];const Cell& b=p.z[e.src];
        if(cut==Silent && !b.na && !b.no)continue;
        int x[4],r[4];
        for(int k=0;k<4;k++){x[k]=b.s[k];r[k]=b.ac[k];}
        int conduct=0;for(int v=0;v<16;v++)conduct+=ab(e.weight[v]);conduct/=4;
        int sh=lo(256,b.activity*12)*conduct/(64+conduct);
        conduct_sum+=conduct;shunt_sum+=sh;++active_deg;
        contacts(e,x,r,c.s,z_sum,routed_sum,g,chem,4+(128+int(g[10])),cut,1);
    }
    if(active_deg){
        shunt=(32*shunt_sum)/(conduct_sum+48);
        auto oracle=[&](int sum,I& saved){
            using U128=unsigned __int128;
            const unsigned scale=32+(g[12]>0 ? 2*int(g[12]):0);
            const int v=int((U128(ab(sum))*scale)/(48+conduct_sum));
            const int full=(sum<0?-v:v)+saved;
            const int unit=(full<0?-1:1)*(ab(full)>>8);
            saved=I(full-unit*256);
            return unit;
        };
        for(int m=0;m<M;m++){
            z[m]=oracle(z_sum[m],c.charge[m]);
            ac[m]+=oracle(routed_sum[m],c.axial[m]);
        }
    }
    int act=0,wide=0;for(int k=0;k<4;k++)wide=hi(wide,ab(a[k]+z[k]));
    for(int k=0;k<4;k++){
        int q=(a[k]+z[k]*(128+g[62]/8)/128)*1890/hi(1890,wide);
        int raw=g[30]+c.noise*int(g[34])/192+(g[31]*c.s[k]+g[32]*q+g[33]*c.dend+g[34]*c.noise+g[35]*net+g[36]*c.activity+g[64]*level)/4096;
        int h=128+bound(raw,127);
        c.alpha[k]=cut==StopRate?129:1+(h*h*2)/(256+shunt*shunt/260);
        int dx=(bound(q+c.s[k]*g[39]/1024,2048)-c.s[k])*c.alpha[k]+c.carry[k];
        next[k]=c.s[k]+dx/RADIX;c.carry[k]=dx%RADIX;
        act+=ab(next[k]);c.ac[k]=bound(ac[k],624);
    }
    c.dend=bound(act/4-c.activity,2048);c.activity=act/4;
}
HD void contract(Cell& c,const int8_t* g,int cut,int* sum,const Wiring* wire){
    int r[4],x[4],a[4]={},vel[4]={},power=0;
    for(int i=0;i<4;i++){r[i]=c.ac[i];x[i]=c.s[i];}
    for(auto w:c.out.weight)power+=w*w;
    int scale=power/1024;
    int rate=(270+g[9]/2)*1900/(1900+sq(lo(scale,1000)));
    contacts(c.out,x,r,c.recent,a,vel,g,c.net*(128+g[16]),rate,cut);
    for(int k=0;k<4;k++)c.mus[k]=bound(a[k]*(96+g[77]/2)/4,26000);
    int den=1;
    for(int k=0;k<4;k++)den+=sq(c.mus[k]/4);
    int norm0=hi(1,root(den)*4);
    for(int k=0;k<4;k++){
        int j=wire?wire->out[k]:k,v=c.mus[k];
        sum[j]+=v;
        c.pre[k]+=(v*260/norm0-c.pre[k])/6;
        c.recent[k]+=(c.pre[k]-c.recent[k])/9;
    }
}
HD void remove_cell(Pool& p,int i){
    Cell& a=p.z[i];
    if(a.na)p.sensory&=~(1u<<slot(a.aff.src));
    if(a.no)--p.muscular;
    int top=--p.n;p.deaths++;p.pruned+=a.degree;p.lost+=a.na+a.no;
    if(i!=top)a=p.z[top];
    for(int j=0;j<p.n;j++){
        Cell& c=p.z[j];
        for(int l=c.degree-1;l>=0;l--){
            if(c.in[l].src==i){
                --c.degree;c.in[l]=c.in[c.degree];p.pruned++;
            }else if(c.in[l].src==top)c.in[l].src=i;
        }
    }
}
HD int peripheral(const Pool& p){return 8+p.created-p.lost;}
HD int upkeep(const Pool& p){
    return p.frac+CELL_RENT*p.n+PERIPH_RENT*peripheral(p)+INTERNAL_RENT*4*(p.bonded-p.pruned);
}
// Competition on the postsynaptic membrane. Never discard a high
// conductance contact just because its index was sampled.
HD int strength(const Edge& e){
    int q=0;for(int k=0;k<16;k++)q+=16*ab(e.weight[k])+ab(e.elig[k])/8;
    return q;
}
HD bool removable(const Pool& p,const Cell& c,const Edge& e){
    return true;
}
HD int weakest(const Pool& p,const Cell& c){
    int low=-1,score=0;
    for(int k=0;k<c.degree;k++)if(removable(p,c,c.in[k])){
        int v=strength(c.in[k]);
        if(low<0||v<score){low=k;score=v;}
    }
    return low;
}
HD void dock(Pool& p,Cell& c,int j,int& bill){
    int d=c.degree;
    if(d==FAN){
        d=weakest(p,c);
        if(d<0)return;
        if(strength(c.in[d])>=16*(24+lo(104,p.z[j].activity)))return;
        p.pruned++;
    }else ++c.degree;
    c.in[d]={I(j)};sprout(c.in[d],c,p.z[j]);
    p.bonded++;bill+=AXON;
}
HD void divide_cell(Pool& p,Cell& c,int i,int& bill,int stock,const int8_t* g){
    int j=p.n++;Cell& t=p.z[j];t=Cell{};t.flow_ema=c.flow_ema;p.divisions++;bill+=SPLIT;
    int dv=24+ab(int(g[60]));
    int interval=4+(128+g[53])/36;
    t.refractory=interval+int(roll(p.rng)%7);
    c.refractory=interval+int(roll(p.rng)%7);
    t.noise=bound(c.noise+dv,512);c.noise=bound(c.noise-dv,512);
    for(int k=0;k<M;k++){
        int delta=(int(roll(p.rng)%65)-32)*(1+ab(int(g[61])))/64;
        t.s[k]=squash(c.s[k]+delta);c.s[k]=squash(c.s[k]-delta);
        t.alpha[k]=c.alpha[k];t.quad[k]=c.quad[k];
    }
    t.oscillator=mix(p.rng);
    U w=t.oscillator;
    for(int k=0;k<M;k++){
        int j=roll(w)%(k+1);t.quad[k]=t.quad[j];t.quad[j]=I(k);
    }
    attach(p,t,bill,stock);
    dock(p,t,i,bill);dock(p,p.z[i],j,bill);
    if(j>1){
        int prev=-1;
        for(int rep=0;rep<2;rep++){
            int l=int(roll(w)%U(j));
            if(l!=i&&l!=prev){
                prev=l;
                if(int(roll(w)%256u)<12*(FAN+1-p.z[l].degree)){
                    dock(p,p.z[l],j,bill);
                    dock(p,t,l,bill);
                }
            }
        }
    }
}
HD void develop(Pool& p,const int8_t* g,int cap,int stock,int level,int& bill){
    int prior_deaths=p.deaths;
    for(int i=p.n-1;i>=0;i--){
        Cell& c=p.z[i];int net=c.net;U draw=roll(p.rng);
        // Usable chemical potential per unit of membrane and translation
        // machinery. Demand is intensive; no preferred number of cells.
        int energy=pos(stock-bill);
        int energy_density=pos(energy-BIRTH)/(1+(upkeep(p)-p.frac)/4);
        int strain=pos(BIRTH-energy)/32;
        int enzyme=lo(96,40+g[48]/6+g[51]*c.dend/4096);
        // A short, finite cleavage reserve. No ongoing stimulation by
        // constant illuminance. Anabolism requires positive energy density.
        int basal=lo(1024,lo(2850,pos(energy-BIRTH+2850))*64/(64+(upkeep(p)-p.frac)));
        int supply=pos(BASE+c.flow_ema/32);
        int coverage=lo(1024,supply*38);
        int funding=coverage*210/(100+upkeep(p)-p.frac);
        int fuel=lo(1024,basal+funding+lo(1620,energy_density)*(148+g[52])/128);
        int divide=lo(42+lo(50,energy_density),pos(enzyme+g[49]/8+g[50]*c.activity/4096))*fuel/256;
        int deficit=lo(1024,strain*(1024-coverage)/1024);
        int die=lo(8000,pos(deficit-205)*(245+g[54])/38)+pos(g[55]*c.activity+g[56]*c.dend+g[57]*net)/8192;
        if(p.n>1 && int(draw&65535u)<die){
            bill-=SPLIT/2;p.recycled++;
            remove_cell(p,i);continue;
        }
        if(c.refractory>0)--c.refractory;
        else if(p.n<cap && stock>bill+SPLIT+2*AXON+8*TERMINAL && int(draw>>16)<
            131*divide
        ){
            divide_cell(p,c,i,bill,stock,g);
        }
        int drop=g[68]-124+(g[69]*c.activity+g[70]*c.dend+g[71]*level)/2048;
        if(c.degree&&int((draw>>4)&8191)<drop){
            int l=weakest(p,c);if(l>=0){--c.degree;c.in[l]=c.in[c.degree];p.pruned++;}
        }
        int q=g[72]-120+(g[73]*c.activity+g[74]*level+g[75]*c.dend+g[76]*net)/512;
        if(p.n>1&&stock>bill+AXON&&int((draw>>9)&16383)<q){
            int j=roll(p.rng)%p.n,ok=i!=j;
            for(int l=0;l<c.degree;l++)ok&=j!=c.in[l].src;
            if(ok)dock(p,c,j,bill);
        }
    }
    if((p.deaths!=prior_deaths||!p.muscular)&&peripheral(p)<ROOTS)
        for(int j=0;j<p.n&&peripheral(p)<ROOTS;j++)
            if(p.z[j].na<A||p.z[j].no<O)attach(p,p.z[j],bill,stock);
}
HD void synchronize(Pool& p){
    if(p.n>1){
        int total=0,local=0,coord[M]={},rate[M]={},fraction[M]={};
        for(int i=0;i<p.n;i++){total+=p.z[i].activity;local+=p.z[i].dend;}
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            coord[k]+=p.z[i].s[k];rate[k]+=p.z[i].alpha[k];fraction[k]+=p.z[i].carry[k];
        }
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            Cell& c=p.z[i];c.noise=0;c.activity=total/p.n;c.dend=local/p.n;
            c.s[k]=coord[k]/p.n;c.alpha[k]=rate[k]/p.n;c.carry[k]=fraction[k]/p.n;
        }
    }
}
HD Motor tick(Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill,const Wiring* wire=nullptr){
    auto g=dna.x;
    int n=p.n,echo=0;
    int level=lo(2800,root(pos(stock-BIRTH)*5))-lo(1024,pos(BIRTH-stock)/32);
    int sum[M]={},avg[M]={},rates[M]={};
    I next[M];
    for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/2048;p.frac=cost%2048;
    // Serial membrane relaxation. New branches conduct into older
    // neighbours in the same interval; feedback traverses one delay.
    for(int i=n-1;i>=0;i--){
        Cell& self=p.z[i];
        int slew=32+3*(128+int(g[11]));
        self.net=bound(de+self.synthesis-self.flow_ema/32,2048);
        self.flow_ema+=bound(self.net,slew);
        integrate(p.z[i],g,p,f,self.net,cut,next,echo,level,wire);
        for(int k=0;k<M;k++)p.z[i].s[k]=next[k];
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=next[k];rates[k]+=p.z[i].alpha[k];}
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.s[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
        }
        if(c.no){
            contract(c,g,cut,sum,wire);
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        sum[k]=sum[k]/hi(1,p.muscular);
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    const int lim=lo(416,264+g[6]);
    const int scale0=hi(lim,root(s2+sq(96)));
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes synthesis from the external teaching flux.
    int oldbill=bill;
    develop(p,g,cap,stock,level,bill);
    for(int i=0;i<p.n;i++)p.z[i].synthesis=bill-oldbill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
}

#pragma once
#include "base.hpp"
namespace pcsgd_test { using namespace tide;
// A common cell in each build. No state outside the cellular tissue.
#ifndef ARENA_CELLS
#define ARENA_CELLS 1024
#endif
#ifndef UNTIED
#define UNTIED 1
#endif
constexpr int CAP_EVO=16,CAP=ARENA_CELLS,M=4,A=4,FAN=16,O=4,LENGTH=80,RADIX=512;
constexpr int M_UNITS=1,ROOTS=4*(BUNDLES+M_UNITS),CELL_RENT=1,PERIPH_RENT=1,INTERNAL_RENT=1;
constexpr int SPLIT=10,AXON=1,TERMINAL=2;
struct DNA{int8_t x[LENGTH];};
enum Cut{Intact,Single,Isolate,Synchronize,Fixed,NoMod,StopRate,NoAssoc,NoValue,Silent};
struct Edge{I src;
    I weight[16],elig[16],rem[16],phase_rem[16];
};
struct Cell{
    I s[M],alpha[M],carry[M],quad[M],activity,dend,noise,na,degree,no;
    Edge aff,out,in[FAN];
    I charge[4],axial[4];
    int flow_ema,synthesis; I net,refractory;
    I ac[4],mus[4],recent[4],pre[4];
    U oscillator;
};
struct Pool{
    Cell z[CAP];Motor copy;U rng;int muscular;U sensory;
    int n,divisions,deaths,bonded,pruned,created,lost,frac,recycled;
};
HD int squash(int x){return bound(x,1024);}
HD int receptor(const Cell& c,int k){
    return (c.aff.src/16)*K+16*c.quad[k]+(c.aff.src&15);
}
HD int used_sites(unsigned n){
#ifdef __CUDA_ARCH__
    return __popc(n);
#else
    return __builtin_popcount(n);
#endif
}
HD void appose(Edge& e,const I* into,const I* from){
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        V a=cardinal(into?into[i]:i), b=cardinal(from?from[j]:j);
        e.weight[4*i+j]=I(dot(a,b)/4096);
    }
}
// Bipolar receptive fields on neighbouring, independently shuffled
// membranes. Contacts in every row and column sum to zero at sprouting.
HD void sprout(Edge& e,const Cell& c,const Cell& b){
    U texture=mix(c.oscillator^b.oscillator);
    int main=10+int(texture%5);
    int side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(c.quad[i])-int(b.quad[j]))&3;
        e.weight[i*4+j]=I((d&1?side:main)*(d>1?-1:1));
    }
}
HD void terminal(Pool& p, Cell& c,int& bill){
    c.no=4;c.out=Edge{};
    U u=mix(c.oscillator ^ 0x9e3779b9u);
    I out_quad[4]={};
    for(int k=0;k<4;k++){int q=int(roll(u)%U(k+1));out_quad[k]=out_quad[q];out_quad[q]=I(k);}
    U texture=mix(u);
    int main=10+int(texture%5),side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(out_quad[i])-int(c.quad[j]))&3;
        c.out.weight[4*i+j]=I((d&1?side:main)*(d>1?-1:1));
    }
    p.muscular++;
    p.created+=4;bill+=4*TERMINAL;
}
// Six optical/chemical arrays, a mechanoreceptor and a force array.
HD int slot(int ix){return ix/16-2*(ix/16>=8);}
HD int aperture(int id){return 16*(id+2*(id>=6));}
HD void attach(Pool& p,Cell& c,int& bill,int stock){
    if(!c.na&&stock>bill+4*TERMINAL){
        int start=roll(p.rng)%BUNDLES,id=-1;
        // Compete for unoccupied root families before parallel apertures.
        for(int j=0;j<BUNDLES;j++){
            int i=(start+j)%BUNDLES;
            if(!(p.sensory&(1u<<i))){id=i;break;}
        }
        if(id>=0){
            c.aff={I(aperture(id))};c.na=4;
            appose(c.aff,c.quad,nullptr);
            p.sensory|=1u<<id;
            p.created+=4;bill+=4*TERMINAL;
        }
    }
    if(!c.no&&!p.muscular&&stock>bill+4*TERMINAL)terminal(p,c,bill);
}
HD void germ(Pool& p,U key){
    p.n=1;p.rng=mix(key);p.z[0]=Cell{};p.copy={};p.muscular=0; p.sensory=0;
    p.divisions=p.deaths=p.bonded=p.pruned=p.created=p.lost=p.frac=p.recycled=0;p.z[0].flow_ema=-32*BASE;
    for(int i=0;i<M;i++){
        int j=roll(p.rng)%(i+1);
        p.z[0].quad[i]=p.z[0].quad[j];p.z[0].quad[j]=i;
    }
    p.z[0].oscillator=mix(key^1737);
    int bill=0;attach(p,p.z[0],bill,BIRTH);p.created=0;
}
HD I accumulate(I old,int step,I& rest,int limit,int ligand=0,int trace=0){
    // A single fixed-point reduction after multiplying both factors.
    // Electrical error and ligand modulation share a signed sub-LSB remainder.
    int a=step+rest+(ligand*trace)/65536,z=old+a/1024;
    rest=I(ab(z)<limit?a%1024:0);
    return I(bound(z,limit));
}
// Each cell has homologous electrical and ligand-mediated currents.
// Local contact matrices are indexed post x pre. A signed, sub-LSB
// update includes a two-factor residual and a chemical eligibility term.
HD void contacts(Edge& e,const int* x,const int* aff,const I* post,
              int* drive,int* ac,const int8_t* g,int chem,int rate,int cut,int gain=0){
    int total=1;
    for(int j=0;j<4;j++)total+=sq(aff[j]);
    int plastic=cut==NoValue?0:chem;
    int quiet=16+(128+int(g[67]));
    int mod=lo(256,quiet+ab(plastic)/512);
    int step=int(L(rate)*mod*4096/(65536+total));
    int residual[4];
    for(int i=0;i<4;i++){
        int a=0,y=0;
        for(int j=0;j<4;j++){
            int w=e.weight[i*4+j];
            a+=w*x[j];y+=w*aff[j];
        }
        // The receptor and the motor are single junctions. Distributed
        // dendrites return signed Q8 currents to one somatic accumulator.
        if(gain){drive[i]+=gain*a;ac[i]+=gain*y;}
        else {drive[i]+=a/256;ac[i]+=y/256;}
        residual[i]=cut==NoAssoc?0:bound(int(post[i])-y/256,1024)*step;
    }
    if(cut==Fixed)return;
    // max |step * err * aff| <= 334 * 2048 * 1024 by AM-GM
#ifndef __CUDACC__
#pragma GCC ivdep
#endif
    for(int b=0;b<16;b++){
        int j=b%4,i=b/4;
        // Q3 eligibility, residual retained before a single reduction.
        // 3/2048 = 8 * 48 / (256 * 1024). Preserve the old physical units.
        int raw=bound(x[j]*int(post[i]),1048576);
        int q=e.elig[b]*(208+g[26]/10)*8+3*raw+e.phase_rem[b];
        int delta=residual[i]*aff[j]/256+e.rem[b]+int(L(plastic)*e.elig[b]*(16+(128+int(g[66]))/2)/524288);
        int v=e.weight[b]+delta/16384;
        e.rem[b]=I(ab(v)<352?delta%16384:0);
        e.weight[b]=I(bound(v,352));
        e.elig[b]=I(bound(q/2048,16384));
        e.phase_rem[b]=I(q%2048);
    }
}
HD int resistance(int conduct){return 1;}
HD int reduce_current(int x,I& rem){
    int total=x+rem;rem=I(total%256);
    return total/256;
}
// Somatic electrotonic integration of neighbouring signals only.
HD void integrate(Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    int a[M]={},ac[M]={},z[M]={};
    int teacher=bound(net+net*ab(net)/128,1536);
    int chem=teacher*(128+g[15]);
    if(c.na){
        Edge& e=c.aff;
        int v[4],x[4],r[4],dc=0;
        for(int j=0;j<4;j++){
            int k=(e.src/16)*K+16*j+(e.src&15);
            v[j]=channel(f,k,wire);
            dc+=v[j];
        }
        dc/=4;
        for(int j=0;j<4;j++){
            int diff=v[j]-dc;
            x[j]=bound(dc*int(g[0])/32+diff*(96+int(g[3])/2)/32,2048);
            r[j]=bound(diff,1024);
        }
        contacts(e,x,r,c.s,a,ac,g,chem,4+(128+int(g[8])),cut);
    }
    int shunt=0,shunt_sum=0,conduct_sum=0,active_deg=0,z_sum[M]={},routed_sum[M]={};
    int degree=cut==Isolate?0:c.degree;
    for(int j=0;j<degree;j++){
        Edge& e=c.in[j];const Cell& b=p.z[e.src];
        if(cut==Silent && !b.na && !b.no)continue;
        int x[4],r[4];
        for(int k=0;k<4;k++){x[k]=b.s[k];r[k]=b.ac[k];}
        int conduct=0;for(int v=0;v<16;v++)conduct+=ab(e.weight[v]);conduct/=4;
        int sh=lo(256,b.activity*12)*conduct/(64+conduct);
        conduct_sum+=conduct;shunt_sum+=sh;++active_deg;
        contacts(e,x,r,c.s,z_sum,routed_sum,g,chem,4+(128+int(g[10])),cut,1);
    }
    int rec_num=32+2*pos(int(g[12]));
    if(active_deg>0){
        shunt=shunt_sum*32/(48+conduct_sum);
        for(int k=0;k<M;k++){
            z[k]=reduce_current(int(L(z_sum[k])*rec_num/(48+conduct_sum)),c.charge[k]);
            ac[k]+=reduce_current(int(L(routed_sum[k])*rec_num/(48+conduct_sum)),c.axial[k]);
        }
    }
    int act=0,wide=0;for(int k=0;k<4;k++)wide=hi(wide,ab(a[k]+z[k]));
    for(int k=0;k<4;k++){
        int q=(a[k]+z[k]*(128+g[62]/8)/128)*1890/hi(1890,wide);
        int raw=g[30]+c.noise*int(g[34])/192+(g[31]*c.s[k]+g[32]*q+g[33]*c.dend+g[34]*c.noise+g[35]*net+g[36]*c.activity+g[64]*level)/4096;
        int h=128+bound(raw,127);
        c.alpha[k]=cut==StopRate?129:1+(h*h*2)/(256+shunt*shunt/260);
        int dx=(bound(q+c.s[k]*g[39]/1024,2048)-c.s[k])*c.alpha[k]+c.carry[k];
        next[k]=c.s[k]+dx/RADIX;c.carry[k]=dx%RADIX;
        act+=ab(next[k]);c.ac[k]=bound(ac[k],624);
    }
    c.dend=bound(act/4-c.activity,2048);c.activity=act/4;
}
HD void contract(Cell& c,const int8_t* g,int cut,int* sum,const Wiring* wire){
    int r[4],x[4],a[4]={},vel[4]={},power=0;
    for(int i=0;i<4;i++){r[i]=c.ac[i];x[i]=c.s[i];}
    for(auto w:c.out.weight)power+=w*w;
    int scale=power/1024;
    int rate=(270+g[9]/2)*1900/(1900+sq(lo(scale,1000)));
    contacts(c.out,x,r,c.recent,a,vel,g,c.net*(128+g[16]),rate,cut);
    for(int k=0;k<4;k++)c.mus[k]=bound(a[k]*(96+g[77]/2)/4,26000);
    int den=1;
    for(int k=0;k<4;k++)den+=sq(c.mus[k]/4);
    int norm0=hi(1,root(den)*4);
    for(int k=0;k<4;k++){
        int j=wire?wire->out[k]:k,v=c.mus[k];
        sum[j]+=v;
        c.pre[k]+=(v*260/norm0-c.pre[k])/6;
        c.recent[k]+=(c.pre[k]-c.recent[k])/9;
    }
}
HD void remove_cell(Pool& p,int i){
    Cell& a=p.z[i];
    if(a.na)p.sensory&=~(1u<<slot(a.aff.src));
    if(a.no)--p.muscular;
    int top=--p.n;p.deaths++;p.pruned+=a.degree;p.lost+=a.na+a.no;
    if(i!=top)a=p.z[top];
    for(int j=0;j<p.n;j++){
        Cell& c=p.z[j];
        for(int l=c.degree-1;l>=0;l--){
            if(c.in[l].src==i){
                --c.degree;c.in[l]=c.in[c.degree];p.pruned++;
            }else if(c.in[l].src==top)c.in[l].src=i;
        }
    }
}
HD int peripheral(const Pool& p){return 8+p.created-p.lost;}
HD int upkeep(const Pool& p){
    return p.frac+CELL_RENT*p.n+PERIPH_RENT*peripheral(p)+INTERNAL_RENT*4*(p.bonded-p.pruned);
}
// Competition on the postsynaptic membrane. Never discard a high
// conductance contact just because its index was sampled.
HD int strength(const Edge& e){
    int q=0;for(int k=0;k<16;k++)q+=16*ab(e.weight[k])+ab(e.elig[k])/8;
    return q;
}
HD bool removable(const Pool& p,const Cell& c,const Edge& e){
    return true;
}
HD int weakest(const Pool& p,const Cell& c){
    int low=-1,score=0;
    for(int k=0;k<c.degree;k++)if(removable(p,c,c.in[k])){
        int v=strength(c.in[k]);
        if(low<0||v<score){low=k;score=v;}
    }
    return low;
}
HD void dock(Pool& p,Cell& c,int j,int& bill){
    int d=c.degree;
    if(d==FAN){
        d=weakest(p,c);
        if(d<0)return;
        if(strength(c.in[d])>=16*(24+lo(104,p.z[j].activity)))return;
        p.pruned++;
    }else ++c.degree;
    c.in[d]={I(j)};sprout(c.in[d],c,p.z[j]);
    p.bonded++;bill+=AXON;
}
HD void divide_cell(Pool& p,Cell& c,int i,int& bill,int stock,const int8_t* g){
    int j=p.n++;Cell& t=p.z[j];t=Cell{};t.flow_ema=c.flow_ema;p.divisions++;bill+=SPLIT;
    int dv=24+ab(int(g[60]));
    int interval=4+(128+g[53])/36;
    t.refractory=interval+int(roll(p.rng)%7);
    c.refractory=interval+int(roll(p.rng)%7);
    t.noise=bound(c.noise+dv,512);c.noise=bound(c.noise-dv,512);
    for(int k=0;k<M;k++){
        int delta=(int(roll(p.rng)%65)-32)*(1+ab(int(g[61])))/64;
        t.s[k]=squash(c.s[k]+delta);c.s[k]=squash(c.s[k]-delta);
        t.alpha[k]=c.alpha[k];t.quad[k]=c.quad[k];
    }
    t.oscillator=mix(p.rng);
    U w=t.oscillator;
    for(int k=0;k<M;k++){
        int j=roll(w)%(k+1);t.quad[k]=t.quad[j];t.quad[j]=I(k);
    }
    attach(p,t,bill,stock);
    dock(p,t,i,bill);dock(p,p.z[i],j,bill);
    if(j>1){
        int prev=-1;
        for(int rep=0;rep<2;rep++){
            int l=int(roll(w)%U(j));
            if(l!=i&&l!=prev){
                prev=l;
                if(int(roll(w)%256u)<12*(FAN+1-p.z[l].degree)){
                    dock(p,p.z[l],j,bill);
                    dock(p,t,l,bill);
                }
            }
        }
    }
}
HD void develop(Pool& p,const int8_t* g,int cap,int stock,int level,int& bill){
    int prior_deaths=p.deaths;
    for(int i=p.n-1;i>=0;i--){
        Cell& c=p.z[i];int net=c.net;U draw=roll(p.rng);
        // Usable chemical potential per unit of membrane and translation
        // machinery. Demand is intensive; no preferred number of cells.
        int energy=pos(stock-bill);
        int energy_density=pos(energy-BIRTH)/(1+(upkeep(p)-p.frac)/4);
        int strain=pos(BIRTH-energy)/32;
        int enzyme=lo(96,40+g[48]/6+g[51]*c.dend/4096);
        // A short, finite cleavage reserve. No ongoing stimulation by
        // constant illuminance. Anabolism requires positive energy density.
        int basal=lo(1024,lo(2850,pos(energy-BIRTH+2850))*64/(64+(upkeep(p)-p.frac)));
        int supply=pos(BASE+c.flow_ema/32);
        int coverage=lo(1024,supply*38);
        int funding=coverage*210/(100+upkeep(p)-p.frac);
        int fuel=lo(1024,basal+funding+lo(1620,energy_density)*(148+g[52])/128);
        int H_load = upkeep(p) - p.frac;
        int burden = int((L(H_load) * L(pos(int(g[13])))) / 2048);
        int raw_drive = (enzyme + (int(g[49]) / 8) + ((int(g[50]) * int(c.activity)) / 4096)) - burden;
        int divide = (lo(42 + lo(50, energy_density), pos(raw_drive)) * fuel) / 256;
        int deficit=lo(1024,strain*(1024-coverage)/1024);
        int die=lo(8000,pos(deficit-205)*(245+g[54])/38)+pos(g[55]*c.activity+g[56]*c.dend+g[57]*net)/8192;
        if(p.n>1 && int(draw&65535u)<die){
            bill-=SPLIT/2;p.recycled++;
            remove_cell(p,i);continue;
        }
        if(c.refractory>0)--c.refractory;
        else if(p.n<cap && stock>bill+SPLIT+2*AXON+8*TERMINAL && int(draw>>16)<
            131*divide
        ){
            divide_cell(p,c,i,bill,stock,g);
        }
        int drop=g[68]-124+(g[69]*c.activity+g[70]*c.dend+g[71]*level)/2048;
        if(c.degree&&int((draw>>4)&8191)<drop){
            int l=weakest(p,c);if(l>=0){--c.degree;c.in[l]=c.in[c.degree];p.pruned++;}
        }
        int q=g[72]-120+(g[73]*c.activity+g[74]*level+g[75]*c.dend+g[76]*net)/512;
        if(p.n>1&&stock>bill+AXON&&int((draw>>9)&16383)<q){
            int j=roll(p.rng)%p.n,ok=i!=j;
            for(int l=0;l<c.degree;l++)ok&=j!=c.in[l].src;
            if(ok)dock(p,c,j,bill);
        }
    }
    if((p.deaths!=prior_deaths||!p.muscular)&&peripheral(p)<ROOTS)
        for(int j=0;j<p.n&&peripheral(p)<ROOTS;j++)
            if(p.z[j].na<A||p.z[j].no<O)attach(p,p.z[j],bill,stock);
}
HD void synchronize(Pool& p){
    if(p.n>1){
        int total=0,local=0,coord[M]={},rate[M]={},fraction[M]={};
        for(int i=0;i<p.n;i++){total+=p.z[i].activity;local+=p.z[i].dend;}
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            coord[k]+=p.z[i].s[k];rate[k]+=p.z[i].alpha[k];fraction[k]+=p.z[i].carry[k];
        }
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            Cell& c=p.z[i];c.noise=0;c.activity=total/p.n;c.dend=local/p.n;
            c.s[k]=coord[k]/p.n;c.alpha[k]=rate[k]/p.n;c.carry[k]=fraction[k]/p.n;
        }
    }
}
HD Motor tick(Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill,const Wiring* wire=nullptr){
    auto g=dna.x;
    int n=p.n,echo=0;
    int level=lo(2800,root(pos(stock-BIRTH)*5))-lo(1024,pos(BIRTH-stock)/32);
    int sum[M]={},avg[M]={},rates[M]={};
    I next[M];
    for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/2048;p.frac=cost%2048;
    // Serial membrane relaxation. New branches conduct into older
    // neighbours in the same interval; feedback traverses one delay.
    for(int i=n-1;i>=0;i--){
        Cell& self=p.z[i];
        int slew=32+3*(128+int(g[11]));
        self.net=bound(de+self.synthesis-self.flow_ema/32,2048);
        self.flow_ema+=bound(self.net,slew);
        integrate(p.z[i],g,p,f,self.net,cut,next,echo,level,wire);
        for(int k=0;k<M;k++)p.z[i].s[k]=next[k];
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=next[k];rates[k]+=p.z[i].alpha[k];}
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.s[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
        }
        if(c.no){
            contract(c,g,cut,sum,wire);
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        sum[k]=sum[k]/hi(1,p.muscular);
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    const int lim=lo(416,264+g[6]);
    const int scale0=hi(lim,root(s2+sq(96)));
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes synthesis from the external teaching flux.
    int oldbill=bill;
    develop(p,g,cap,stock,level,bill);
    for(int i=0;i<p.n;i++)p.z[i].synthesis=bill-oldbill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
}

#pragma once
#include "base.hpp"
namespace load_oracle { using namespace tide; inline long long events=0;
// A common cell in each build. No state outside the cellular tissue.
#ifndef ARENA_CELLS
#define ARENA_CELLS 1024
#endif
#ifndef UNTIED
#define UNTIED 1
#endif
constexpr int CAP_EVO=16,CAP=ARENA_CELLS,M=4,A=4,FAN=16,O=4,LENGTH=80,RADIX=512;
constexpr int M_UNITS=1,ROOTS=4*(BUNDLES+M_UNITS),CELL_RENT=1,PERIPH_RENT=1,INTERNAL_RENT=1;
constexpr int SPLIT=10,AXON=1,TERMINAL=2;
struct DNA{int8_t x[LENGTH];};
enum Cut{Intact,Single,Isolate,Synchronize,Fixed,NoMod,StopRate,NoAssoc,NoValue,Silent};
struct Edge{I src;
    I weight[16],elig[16],rem[16],phase_rem[16];
};
struct Cell{
    I s[M],alpha[M],carry[M],quad[M],activity,dend,noise,na,degree,no;
    Edge aff,out,in[FAN];
    I charge[4],axial[4];
    int flow_ema,synthesis; I net,refractory;
    I ac[4],mus[4],recent[4],pre[4];
    U oscillator;
};
struct Pool{
    Cell z[CAP];Motor copy;U rng;int muscular;U sensory;
    int n,divisions,deaths,bonded,pruned,created,lost,frac,recycled;
};
HD int squash(int x){return bound(x,1024);}
HD int receptor(const Cell& c,int k){
    return (c.aff.src/16)*K+16*c.quad[k]+(c.aff.src&15);
}
HD int used_sites(unsigned n){
#ifdef __CUDA_ARCH__
    return __popc(n);
#else
    return __builtin_popcount(n);
#endif
}
HD void appose(Edge& e,const I* into,const I* from){
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        V a=cardinal(into?into[i]:i), b=cardinal(from?from[j]:j);
        e.weight[4*i+j]=I(dot(a,b)/4096);
    }
}
// Bipolar receptive fields on neighbouring, independently shuffled
// membranes. Contacts in every row and column sum to zero at sprouting.
HD void sprout(Edge& e,const Cell& c,const Cell& b){
    U texture=mix(c.oscillator^b.oscillator);
    int main=10+int(texture%5);
    int side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(c.quad[i])-int(b.quad[j]))&3;
        e.weight[i*4+j]=I((d&1?side:main)*(d>1?-1:1));
    }
}
HD void terminal(Pool& p, Cell& c,int& bill){
    c.no=4;c.out=Edge{};
    U u=mix(c.oscillator ^ 0x9e3779b9u);
    I out_quad[4]={};
    for(int k=0;k<4;k++){int q=int(roll(u)%U(k+1));out_quad[k]=out_quad[q];out_quad[q]=I(k);}
    U texture=mix(u);
    int main=10+int(texture%5),side=1+int(texture%4);
    if(texture&16)side=-side;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(out_quad[i])-int(c.quad[j]))&3;
        c.out.weight[4*i+j]=I((d&1?side:main)*(d>1?-1:1));
    }
    p.muscular++;
    p.created+=4;bill+=4*TERMINAL;
}
// Six optical/chemical arrays, a mechanoreceptor and a force array.
HD int slot(int ix){return ix/16-2*(ix/16>=8);}
HD int aperture(int id){return 16*(id+2*(id>=6));}
HD void attach(Pool& p,Cell& c,int& bill,int stock){
    if(!c.na&&stock>bill+4*TERMINAL){
        int start=roll(p.rng)%BUNDLES,id=-1;
        // Compete for unoccupied root families before parallel apertures.
        for(int j=0;j<BUNDLES;j++){
            int i=(start+j)%BUNDLES;
            if(!(p.sensory&(1u<<i))){id=i;break;}
        }
        if(id>=0){
            c.aff={I(aperture(id))};c.na=4;
            appose(c.aff,c.quad,nullptr);
            p.sensory|=1u<<id;
            p.created+=4;bill+=4*TERMINAL;
        }
    }
    if(!c.no&&!p.muscular&&stock>bill+4*TERMINAL)terminal(p,c,bill);
}
HD void germ(Pool& p,U key){
    p.n=1;p.rng=mix(key);p.z[0]=Cell{};p.copy={};p.muscular=0; p.sensory=0;
    p.divisions=p.deaths=p.bonded=p.pruned=p.created=p.lost=p.frac=p.recycled=0;p.z[0].flow_ema=-32*BASE;
    for(int i=0;i<M;i++){
        int j=roll(p.rng)%(i+1);
        p.z[0].quad[i]=p.z[0].quad[j];p.z[0].quad[j]=i;
    }
    p.z[0].oscillator=mix(key^1737);
    int bill=0;attach(p,p.z[0],bill,BIRTH);p.created=0;
}
HD I accumulate(I old,int step,I& rest,int limit,int ligand=0,int trace=0){
    // A single fixed-point reduction after multiplying both factors.
    // Electrical error and ligand modulation share a signed sub-LSB remainder.
    int a=step+rest+(ligand*trace)/65536,z=old+a/1024;
    rest=I(ab(z)<limit?a%1024:0);
    return I(bound(z,limit));
}
// Each cell has homologous electrical and ligand-mediated currents.
// Local contact matrices are indexed post x pre. A signed, sub-LSB
// update includes a two-factor residual and a chemical eligibility term.
HD void contacts(Edge& e,const int* x,const int* aff,const I* post,
              int* drive,int* ac,const int8_t* g,int chem,int rate,int cut,int gain=0){
    int total=1;
    for(int j=0;j<4;j++)total+=sq(aff[j]);
    int plastic=cut==NoValue?0:chem;
    int quiet=16+(128+int(g[67]));
    int mod=lo(256,quiet+ab(plastic)/512);
    int step=int(L(rate)*mod*4096/(65536+total));
    int residual[4];
    for(int i=0;i<4;i++){
        int a=0,y=0;
        for(int j=0;j<4;j++){
            int w=e.weight[i*4+j];
            a+=w*x[j];y+=w*aff[j];
        }
        // The receptor and the motor are single junctions. Distributed
        // dendrites return signed Q8 currents to one somatic accumulator.
        if(gain){drive[i]+=gain*a;ac[i]+=gain*y;}
        else {drive[i]+=a/256;ac[i]+=y/256;}
        residual[i]=cut==NoAssoc?0:bound(int(post[i])-y/256,1024)*step;
    }
    if(cut==Fixed)return;
    // max |step * err * aff| <= 334 * 2048 * 1024 by AM-GM
#ifndef __CUDACC__
#pragma GCC ivdep
#endif
    for(int b=0;b<16;b++){
        int j=b%4,i=b/4;
        // Q3 eligibility, residual retained before a single reduction.
        // 3/2048 = 8 * 48 / (256 * 1024). Preserve the old physical units.
        int raw=bound(x[j]*int(post[i]),1048576);
        int q=e.elig[b]*(208+g[26]/10)*8+3*raw+e.phase_rem[b];
        int delta=residual[i]*aff[j]/256+e.rem[b]+int(L(plastic)*e.elig[b]*(16+(128+int(g[66]))/2)/524288);
        int v=e.weight[b]+delta/16384;
        e.rem[b]=I(ab(v)<352?delta%16384:0);
        e.weight[b]=I(bound(v,352));
        e.elig[b]=I(bound(q/2048,16384));
        e.phase_rem[b]=I(q%2048);
    }
}
HD int resistance(int conduct){return 1;}
HD int reduce_current(int x,I& rem){
    int total=x+rem;rem=I(total%256);
    return total/256;
}
// Somatic electrotonic integration of neighbouring signals only.
HD void integrate(Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    int a[M]={},ac[M]={},z[M]={};
    int teacher=bound(net+net*ab(net)/128,1536);
    int chem=teacher*(128+g[15]);
    if(c.na){
        Edge& e=c.aff;
        int v[4],x[4],r[4],dc=0;
        for(int j=0;j<4;j++){
            int k=(e.src/16)*K+16*j+(e.src&15);
            v[j]=channel(f,k,wire);
            dc+=v[j];
        }
        dc/=4;
        for(int j=0;j<4;j++){
            int diff=v[j]-dc;
            x[j]=bound(dc*int(g[0])/32+diff*(96+int(g[3])/2)/32,2048);
            r[j]=bound(diff,1024);
        }
        contacts(e,x,r,c.s,a,ac,g,chem,4+(128+int(g[8])),cut);
    }
    int shunt=0,shunt_sum=0,conduct_sum=0,active_deg=0,z_sum[M]={},routed_sum[M]={};
    int degree=cut==Isolate?0:c.degree;
    for(int j=0;j<degree;j++){
        Edge& e=c.in[j];const Cell& b=p.z[e.src];
        if(cut==Silent && !b.na && !b.no)continue;
        int x[4],r[4];
        for(int k=0;k<4;k++){x[k]=b.s[k];r[k]=b.ac[k];}
        int conduct=0;for(int v=0;v<16;v++)conduct+=ab(e.weight[v]);conduct/=4;
        int sh=lo(256,b.activity*12)*conduct/(64+conduct);
        conduct_sum+=conduct;shunt_sum+=sh;++active_deg;
        contacts(e,x,r,c.s,z_sum,routed_sum,g,chem,4+(128+int(g[10])),cut,1);
    }
    int rec_num=32+2*pos(int(g[12]));
    if(active_deg>0){
        shunt=shunt_sum*32/(48+conduct_sum);
        for(int k=0;k<M;k++){
            z[k]=reduce_current(int(L(z_sum[k])*rec_num/(48+conduct_sum)),c.charge[k]);
            ac[k]+=reduce_current(int(L(routed_sum[k])*rec_num/(48+conduct_sum)),c.axial[k]);
        }
    }
    int act=0,wide=0;for(int k=0;k<4;k++)wide=hi(wide,ab(a[k]+z[k]));
    for(int k=0;k<4;k++){
        int q=(a[k]+z[k]*(128+g[62]/8)/128)*1890/hi(1890,wide);
        int raw=g[30]+c.noise*int(g[34])/192+(g[31]*c.s[k]+g[32]*q+g[33]*c.dend+g[34]*c.noise+g[35]*net+g[36]*c.activity+g[64]*level)/4096;
        int h=128+bound(raw,127);
        c.alpha[k]=cut==StopRate?129:1+(h*h*2)/(256+shunt*shunt/260);
        int dx=(bound(q+c.s[k]*g[39]/1024,2048)-c.s[k])*c.alpha[k]+c.carry[k];
        next[k]=c.s[k]+dx/RADIX;c.carry[k]=dx%RADIX;
        act+=ab(next[k]);c.ac[k]=bound(ac[k],624);
    }
    c.dend=bound(act/4-c.activity,2048);c.activity=act/4;
}
HD void contract(Cell& c,const int8_t* g,int cut,int* sum,const Wiring* wire){
    int r[4],x[4],a[4]={},vel[4]={},power=0;
    for(int i=0;i<4;i++){r[i]=c.ac[i];x[i]=c.s[i];}
    for(auto w:c.out.weight)power+=w*w;
    int scale=power/1024;
    int rate=(270+g[9]/2)*1900/(1900+sq(lo(scale,1000)));
    contacts(c.out,x,r,c.recent,a,vel,g,c.net*(128+g[16]),rate,cut);
    for(int k=0;k<4;k++)c.mus[k]=bound(a[k]*(96+g[77]/2)/4,26000);
    int den=1;
    for(int k=0;k<4;k++)den+=sq(c.mus[k]/4);
    int norm0=hi(1,root(den)*4);
    for(int k=0;k<4;k++){
        int j=wire?wire->out[k]:k,v=c.mus[k];
        sum[j]+=v;
        c.pre[k]+=(v*260/norm0-c.pre[k])/6;
        c.recent[k]+=(c.pre[k]-c.recent[k])/9;
    }
}
HD void remove_cell(Pool& p,int i){
    Cell& a=p.z[i];
    if(a.na)p.sensory&=~(1u<<slot(a.aff.src));
    if(a.no)--p.muscular;
    int top=--p.n;p.deaths++;p.pruned+=a.degree;p.lost+=a.na+a.no;
    if(i!=top)a=p.z[top];
    for(int j=0;j<p.n;j++){
        Cell& c=p.z[j];
        for(int l=c.degree-1;l>=0;l--){
            if(c.in[l].src==i){
                --c.degree;c.in[l]=c.in[c.degree];p.pruned++;
            }else if(c.in[l].src==top)c.in[l].src=i;
        }
    }
}
HD int peripheral(const Pool& p){return 8+p.created-p.lost;}
HD int upkeep(const Pool& p){
    return p.frac+CELL_RENT*p.n+PERIPH_RENT*peripheral(p)+INTERNAL_RENT*4*(p.bonded-p.pruned);
}
// Competition on the postsynaptic membrane. Never discard a high
// conductance contact just because its index was sampled.
HD int strength(const Edge& e){
    int q=0;for(int k=0;k<16;k++)q+=16*ab(e.weight[k])+ab(e.elig[k])/8;
    return q;
}
HD bool removable(const Pool& p,const Cell& c,const Edge& e){
    return true;
}
HD int weakest(const Pool& p,const Cell& c){
    int low=-1,score=0;
    for(int k=0;k<c.degree;k++)if(removable(p,c,c.in[k])){
        int v=strength(c.in[k]);
        if(low<0||v<score){low=k;score=v;}
    }
    return low;
}
HD void dock(Pool& p,Cell& c,int j,int& bill){
    int d=c.degree;
    if(d==FAN){
        d=weakest(p,c);
        if(d<0)return;
        if(strength(c.in[d])>=16*(24+lo(104,p.z[j].activity)))return;
        p.pruned++;
    }else ++c.degree;
    c.in[d]={I(j)};sprout(c.in[d],c,p.z[j]);
    p.bonded++;bill+=AXON;
}
HD void divide_cell(Pool& p,Cell& c,int i,int& bill,int stock,const int8_t* g){
    int j=p.n++;Cell& t=p.z[j];t=Cell{};t.flow_ema=c.flow_ema;p.divisions++;bill+=SPLIT;
    int dv=24+ab(int(g[60]));
    int interval=4+(128+g[53])/36;
    t.refractory=interval+int(roll(p.rng)%7);
    c.refractory=interval+int(roll(p.rng)%7);
    t.noise=bound(c.noise+dv,512);c.noise=bound(c.noise-dv,512);
    for(int k=0;k<M;k++){
        int delta=(int(roll(p.rng)%65)-32)*(1+ab(int(g[61])))/64;
        t.s[k]=squash(c.s[k]+delta);c.s[k]=squash(c.s[k]-delta);
        t.alpha[k]=c.alpha[k];t.quad[k]=c.quad[k];
    }
    t.oscillator=mix(p.rng);
    U w=t.oscillator;
    for(int k=0;k<M;k++){
        int j=roll(w)%(k+1);t.quad[k]=t.quad[j];t.quad[j]=I(k);
    }
    attach(p,t,bill,stock);
    dock(p,t,i,bill);dock(p,p.z[i],j,bill);
    if(j>1){
        int prev=-1;
        for(int rep=0;rep<2;rep++){
            int l=int(roll(w)%U(j));
            if(l!=i&&l!=prev){
                prev=l;
                if(int(roll(w)%256u)<12*(FAN+1-p.z[l].degree)){
                    dock(p,p.z[l],j,bill);
                    dock(p,t,l,bill);
                }
            }
        }
    }
}
HD void develop(Pool& p,const int8_t* g,int cap,int stock,int level,int& bill){
    int prior_deaths=p.deaths;
    for(int i=p.n-1;i>=0;i--){
        Cell& c=p.z[i];int net=c.net;U draw=roll(p.rng);
        // Usable chemical potential per unit of membrane and translation
        // machinery. Demand is intensive; no preferred number of cells.
        int energy=pos(stock-bill);
        int energy_density=pos(energy-BIRTH)/(1+(upkeep(p)-p.frac)/4);
        int strain=pos(BIRTH-energy)/32;
        int enzyme=lo(96,40+g[48]/6+g[51]*c.dend/4096);
        // A short, finite cleavage reserve. No ongoing stimulation by
        // constant illuminance. Anabolism requires positive energy density.
        int basal=lo(1024,lo(2850,pos(energy-BIRTH+2850))*64/(64+(upkeep(p)-p.frac)));
        int supply=pos(BASE+c.flow_ema/32);
        int coverage=lo(1024,supply*38);
        int funding=coverage*210/(100+upkeep(p)-p.frac);
        int fuel=lo(1024,basal+funding+lo(1620,energy_density)*(148+g[52])/128);
        const int weight=int(g[13])>0 ? int(g[13]) : 0;
        const int64_t demand=int64_t(p.n)+8+p.created-p.lost+4LL*(p.bonded-p.pruned);
        const int64_t pressure=int64_t((__int128(demand)*weight)>>11);
        events+=pressure!=0;
        const int64_t before=int64_t(enzyme)+g[49]/8+(int64_t(g[50])*c.activity)/4096;
        const int64_t ceiling=42+(energy_density<50 ? energy_density : 50);
        const int64_t left=before<=pressure ? 0 : before-pressure;
        const int divide=int(((left<ceiling ? left : ceiling)*fuel)>>8);
        int deficit=lo(1024,strain*(1024-coverage)/1024);
        int die=lo(8000,pos(deficit-205)*(245+g[54])/38)+pos(g[55]*c.activity+g[56]*c.dend+g[57]*net)/8192;
        if(p.n>1 && int(draw&65535u)<die){
            bill-=SPLIT/2;p.recycled++;
            remove_cell(p,i);continue;
        }
        if(c.refractory>0)--c.refractory;
        else if(p.n<cap && stock>bill+SPLIT+2*AXON+8*TERMINAL && int(draw>>16)<
            131*divide
        ){
            divide_cell(p,c,i,bill,stock,g);
        }
        int drop=g[68]-124+(g[69]*c.activity+g[70]*c.dend+g[71]*level)/2048;
        if(c.degree&&int((draw>>4)&8191)<drop){
            int l=weakest(p,c);if(l>=0){--c.degree;c.in[l]=c.in[c.degree];p.pruned++;}
        }
        int q=g[72]-120+(g[73]*c.activity+g[74]*level+g[75]*c.dend+g[76]*net)/512;
        if(p.n>1&&stock>bill+AXON&&int((draw>>9)&16383)<q){
            int j=roll(p.rng)%p.n,ok=i!=j;
            for(int l=0;l<c.degree;l++)ok&=j!=c.in[l].src;
            if(ok)dock(p,c,j,bill);
        }
    }
    if((p.deaths!=prior_deaths||!p.muscular)&&peripheral(p)<ROOTS)
        for(int j=0;j<p.n&&peripheral(p)<ROOTS;j++)
            if(p.z[j].na<A||p.z[j].no<O)attach(p,p.z[j],bill,stock);
}
HD void synchronize(Pool& p){
    if(p.n>1){
        int total=0,local=0,coord[M]={},rate[M]={},fraction[M]={};
        for(int i=0;i<p.n;i++){total+=p.z[i].activity;local+=p.z[i].dend;}
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            coord[k]+=p.z[i].s[k];rate[k]+=p.z[i].alpha[k];fraction[k]+=p.z[i].carry[k];
        }
        for(int i=0;i<p.n;i++)for(int k=0;k<M;k++){
            Cell& c=p.z[i];c.noise=0;c.activity=total/p.n;c.dend=local/p.n;
            c.s[k]=coord[k]/p.n;c.alpha[k]=rate[k]/p.n;c.carry[k]=fraction[k]/p.n;
        }
    }
}
HD Motor tick(Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill,const Wiring* wire=nullptr){
    auto g=dna.x;
    int n=p.n,echo=0;
    int level=lo(2800,root(pos(stock-BIRTH)*5))-lo(1024,pos(BIRTH-stock)/32);
    int sum[M]={},avg[M]={},rates[M]={};
    I next[M];
    for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/2048;p.frac=cost%2048;
    // Serial membrane relaxation. New branches conduct into older
    // neighbours in the same interval; feedback traverses one delay.
    for(int i=n-1;i>=0;i--){
        Cell& self=p.z[i];
        int slew=32+3*(128+int(g[11]));
        self.net=bound(de+self.synthesis-self.flow_ema/32,2048);
        self.flow_ema+=bound(self.net,slew);
        integrate(p.z[i],g,p,f,self.net,cut,next,echo,level,wire);
        for(int k=0;k<M;k++)p.z[i].s[k]=next[k];
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=next[k];rates[k]+=p.z[i].alpha[k];}
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.s[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
        }
        if(c.no){
            contract(c,g,cut,sum,wire);
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        sum[k]=sum[k]/hi(1,p.muscular);
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    const int lim=lo(416,264+g[6]);
    const int scale0=hi(lim,root(s2+sq(96)));
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes synthesis from the external teaching flux.
    int oldbill=bill;
    develop(p,g,cap,stock,level,bill);
    for(int i=0;i<p.n;i++)p.z[i].synthesis=bill-oldbill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
}
