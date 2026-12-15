#pragma once
#include "base.hpp"
namespace tide {
// The body exposes anonymous bundles on a common set of K patches. Neither
// aperture direction nor modality is an input to any expression below.
constexpr int CAP=32, FAN=6, LENGTH=80, PORTS=D+1;
struct DNA {int8_t x[LENGTH];};
enum Cut {Intact, Single, Isolate, Synchronize, Fixed, NoMod};
struct Edge {
    I w,mu,trace,bias,mean,align;
};
struct Cell {
    I s[K], alpha[K];
    Edge aff[D],out,in[FAN];
    I src[FAN],degree,dend,activity,noise;
};
struct Pool {
    Cell z[CAP];
    Motor copy;
    U rng;
    int n,divisions,deaths,bonded,pruned;
};
static_assert(sizeof(DNA)==LENGTH);
HD void germ(Pool& p,U key){
    p.n=1; p.z[0]=Cell{}; p.rng=mix(key);
    p.copy=Motor{};p.divisions=p.deaths=p.bonded=p.pruned=0;
}
HD int squash(int r){return bound(r,1024);}
HD int normsig(int x){return bound(x,126)+128;}
HD int polarity(int x){return (x>0)-(x<0);}
// Scalar local plasticity on each vector bundle. trace and all slow variables
// here are synaptic, identical on both sides of the body boundary.
HD void plastic(Edge& h,const int8_t *g,int net,int mod,int cut){
    int r=bound(net,1024);
    int teacher=bound((g[8]*r+g[9]*mod+g[10]*h.align+g[11]*h.mean)/64,2048);
    int change=(teacher*h.trace)/8192;
    int quiet=normsig(g[12]*2+g[13]*ab(mod)/512);
    int delta=(change*(128+g[14]))/128-(quiet*h.w)/65536;
    int delta_m=((g[15]*h.trace+g[16]*h.align)/256*r)/2048-(quiet*h.mu)/65536;
    int on=(cut!=Fixed);
    h.w=bound(h.w+on*delta,16384); h.mu=bound(h.mu+on*delta_m,12288);
}
HD void send(Edge& h,const int8_t* g,const I *pre,const I* post,const I *copy,
             int net,int md,int cut,int* sum,int* mod){
    plastic(h,g,net,md,cut);
    int total=0,mag=0,after=0,echo=0;
    for(int k=0;k<K;k++){
        total+=pre[k];mag+=ab(pre[k]);after+=pre[k]*post[k];echo+=pre[k]*copy[k];
    }
    int avg=total/K,rms=mag/K,corr=after/(K*512),align=echo/(K*512);
    int wt=bound(g[0]+h.w/64+g[1]*pos(avg)/512+g[2]*pos(-avg)/512+
        g[3]*rms/512+g[4]*h.bias/256+g[5]*corr/1024+g[6]*h.mean/512+g[7]*md/1024,256);
    int chem=bound(g[17]+h.mu/64+g[18]*avg/512+g[19]*corr/1024,256);
    for(int k=0;k<K;k++){
        sum[k]+=wt*pre[k];
        mod[k]+=chem*pre[k];
    }
    if(cut==Fixed)return;
    int retain=normsig(g[20]+g[21]*ab(corr)/512);
    int co=bound((g[22]*align+g[23]*corr+g[24]*avg+g[25]*rms)/64,3072);
    h.trace=bound((retain*h.trace+(256-retain)*co)/256,3072);
    h.mean=(h.mean*(g[26]+128)+avg*(128-g[26]))/256;
    h.align=bound(align,2048);
    h.bias=bound((g[27]*rms+g[28]*corr+g[29]*md)/512,512);
}
HD void integrate(Cell& c,const int8_t* g,const Pool& p,const Sense& f,int net,int cut,I* next){
    int a[K]={},m[K]={};
    for(int j=0;j<D;j++)send(c.aff[j],g,f.x[j],c.s,p.copy.lane,net,c.dend,cut,a,m);
    for(int j=0;j<c.degree;j++)send(c.in[j],g,p.z[c.src[j]].s,c.s,p.copy.lane,net,c.dend,cut,a,m);
    int av=0,exc=0;
    for(int k=0;k<K;k++){
        int z=c.s[k],x=bound(a[k]/64,4096),y=bound(m[k]/128,2048)*(cut!=NoMod);
        int raw=g[30]+(g[31]*z+g[32]*x+g[33]*y+g[34]*c.noise+
                 g[35]*net+g[36]*c.dend+g[37]*ab(x-z))/1024;
        c.alpha[k]=normsig(raw);
        int r=(g[38]*x+g[39]*z+g[40]*y+g[41]*net+g[42]*c.noise+
               g[43]*ab(x)+g[44]*c.activity)/64;
        int cand=squash(r+g[45]*bound((x*y)/1024,4096)/64+g[46]*pos(r)/128+g[47]*4);
        next[k]=z+(cand-z)*c.alpha[k]/256;
        av+=y;exc+=ab(next[k]);
    }
    c.dend=av/K;
    c.activity=exc/K;
}
HD void remove_cell(Pool& p,int i){
    int top=--p.n;p.deaths++;p.pruned+=p.z[i].degree;
    if(top!=i)p.z[i]=p.z[top];
    for(int j=0;j<p.n;j++){
        Cell& c=p.z[j];
        for(int l=c.degree-1;l>=0;l--){
            if(c.src[l]==i){
                --c.degree;c.src[l]=c.src[c.degree];c.in[l]=c.in[c.degree];p.pruned++;
            }else if(c.src[l]==top)c.src[l]=i;
        }
    }
}
HD int activity_gate(const int8_t* g,int first,const Cell& c,int net){
    return g[first]+(g[first+1]*c.activity+g[first+2]*c.dend+g[first+3]*net+
        g[first+4]*c.noise+g[first+5]*c.out.trace)/768;
}
HD void develop(Pool& p,const int8_t* g,int cap,int net,int stock,int cut,int &bill){
    // Process only cells alive at the beginning. New daughters enter next tick.
    int before=p.n;
    for(int i=before-1;i>=0;i--){
        Cell& c=p.z[i];
        U draw=roll(p.rng);
        int divide=pos(activity_gate(g,48,c,net));
        int die=pos(activity_gate(g,54,c,net));
        if(p.n>1 && int(draw&65535u)<die){ remove_cell(p,i);continue; }
        if(p.n<cap && stock>bill+340 && int(draw>>16)<3*divide){
            int j=p.n++;p.divisions++;bill+=340;
            Cell& t=p.z[j];t=c;t.degree=0;
            int dv=(1+ab(int(g[60])))*2;
            c.noise=bound(c.noise-dv,512);t.noise=bound(t.noise+dv,512);
            int e=(int(roll(p.rng)%65)-32)*(1+ab(int(g[61])))/64;
            for(int k=0;k<K;k++){
                t.s[k]=squash(t.s[k]+e);c.s[k]=squash(c.s[k]-e);
            }
        }
        if(c.degree){
            int l=roll(p.rng)%c.degree;
            int prune=pos(activity_gate(g,62,c,net)+g[68]*ab(c.in[l].trace)/512);
            if(int(roll(p.rng)&4095u)<prune){
                --c.degree;c.src[l]=c.src[c.degree];c.in[l]=c.in[c.degree];p.pruned++;
            }
        }
        if(p.n>1 && c.degree<FAN && cut!=Isolate && stock>bill+24){
            int j=roll(p.rng)%p.n;
            int ok=i!=j;
            for(int l=0;l<c.degree;l++)ok&=j!=c.src[l];
            int q=pos(activity_gate(g,69,c,net)+g[75]*p.z[j].activity/512+
                     g[76]*ab(c.noise-p.z[j].noise)/512);
            if(ok && int(roll(p.rng)&1023u)<q){
                c.src[c.degree]=j;c.in[c.degree++]=Edge{};p.bonded++;bill+=24;
            }
        }
    }
}
// Public inputs are the current afferents, last net energy increment and
// available reserves. The caller chooses a capacity and a counterfactual mask.
HD Motor tick(Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill){
    auto g=dna.x;
    int net=bound(de/4,1024),n=p.n;
    bill=2*n+PORTS*n+p.bonded-p.pruned;
    int sum[K]={},md[K]={},avg[K]={},rates[K]={};
    I next[CAP][K];
    for(int i=0;i<n;i++){
        integrate(p.z[i],g,p,f,net,cut,next[i]);
        if(cut==Synchronize){
            for(int k=0;k<K;k++){avg[k]+=next[i][k];rates[k]+=p.z[i].alpha[k];}
        }
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];
        for(int k=0;k<K;k++){
            c.s[k]=cut==Synchronize?avg[k]/n:next[i][k];
            if(cut==Synchronize)c.alpha[k]=rates[k]/n;
        }
        send(c.out,g,c.s,p.copy.lane,p.copy.lane,net,c.dend,cut,sum,md);
    }
    Motor u{};
    for(int k=0;k<K;k++){
        int a=sum[k]/n,m=md[k]/n;
        u.lane[k]=squash((a*(128+g[77])+m*g[78])/8192+p.copy.lane[k]*g[79]/128);
    }
    p.copy=u;
    develop(p,g,cap,net,stock,cut,bill);
    if(cut==Synchronize){
        int total=0,local=0;
        for(int i=0;i<p.n;i++){total+=p.z[i].activity;local+=p.z[i].dend;}
        for(int i=0;i<p.n;i++){
            Cell& c=p.z[i];c.noise=0;c.activity=total/p.n;c.dend=local/p.n;
            for(int k=0;k<K;k++){c.s[k]=avg[k]/n;c.alpha[k]=rates[k]/n;}
        }
    }
    return u;
}
}
