#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif
namespace tide {
using U = uint32_t;
using I = int16_t;
using L = int64_t;
constexpr int K=64, D=10, MUS=4, T=768, BIRTH=41000, BASE=51, UNIT=2170;
HD int lo(int a,int b){return a<b?a:b;}
HD int hi(int a,int b){return a>b?a:b;}
HD int ab(int x){return hi(x,-x);}
HD int bound(int x,int m){return hi(-m,lo(m,x));}
HD int pos(int x){return hi(0,x);}
HD int sq(int x){return x*x;}
HD int root(int s){
    if(!s)return 0;
#ifdef __CUDA_ARCH__
    int r=(int)__fsqrt_rn((float)s);
#else
    int r=int(__builtin_sqrtf((float)s));
#endif
    return r-(r*r>s)+((r+1)*(r+1)<=s);
}
HD U mix(U x){ x^=x>>16; x*=0x7feb352dU; x^=x>>15; x*=0x846ca68bU;return x^(x>>16); }
HD U roll(U& r){r+=0x9e3779b9U;return mix(r);}
struct V{int x,y;};
HD V operator+(V a,V b){return {a.x+b.x,a.y+b.y};}
HD V operator-(V a,V b){return {a.x-b.x,a.y-b.y};}
HD V scale(V a,int n,int d){return {a.x*n/d,a.y*n/d};}
HD int dot(V a,V b){return a.x*b.x+a.y*b.y;}
HD int norm2(V a){return dot(a,a);}
HD int norm(V a){return root(norm2(a));}
HD V limit(V a,int m){int r=norm(a);return r>m?scale(a,m,r):a;}
HD V cardinal(int i){
    return {256*((i==0)-(i==2)),256*((i==1)-(i==3))};
}
HD V unit(int i){
    i/=2; // two independent parallel apertures at each angle
    V u=cardinal(i/2);
    if(i&1) return scale(u+cardinal((i/2+1)%4),181,256);
    return u;
}
// Cold transducer state. Optics and mechanics generate ten continuous
// angular fields. All 16 anonymous four-pole bundles have separate quanta.
constexpr int BUNDLES_BODY=16,BUNDLES=BUNDLES_BODY;
static const U walk_cpu[]={
#include "poisson.inc"
};
#ifdef __CUDACC__
static __device__ const U walk_gpu[]={
#include "poisson.inc"
};
#endif
HD U lookup(int n){
#ifdef __CUDA_ARCH__
    return walk_gpu[n];
#else
    return walk_cpu[n];
#endif
}
HD int arrivals(int a,U bits,int q){
    // q is log2 of calibrated physical flux per arrival (1..7).
    const U n=ab(a)<<(7-q);
    const int whole=n>>7;
    int number=0;
    if(whole){
        U v=mix(bits+0x914f0313u);
        int j=v>>24;
        U t=lookup(2048+whole*256+j);
        number=((v&0xffffffu)<(t&0xffffffu))?j:int(t>>24);
    }
    if(n&127){
        U v=mix(bits^0x61fd172du);
        int j=v>>28;
        U t=lookup((n&127)*16+j);
        number+=((v&0xfffffffu)<(t&0xfffffffu))?j:int(t>>28);
    }
    return bound((a<0?-number:number)*(1<<q),4096);
}
HD int sample_flux(int a,U bits,int q){
    // Independent arrivals add. Split bright high-flux measurements so
    // that each exact Poisson table lookup stays in the 0..96 range.
    if(q>=4)return arrivals(a,bits,q);
    int x=0;
    for(int j=0;j<(1<<(4-q));j++){
        int z=bound(a,96<<q);
        x+=arrivals(z,bits+U(j)*0x72df4f31u,q);
        a-=z;
        if(!a)break;
    }
    return bound(x,4096);
}
struct Sense { I x[D][8]; U noise; int quantum; };
struct Wiring{I in[D*K],out[MUS],ports[D*K];};
HD int channel(const Sense& f,int ix,const Wiring* wire){
    if(wire)return wire->ports[wire->in[ix]];
    int row=ix/K,k=ix%K,q=k/16,d=k&7;
    int a=f.x[row][2*q],b=f.x[row][2*q+1];
    // Partial superposition of adjacent apertures. Two independent fibres per orientation.
    int intensity=bound(((8-d)*a+d*b)/8,1536);
    return sample_flux(intensity,f.noise+U(ix)*0x9e3779b9u,row<6?f.quantum:lo(4,f.quantum));
}

struct Motor {I lane[MUS];};
HD V thrust(const Motor& u){
    V sum{};
    for(int j=0;j<MUS;j++) sum=sum+scale(cardinal(j),(u.lane[j]/8)*8,256);
    return limit(sum,1024);
}
}
