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
constexpr int K=16, D=6, MUS=4, T=768, BIRTH=41000, BASE=51, UNIT=4630;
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
struct Sense {I x[D][K];};
struct Motor {I lane[MUS];};
HD V thrust(const Motor& u){
    V sum{};
    for(int j=0;j<MUS;j++) sum=sum+scale(cardinal(j),(u.lane[j]/8)*8,256);
    return limit(sum,1024);
}
}
