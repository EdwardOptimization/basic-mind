#include <cuda_runtime.h>
#include "relay.h"
namespace v2 {
struct Space122 {
    Gene* g;Line* a;Setting* w;Stats* s;Event* t;Capture* c;
    size_t pg,pa,pw,ps,pt,pc;
};
static Space122 pool122{};
template<class T>
int grow(T*& p,size_t& have,size_t need){
    if(have>=need)return 0;
    if(p){
        auto e=cudaFree(p);
        if(e)return int(e);
        p=nullptr;have=0;
    }
    auto e=cudaMalloc(&p,need*sizeof(T));if(e)return int(e);
    have=need;
    return 0;
}
__global__ void examine(Space122 a,int n,int length){
    int row=int(blockIdx.x*blockDim.x+threadIdx.x);
    int i=row/n;
    Stats z{};
    trial(a.g[i],a.a[i],a.w[row%n],length,z,a.t+size_t(row)*length,a.c[row]);
    a.s[row]=z;
}
extern "C" int relay(const Gene* g,const Line* cases,const Setting* w,int lines,int n,int length,
                      Stats* scores,Event* trace,Capture* states){
    auto& a=pool122;
    size_t m=size_t(n)*lines;
    if(n%32!=0)return -11;
    #define ENSURE122(expr) do{int ec=int(expr);if(ec)return ec;}while(0)
    ENSURE122(grow(a.g,a.pg,lines));ENSURE122(grow(a.a,a.pa,lines));
    ENSURE122(grow(a.w,a.pw,n));ENSURE122(grow(a.s,a.ps,m));
    ENSURE122(grow(a.t,a.pt,m*length));ENSURE122(grow(a.c,a.pc,m));
    ENSURE122(cudaMemcpy(a.g,g,lines*sizeof(Gene),cudaMemcpyHostToDevice));
    ENSURE122(cudaMemcpy(a.a,cases,lines*sizeof(Line),cudaMemcpyHostToDevice));
    ENSURE122(cudaMemcpy(a.w,w,n*sizeof(Setting),cudaMemcpyHostToDevice));
    ENSURE122(cudaMemset(a.c,0,m*sizeof(Capture)));
    ENSURE122(cudaMemset(a.t,0,m*length*sizeof(Event)));
    examine<<<m/32,32>>>(a,n,length);
    ENSURE122(cudaGetLastError());
    ENSURE122(cudaMemcpy(scores,a.s,m*sizeof(Stats),cudaMemcpyDeviceToHost));
    ENSURE122(cudaMemcpy(states,a.c,m*sizeof(Capture),cudaMemcpyDeviceToHost));
    ENSURE122(cudaMemcpy(trace,a.t,m*length*sizeof(Event),cudaMemcpyDeviceToHost));
    return 0;
}
}

