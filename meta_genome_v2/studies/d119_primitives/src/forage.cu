#include <cuda_runtime.h>
#include "pasture.h"
namespace v2 {
template<bool Detailed>
__global__ void batch(const Gene* genes,const Setting* worlds,int groups,int p,int n,int length,int cut,int branch,Stats* out,Event* hist){
    int row=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(row>=groups*p*n)return;
    int a=row/n,s=a/p;
    Stats stats{};
    develop<Detailed>(genes[a],worlds[s*n+row%n],length,cut,branch,stats,
                      Detailed?hist+size_t(row)*length:nullptr);
    out[row]=stats;
}
struct Buffers{
    Gene* g;Setting* w;Stats* s;Event* t;
    size_t gg,ww,ss,tt;
};
static Buffers arena{};
template<class T>
int ensure(T*& at,size_t& old,size_t need){
    if(old>=need)return 0;
    cudaError_t rc=cudaFree(at);if(rc)return int(rc);
    old=0;rc=cudaMalloc(&at,need*sizeof(T));if(rc)return int(rc);
    old=need;return 0;
}
extern "C" int pasture(const Gene* g,const Setting* w,int groups,int p,int n,int length,int cut,int branch,
                        Stats* result,Event* history){
    size_t m=groups*p*n;
    auto& x=arena;
    #define RUN(expr) do{int code=int(expr);if(code)return code;}while(0)
    RUN(ensure(x.g,x.gg,groups*p));RUN(ensure(x.w,x.ww,groups*n));RUN(ensure(x.s,x.ss,m));
    if(history){RUN(ensure(x.t,x.tt,m*length));RUN(cudaMemset(x.t,0,m*length*sizeof(Event)));}
    RUN(cudaMemcpy(x.g,g,groups*p*sizeof(Gene),cudaMemcpyHostToDevice));
    RUN(cudaMemcpy(x.w,w,groups*n*sizeof(Setting),cudaMemcpyHostToDevice));
    if(history)batch<true><<<(m+127)/128,128>>>(x.g,x.w,groups,p,n,length,cut,branch,x.s,x.t);
    else batch<false><<<(m+127)/128,128>>>(x.g,x.w,groups,p,n,length,cut,branch,x.s,nullptr);
    RUN(cudaGetLastError());
    RUN(cudaMemcpy(result,x.s,m*sizeof(Stats),cudaMemcpyDeviceToHost));
    if(history)RUN(cudaMemcpy(history,x.t,m*length*sizeof(Event),cudaMemcpyDeviceToHost));
    return 0;
}
}
