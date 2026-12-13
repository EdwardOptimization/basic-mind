#include <cuda_runtime.h>
#define DECISIONS 2
#include "oscillation.h"
namespace d117 {
__global__ void batch(const Policy *g,const World *w,int n,int m,int steps,int* out,U* trace){
    int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=n*m)return;
    Stats s{};
    const Policy& p=g[i/n];
    World world=w[i%n];
    rollout(p,world,steps,s,trace?trace+size_t(i)*steps*OBS*DECISIONS:nullptr);
    #pragma unroll
    for(int j=0;j<METRICS;j++)out[i*METRICS+j]=s.v[j];
}
extern "C" int measure(const Policy *g,const World *w,int n,int m,int steps,int* result,U* hist,float* timing){
    Policy* devp=nullptr;World* devw=nullptr;int* out=nullptr;U* trace=nullptr;
    cudaEvent_t begin,end;
    size_t main_bytes=size_t(n)*m*METRICS*4,more=size_t(n)*m*steps*OBS*DECISIONS*4;
    #define CUDACHECK(expr) do{auto code=(expr);if(code!=cudaSuccess)return int(code);}while(0)
    CUDACHECK(cudaMalloc(&devp,m*sizeof(Policy)));
    CUDACHECK(cudaMalloc(&devw,n*sizeof(World)));
    CUDACHECK(cudaMalloc(&out,main_bytes));
    if(hist)CUDACHECK(cudaMalloc(&trace,more));
    CUDACHECK(cudaMemcpy(devp,g,m*sizeof(Policy),cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(devw,w,n*sizeof(World),cudaMemcpyHostToDevice));
    CUDACHECK(cudaEventCreate(&begin));CUDACHECK(cudaEventCreate(&end));
    CUDACHECK(cudaEventRecord(begin));
    batch<<<(n*m+127)/128,128>>>(devp,devw,n,m,steps,out,trace);
    CUDACHECK(cudaGetLastError());
    CUDACHECK(cudaEventRecord(end));CUDACHECK(cudaEventSynchronize(end));
    CUDACHECK(cudaEventElapsedTime(timing,begin,end));
    CUDACHECK(cudaMemcpy(result,out,main_bytes,cudaMemcpyDeviceToHost));
    if(hist)CUDACHECK(cudaMemcpy(hist,trace,more,cudaMemcpyDeviceToHost));
    CUDACHECK(cudaFree(devp));CUDACHECK(cudaFree(devw));CUDACHECK(cudaFree(out));
    if(trace)CUDACHECK(cudaFree(trace));
    CUDACHECK(cudaEventDestroy(begin));CUDACHECK(cudaEventDestroy(end));
    return 0;
}
}
