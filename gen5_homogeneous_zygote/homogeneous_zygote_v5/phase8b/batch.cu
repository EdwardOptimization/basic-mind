#include <cuda_runtime.h>
#include <cstdio>
#include "nursery.hpp"
using namespace nursery;
__global__ void compete(const DNA* p, const int* group, Record* scores,int count){
    int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=count) return; // caller always uses complete 32-lane tiles
    const int *arg=group+(i/4)*4;
    U address=arg[0],seed=arg[2]; int stage=arg[1]; Cut cut=arg[3]?Single:Intact;
    DNA g=p[i];
    int seat=i%4;
    Contestant a;
    Work w;
    a.start(address,stage,mix(seed+U(seat)*4051u));
    int open=1;
    for(int t=0;t<LIFE;++t){
        if(t%WINDOW==0) open=1;
        int net=0;
        int rank=ticket(a.emit(g,cut,w,t,net),address,t,seat);
        int r=higher(rank,__shfl_xor_sync(0xffffffffu,rank,1));
        int winner=higher(r,__shfl_xor_sync(0xffffffffu,r,2));
        int pellet=a.site.kind<2?int(rank!=0):int(open && winner && rank==winner);
        a.settle(g,cut,w,net,pellet);
        if(winner) open=0;
    }
    scores[i]=a.finish();
}
#define TRY(call) do { auto err=(call); if(err!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(err));return int(err);} }while(0)
extern "C" int evaluate(const DNA *p,const int *args,Record *out,int count){
    if(count%32 || count<=0) return -1;
    static int size=0;
    static DNA *gp=nullptr;
    static Record *go=nullptr;
    static int *ga=nullptr;
    if(size<count){
        if(size){TRY(cudaFree(gp));TRY(cudaFree(go));TRY(cudaFree(ga));}
        TRY(cudaMalloc(&gp,count*sizeof(DNA)));
        TRY(cudaMalloc(&go,count*sizeof(Record)));
        TRY(cudaMalloc(&ga,count*sizeof(int)));
        size=count;
    }
    TRY(cudaMemcpy(gp,p,sizeof(DNA)*count,cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(ga,args,sizeof(int)*count,cudaMemcpyHostToDevice));
    compete<<<(count+63)/64,64>>>(gp,ga,go,count);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(out,go,count*sizeof(Record),cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int cpu(const DNA *p,const int *args,Record *out,int count){
    for(int i=0;i<count;i+=4)
        scalar_match(p+i,args[i+3],args[i],args[i+1],args[i+2],out+i);
    return 0;
}
