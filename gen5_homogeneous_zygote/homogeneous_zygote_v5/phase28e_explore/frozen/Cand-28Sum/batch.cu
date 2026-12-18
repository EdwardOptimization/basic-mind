#include <cuda_runtime.h>
#include <cstdio>
#include "cpu.cpp"
using namespace tide;
struct Witness {
    int stock0[S],store96[8][S],positive96[8],eps[S],over16_ticks,internal_cell_ticks,multi_pos_ticks;
};
static_assert(sizeof(Witness)==71*sizeof(int) && T==768);
__global__ void compete(const DNA* dna,const Spec* specs,Ledger* out,Pool* bodies,Transit* fifo,int duration,Witness* obs){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    int i=id%4;Spec k=specs[id/4];
    __shared__ Group tmp[8];
    Group& t=tmp[threadIdx.x/4];
    Pool& p=bodies[id];
    DNA gene=dna[id];
    Patch film{};Transit& delay=fifo[id];delay=Transit{};
    germ(p,birthkey(k.salt,i));
    if(!i)initialize(t.scene,k,4);
    __syncwarp();
    int previous_income=0,over16_ticks=0,pure_internal_ticks=0;
    for(int iter=0;iter<duration;iter++){
        Animal& a=t.scene.a[i];

        if(a.e){
            over16_ticks += (p.n > 16);
            for(int h=0;h<p.n;h++) pure_internal_ticks += (!p.z[h].na && !p.z[h].no);
            Sense f;
            see(t.scene,i,film,f);
            int cost=0;
            Motor u=tick(p,gene,afferent(delay,f,a,iter),a.flow,a.e,k.cap,Intact,cost);
            t.u[i]=efferent(delay,thrust(u),a,iter);t.rent[i]=cost;
        }
        __syncwarp();
        if(!i)advance(t.scene,t.u,t.rent);
        __syncwarp();
        if(obs && (iter+1)%96==0){
            const Lagoon& s=t.scene;
            Witness& w=obs[id];
            int window=iter/96;
            if(!window)for(int k=0;k<S;k++){w.stock0[k]=s.stock0[k];w.eps[k]=s.eps[k];}
            for(int j=0;j<s.nodes;j++){
                const Basin& b=s.b[j];
                if(b.kind==1)w.store96[window][b.band]=b.store;
            }
            w.positive96[window]=a.income-previous_income;
            previous_income=a.income;
        }
        __syncwarp();
    }
    out[id]=finish(t.scene.a[i],p);
    if(obs){
        obs[id].over16_ticks=over16_ticks;
        obs[id].multi_pos_ticks=t.scene.multi_pos_ticks[i];
        obs[id].internal_cell_ticks=pure_internal_ticks;
    }
}
#define TRY(call) do { auto err=(call); if(err!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(err));return int(err);} }while(0)
extern "C" int evaluate(const DNA *p,const Spec *args,Ledger *out,Witness* log,int count){
    if(count%32 || count<=0) return -1;
    static int size=0;
    static DNA *gp=nullptr;
    static Ledger *go=nullptr;
    static Witness* glog=nullptr;
    static Spec *ga=nullptr;
    static Pool *bp=nullptr;static Transit *pipe=nullptr;
    if(size<count){
        if(size){TRY(cudaFree(glog));TRY(cudaFree(gp));TRY(cudaFree(go));TRY(cudaFree(ga));TRY(cudaFree(bp));TRY(cudaFree(pipe));}
        TRY(cudaMalloc(&glog,count*sizeof(Witness)));
        TRY(cudaMalloc(&gp,count*sizeof(DNA)));
        TRY(cudaMalloc(&go,count*sizeof(Ledger)));
        TRY(cudaMalloc(&ga,(count/4)*sizeof(Spec)));
        TRY(cudaMalloc(&bp,count*sizeof(Pool)));TRY(cudaMalloc(&pipe,count*sizeof(Transit)));
        size=count;
    }
    TRY(cudaMemcpy(gp,p,sizeof(DNA)*count,cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(ga,args,sizeof(Spec)*(count/4),cudaMemcpyHostToDevice));
    compete<<<count/32,32>>>(gp,ga,go,bp,pipe,T,glog);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(out,go,count*sizeof(Ledger),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(log,glog,count*sizeof(Witness),cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int proof(const DNA *p,const Spec *args,Ledger *out,int count,Pool* reference,Pool* device){
    if(count%32 || count<=0)return -1;
    DNA* gp; Ledger* go; Spec* ga; Pool* bp; Transit *pipe;
    TRY(cudaMalloc(&gp,count*sizeof(DNA)));TRY(cudaMalloc(&go,count*sizeof(Ledger)));
    TRY(cudaMalloc(&ga,count/4*sizeof(Spec)));TRY(cudaMalloc(&bp,count*sizeof(Pool)));TRY(cudaMalloc(&pipe,count*sizeof(Transit)));
    TRY(cudaMemset(bp,0,count*sizeof(Pool)));
    TRY(cudaMemcpy(gp,p,sizeof(DNA)*count,cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(ga,args,sizeof(Spec)*(count/4),cudaMemcpyHostToDevice));
    compete<<<count/32,32>>>(gp,ga,go,bp,pipe,192,nullptr);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(out,go,count*sizeof(Ledger),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(device,bp,count*sizeof(Pool),cudaMemcpyDeviceToHost));
    TRY(cudaFree(gp));TRY(cudaFree(go));TRY(cudaFree(ga));TRY(cudaFree(bp));TRY(cudaFree(pipe));
    return 0;
}
extern "C" int warm(){TRY(cudaFree(0));return 0;}
extern "C" int scalar_probe(const DNA *p,const Spec *args,Ledger *out,int count,Pool* reference){
    #pragma omp parallel for num_threads(16) schedule(dynamic,1)
    for(int i=0;i<count/4;i++)scalar_match(p+4*i,args[i],out+4*i,reference+4*i,192);
    return 0;
}
