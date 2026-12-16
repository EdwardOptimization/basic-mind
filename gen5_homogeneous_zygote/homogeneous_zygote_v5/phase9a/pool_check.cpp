// Standalone C++17 regeneration of complete host pools, without CUDA.
#include "cpu.cpp"
extern "C" void regen(const DNA* p,const Spec* args,Ledger* out,Pool* memory,int n){
    #pragma omp parallel for num_threads(16) schedule(dynamic,4)
    for(int i=0;i<n;i+=4)scalar_match(p+i,args[i/4],out+i,memory+i);
}
