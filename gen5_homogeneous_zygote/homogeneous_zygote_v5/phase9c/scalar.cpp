// Fresh g++ translation independent of the two CUDA builds. Only the saved
// public probe inputs are replayed here, never the full training population.
#include "cpu.cpp"
extern "C" int pools(const DNA *p,const Spec *args,Ledger *out,int count,Pool *pool){
    #pragma omp parallel for num_threads(16) schedule(dynamic,4)
    for(int i=0;i<count;i+=4)scalar_match(p+i,args[i/4],out+i,pool+i);
    return 0;
}
