#include "match.hpp"
#include <cstring>
using namespace tide;
extern "C" int cpu(const DNA *p,const Spec *args,Ledger *out,int count){
    #pragma omp parallel for num_threads(16) schedule(dynamic,4)
    for(int i=0;i<count;i+=4) scalar_match(p+i,args[i/4],out+i);
    return 0;
}
extern "C" int pool_size(){return sizeof(Pool);}
