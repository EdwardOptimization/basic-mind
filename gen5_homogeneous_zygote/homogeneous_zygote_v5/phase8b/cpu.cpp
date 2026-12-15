#include "nursery.hpp"
using namespace nursery;
extern "C" int verify_batch(const DNA *p,const int *args,Record *out,int count){
#pragma omp parallel for schedule(dynamic,8) num_threads(24)
    for(int i=0;i<count;i+=4)
        scalar_match(p+i,args[i+3],args[i],args[i+1],args[i+2],out+i);
    return 0;
}
