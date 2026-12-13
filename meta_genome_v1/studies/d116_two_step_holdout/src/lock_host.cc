#define DECISIONS 2
#include "mg1_lock.h"
namespace mg1 {
extern "C" int measure(const Policy *g,const World *w,int n,int m,int steps,int* result,U* hist,float* timing){
    (void)timing;
    #pragma omp parallel for schedule(dynamic,32) num_threads(12)
    for(int i=0;i<n*m;i++){
        Stats s{};
        rollout(g[i/n],w[i%n],steps,s,hist?hist+size_t(i)*steps*OBS*DECISIONS:nullptr);
        memcpy(result+size_t(i)*METRICS,s.v,sizeof(s.v));
    }
    return 0;
}
}
