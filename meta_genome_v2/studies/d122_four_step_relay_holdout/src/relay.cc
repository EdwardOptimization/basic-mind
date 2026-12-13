#include "relay.h"
namespace v2 {
extern "C" int relay(const Gene* g,const Line* cases,const Setting* w,int lines,int n,int length,
                      Stats* scores,Event* trace,Capture* states){
    #pragma omp parallel for schedule(dynamic,4)
    for(int k=0;k<n*lines;k++){
        int j=k/n;
        Stats z{};
        trial(g[j],cases[j],w[k%n],length,z,trace+size_t(k)*length,states[k]);
        scores[k]=z;
    }
    return 0;
}
}

