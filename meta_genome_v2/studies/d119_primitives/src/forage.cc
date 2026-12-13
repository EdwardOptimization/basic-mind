#include "pasture.h"
namespace v2 {
extern "C" int pasture(const Gene* g,const Setting* w,int groups,int p,int n,int length,int cut,int branch,
                         Stats* result,Event* history){
    #pragma omp parallel for schedule(static)
    for(int row=0;row<groups*p*n;row++){
        int a=row/n,s=a/p;
        Stats value{};
        if(history)develop<true>(g[a],w[s*n+row%n],length,cut,branch,value,history+size_t(row)*length);
        else develop<false>(g[a],w[s*n+row%n],length,cut,branch,value,nullptr);
        result[row]=value;
    }
    return 0;
}
extern "C" int sizes(int* s){
    int v[]={sizeof(Brain),sizeof(Slot),sizeof(Gene),sizeof(Pool),sizeof(Ticket),sizeof(Stats),sizeof(Event)};
    memcpy(s,v,sizeof(v));return 0;
}
}
