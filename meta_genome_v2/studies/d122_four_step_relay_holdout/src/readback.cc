#include "readback.h"
using namespace receipt;
extern "C" int restate(const Record* src,int* result,int bodies,int n){
    int failed=0;
    #pragma omp parallel for reduction(+:failed)
    for(int i=0;i<bodies;i++){
        try{
            Account a{};
            for(int t=0;t<n;t++)a.step(src[size_t(i)*n+t]);
            a.settle();
            std::copy(a.total,a.total+36,result+36*i);
        }catch(const std::logic_error&){++failed;}
    }
    return failed;
}

