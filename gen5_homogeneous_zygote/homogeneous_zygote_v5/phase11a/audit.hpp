#pragma once
#include "match.hpp"
#include <cassert>
namespace tide {
struct Budget{L v,m[S];};
inline Budget inventory(const Lagoon& s){
    Budget a{};a.v=-s.boundaryV;
    for(int k=0;k<S;k++)a.m[k]=L(s.extracted[k])-s.boundaryM[k];
    for(int j=0;j<s.nodes;j++){
        const auto& b=s.b[j];assert(b.water>0);
        a.v+=b.water;
        for(int k=0;k<S;k++){assert(b.m[k]>=0);a.m[k]+=b.m[k];}
    }
    return a;
}
inline void balance(const Lagoon& s,const Budget& a){
    Budget b=inventory(s);
    assert(a.v==b.v);
    for(int k=0;k<S;k++)assert(a.m[k]==b.m[k]);
}
}
