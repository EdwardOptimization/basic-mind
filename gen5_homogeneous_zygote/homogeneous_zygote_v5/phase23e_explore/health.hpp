#pragma once
#include "audit.hpp"
#include <memory>
#include <cassert>
// Structural directed reachability. Start at the muscle cell itself, before taking any edge.
// A diagnostic cut leaves the anatomical c.in graph unchanged.
inline void wiring_health(const tide::Pool& p,tide::L& mounted,tide::L& reached){
    using namespace tide;
    int queue[CAP],tail=0;
    bool discovered[CAP]={};
    for(int j=0;j<p.n;j++)if(p.z[j].no){queue[tail++]=j;discovered[j]=true;}
    assert(tail==p.muscular);
    mounted=used_sites(p.sensory);
    unsigned mask=0;
    for(int a=0;a<tail;a++){
        const Cell& c=p.z[queue[a]];
        if(c.na)mask|=1u<<slot(c.aff.src);
        for(int k=0;k<c.degree;k++){
            int src=c.in[k].src;
            assert(src>=0 && src<p.n);
            if(!discovered[src]){queue[tail++]=src;discovered[src]=true;}
        }
    }
    reached=used_sites(mask);
    assert(!(mask&~p.sensory) && reached<=mounted && mounted<=8);
}
