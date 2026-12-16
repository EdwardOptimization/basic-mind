#pragma once
#include "contacts.hpp"
// Pure, nonlethal electrical preparation. No actor can read a fixture name,
// a correct label, a world, a clock or an external episode counter.
namespace anonymous_bus {
using namespace tide;
struct Socket{
    Pool p;
    int ns,na,cap,cut,flux,last_tax;
    U path;
    void birth(int n,int a,U key,int maxn,int disable){
        ns=n;na=a;cap=maxn;cut=disable;flux=last_tax=0;path=mix(key);
        germ(p,key);
    }
    int units(int net)const{return net;}
    void act(const DNA& g,const int* z,int* out){
        Sense f{};f.quantum=4;f.noise=roll(path);
        // The same unlabelled voltage is available to afferent boutons and
        // to receptive fields. A wire without a mechanical load exerts no tension.
        for(int k=0;k<D;k++)for(int j=0;j<8;j++)
            f.x[k][j]=z[(8*k+j)%ns];
        int unloaded[INPUTS]={},bill=0;
        auto u=tick(p,g,f,flux,BIRTH,cap,cut,bill);
        discharge(p,g,ns,na,z,unloaded,u,flux+last_tax,cut,out);
        last_tax=bill;
    }
};
}
