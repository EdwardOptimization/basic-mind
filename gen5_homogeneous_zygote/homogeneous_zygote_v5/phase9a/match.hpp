#pragma once
#include "contacts.hpp"
#include "conduit.hpp"
namespace tide {
struct Ledger {int surplus,steps,soft,hard,births,lost,cells,links,acid,rent,remaining,hurt;};
HD Ledger finish(const Animal& a,const Pool& p){
    return {pos(a.e-BIRTH),a.aliveTicks,a.soft,a.hard,p.divisions,p.deaths,
            p.n,p.bonded-p.pruned,a.acid,a.rent,a.e,a.hurt};
}
struct Group {Scene scene;V u[4];int rent[4];};
HD U birthkey(int salt,int i){return mix(U(salt)+U(i)*123457u);}
HD V nerve(Pool& p,Cable& c,const DNA& gene,const Sense& delayed,int flow,int stock,int cap,int cut,int& cost){
    int phasic=flow+p.internal_cost;
    auto z=tick(p,gene,delayed,flow,stock,cap,cut,cost);
    return transmit(c,contract(p,gene,delayed,z,phasic,cut));
}
HD V respond(Scene& s,int i,int t,Spec k,const DNA& g,Pool& p,Cable& c,Patch& film,int& cost){
    Sense f;
    see(s,i,film,f);
    U seed=U(k.seed)+U(i)*501u;
    if(t==T/2 && !(mix(seed+1234u)&3u))regraft(c,seed);
    convey(c,f);
    const auto& a=s.a[i];
    return nerve(p,c,g,readout(c),a.flow,a.e,k.cap,Intact,cost);
}
inline void scalar_match(const DNA* genes,Spec k,Ledger* result,Pool* save=nullptr){
    Pool p[4]{};Scene scene;Patch film[4]={};create(scene,k,4);
    Cable c[4];
    for(int i=0;i<4;i++){germ(p[i],birthkey(k.salt,i));wire(c[i],U(k.seed)+U(i)*501u,k.mode);}
    for(int t=0;t<T;t++){
        int charge[4]={};V u[4]={};bool alive=false;
        for(int i=0;i<4;i++){
            auto& a=scene.a[i];
            if(a.e){
                alive=true;u[i]=respond(scene,i,t,k,genes[i],p[i],c[i],film[i],charge[i]);
            }
        }
        if(!alive)break;
        advance(scene,u,charge);
    }
    for(int i=0;i<4;i++){
        result[i]=finish(scene.a[i],p[i]);
        if(save) save[i]=p[i];
    }
}
}
