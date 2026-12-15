#pragma once
#include "kernel.hpp"
#include "world2d.hpp"
namespace tide {
struct Ledger {int surplus,steps,soft,hard,births,lost,cells,links,acid,rent,remaining,hurt;};
HD Ledger finish(const Animal& a,const Pool& p){
    return {pos(a.e-BIRTH),a.aliveTicks,a.soft,a.hard,p.divisions,p.deaths,
            p.n,p.bonded-p.pruned,a.acid,a.rent,a.e,a.hurt};
}
struct Group {Scene scene;V u[4];int rent[4];};
HD U birthkey(int salt,int i){return mix(U(salt)+U(i)*123457u);}
inline void scalar_match(const DNA* genes,Spec k,Ledger* result,Pool* save=nullptr){
    Pool p[4]{};Scene scene;Patch film[4]={};create(scene,k,4);
    for(int i=0;i<4;i++) germ(p[i],birthkey(k.salt,i));
    for(int t=0;t<T;t++){
        int charge[4]={};V u[4]={};bool alive=false;
        for(int i=0;i<4;i++){
            auto& a=scene.a[i];
            if(a.e){
                alive=true; Sense f;see(scene,i,film[i],f);
                Motor out=tick(p[i],genes[i],f,a.flow,a.e,k.clamp?1:CAP,k.clamp,charge[i]);
                u[i]=thrust(out);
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
