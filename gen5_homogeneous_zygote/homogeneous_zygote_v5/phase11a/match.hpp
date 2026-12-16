#pragma once
#if LEGACY
#include "legacy.hpp"
#else
#include "kernel.hpp"
#endif
#include "tidal2d.hpp"
namespace tide {
struct Ledger {int surplus,steps,income,loss,births,lost,cells,links,absorbed,rent,remaining,hurt,hits,motor;};
HD Ledger finish(const Animal& a,const Pool& p){
    return {pos(a.e-BIRTH),a.aliveTicks,a.income,a.loss,p.divisions,p.deaths,
            p.n,p.bonded-p.pruned,a.absorbed,a.rent,a.e,a.hurt,a.hits,a.motor};
}
using Habitat=Lagoon;
HD void initialize(Habitat& h,Spec k,int n){flood(h,k,n);}
struct Group {Habitat scene;V u[4];int rent[4];};
HD U birthkey(int salt,int i){return mix(U(salt)+U(i)*123457u);}
inline void scalar_match(const DNA* genes,Spec k,Ledger* result,Pool* save=nullptr,int duration=T){
    Transit delay[4]{};Pool p[4]{};Habitat scene;Patch film[4]={};initialize(scene,k,4);
    for(int i=0;i<4;i++) germ(p[i],birthkey(k.salt,i));
    for(int t=0;t<duration;t++){
        int charge[4]={};V u[4]={};bool alive=false;
        for(int i=0;i<4;i++){
            auto& a=scene.a[i];
            if(a.e){
                alive=true; Sense f;see(scene,i,film[i],f);
                Motor out=tick(p[i],genes[i],afferent(delay[i],f,a,t),a.flow,a.e,k.cap,Intact,charge[i]);
                u[i]=efferent(delay[i],thrust(out),a,t);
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
