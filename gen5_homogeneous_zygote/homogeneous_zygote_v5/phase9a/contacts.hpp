#pragma once
#include "kernel.hpp"
namespace tide {
// Motor-endplate potentials are sums of local cutaneous and corticospinal currents.
// Afferent index is a socket label, never an actuator identity.
HD void discharge(Pool& p,const DNA& g,int ns,int na,const int* local,
                  const int* spindle,Motor cortex,int de,int cut,int* cmd){
    int x[INPUTS];
    for(int i=0;i<ns;i++){
        int push=cortex.lane[i%4]-cortex.lane[(i+2)%4];
        x[i]=bound(local[i]+push*(272+g.x[84]/5)/110,1024);
    }
    route(p.root,g.x,ns,na,x,spindle,bound(de,2048),cut!=Fixed&&cut!=FixedRoot,cmd);
}
}
namespace tide {
// Local force transduction on an opposed muscle bundle. This is a mechanical
// contact potential, computed from delayed skin and spindle afferents only.
HD V impulse(Pool& p,const DNA& g,const Sense& f,Motor raw,int phasic,int cut){
    auto h=g.x;
    int force=lo(1200,norm(f.load)),dv=norm(f.flow);
    // Mechanosensitive channels at each recruited motor unit receive
    // independent quanta. Precision depends on actual concurrent samples.
    int charge=0;
    for(int i=0;i<p.muscular;i++)charge+=sample_flux(force,mix(f.noise+U(i)*0xb47f5927u),7);
    force=lo(1300,(charge*2/hi(1,p.muscular)+force)/3);
    int change=force-p.last;
    if(cut!=Fixed&&cut!=NoLearnLoad){
        int trace=sq(lo(960,p.stress))/1024;
        int teach=pos(-bound(phasic-p.flow_ema/32,2048));teach=sq(teach)/1024;
        p.relief=lo(1024,p.relief+trace*teach*(128+h[89]/2)/26600);
    }
    p.stress=hi(force,p.stress*(218+h[92]/9)/256);
    p.last=force;
    int rise=lo(150,pos(change));
    p.approach=hi(dv,p.approach*(165+g.x[93]/7)/200);
    int sensed=force+rise*(155+h[85]/5)/64+lo(80,p.approach)*force/512;
    int drive=lo(1100,cut==NoPrediction?force:sensed);
    int half=1060+h[86]/5-p.relief*(518+h[87]/4)/1024;
    int q=lo(1550,sq(drive)*256/hi(1,sq(half)));q=lo(3072,sq(q)/256);
    int inhibit=65536*1024/(65536+sq(q));
    V v=thrust(raw);
    // Reciprocal inhibition scales the pushing part of the command. A
    // withdrawal command on the same axis remains available immediately.
    int normal=pos(-dot(v,f.load))/hi(1,norm(f.load));
    int resist=lo(1024,normal*4096/hi(1,norm(v)));
    v=scale(v,1024-(1024-inhibit)*resist/1024,1024);
    return limit(v,416);
}
HD V contract(Pool& p,const DNA& g,const Sense& f,Motor raw,int phasic,int cut){
    V v=impulse(p,g,f,raw,phasic,cut);
    // Independent release events in antagonistic motor units.
    V scatter{};
    for(int j=0;j<p.muscular;j++){
        U b=mix(p.noise+10931u*j);
        scatter=scatter+V{int((b>>16)%255)-127,int((b&65535)%255)-127};
    }
    // Brief temporal correlation of vesicle packets changes the
    // direction of effective force, not the lifetime force ceiling.
    p.muscle_flicker=scale(p.muscle_flicker+scale(scatter,256,hi(1,p.muscular)),1,2);
    v=limit(v+scale(p.muscle_flicker,norm(v),256*26),416);
    int local[2]={-f.flow.x/2,-f.flow.y/2};
    int stretch[2]={bound(f.spindle.x*1024/416,1024),bound(f.spindle.y*1024/416,1024)};
    Motor gated{}; gated.lane[v.x>=0?0:2]=ab(v.x);gated.lane[v.y>=0?1:3]=ab(v.y);
    int cmd[2];
    discharge(p,g,2,2,local,stretch,gated,phasic,cut,cmd);
    return limit(scale({cmd[0],cmd[1]},416,1024),416);
}
}
