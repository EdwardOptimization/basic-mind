// Offline mechanism witness. Read-only observer of the same tick() as selection.
// No material, nutrient, wall or privileged teaching signal. Independent physical
// sensorimotor orientations, chirality, delay, inertia and viscous drag.
#include "match.hpp"
#include <algorithm>
#include <cstdio>
#include <cassert>
#include <omp.h>
using namespace tide;
static int alignment(const Animal& a,const Cell& c){
    int score=0;
    for(int m=0;m<2;m++){
        V obs=rotate(cardinal(m),a.eye);int y[4]={};
        for(int j=0;j<4;j++)for(int h=0;h<4;h++)
            y[j]+=dot(cardinal(c.quad[h]),obs)/256*c.out.weight[4*j+h]/256;
        V mapped=rotate({y[0]-y[2],y[1]-y[3]},a.limb);
        score+=bound(dot(mapped,cardinal(m))*4/hi(1,norm(mapped)),1024);
    }
    return score;
}
constexpr int METRICS=14;
void observe(int seed,int cut,const DNA &d,int* out){
    static thread_local Pool p;
    Scene s{};create(s,{seed,3,seed^0x1956fa,16,1},1);
    auto& a=s.a[0];
    Transit pipe{};germ(p,birthkey(seed^0x1956fa,0));
    int rel=(a.limb+((a.limb&65536)?-a.eye:a.eye))&65535;
    out[0]=seed;out[1]=lo(rel,65536-rel);out[2]=int((a.limb^a.eye)>>16);
    out[3]=a.ds+a.da;out[4]=cut;
    int last=0;
    for(int t=0;t<96;t++){
        Sense f{};f.quantum=s.quanta;f.noise=mix(s.photons+U(t)*0x9e3779b9u);
        for(int j=0;j<8;j++)f.x[8][j]=-dot(a.v,unit(j*2))/40;
        // Externally nutritionally clamped electrophysiology. Subtract the
        // synthesis copy on this rig so c.net remains identically zero.
        int bill=0;
        Motor m=tick(p,d,afferent(pipe,f,a,t),-BASE-last,BIRTH,16,cut,bill);
        last=p.z[0].synthesis;
        for(int j=0;j<p.n;j++)assert(p.z[j].net==0);
        V u=efferent(pipe,thrust(m),a,t);
        a.v=limit(scale(a.v,256-a.drag,256)+scale(u,1,a.mass),114);
        int v=0;for(int j=0;j<p.n;j++)if(p.z[j].no)v+=alignment(a,p.z[j]);
        out[5+t/16]+=v/hi(1,p.muscular);
        out[11]+=norm(u);out[12]=p.n;
        if(t==59)out[13]=v/hi(1,p.muscular);
    }
}
extern "C" int witness(const DNA* d,int n,int* out){
    int arms[]={Intact,Fixed,NoAssoc,Isolate};
    #pragma omp parallel for num_threads(16) schedule(dynamic,8)
    for(int i=0;i<n*4;i++)observe(1888100000+i%n,arms[i/n],*d,out+METRICS*i);
    return 0;
}
