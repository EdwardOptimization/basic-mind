#pragma once
#include "base.hpp"
namespace tide {
constexpr int RAD=86;
struct Animal {
    V p,v,force;
    int contacts,mass,drag,ds,da,eye,limb;
    int e,flow,income,loss,hits,hurt,motor,rent,aliveTicks,absorbed;
};
struct Patch {};
struct Spec {int seed,mode,salt,cap,ecology;};
HD void spend(Animal& a,int amount){a.e=pos(a.e-amount);}
HD void impact(Animal& a,int impulse){
    int damage=2*sq(pos(impulse-72));
    a.hits+=impulse>0;a.hurt+=damage;spend(a,damage);
}
struct Transit { Sense sensed[3]; V fired[3]; };
// Interpolated circular rotation. 65536 distinct phases per turn.
HD int sine(int phase){
    int q=phase&32767;
    int z=q*(32768-q)/8192;
    return (phase&32768?-1:1)*(z*8192/((163840-z)/8));
}
HD V rotate(V v,int chart){
    if(chart&65536)v.y=-v.y;
    int c=sine(chart+16384),b=sine(chart);
    return {(v.x*c-v.y*b)/16384,(v.x*b+v.y*c)/16384};
}
HD void orient(Sense& f,int chart){
    if(!chart)return;
    int d=chart>>13,w=chart&8191,sign=chart&65536?-1:1;
    for(int b=0;b<D;b++){
        I a[8];for(int j=0;j<8;j++)a[j]=f.x[b][j];
        for(int j=0;j<8;j++){
            int k=(sign*(j-d))&7;
            f.x[b][j]=(a[k]*(8192-w)+a[(k-sign)&7]*w)/8192;
        }
    }
}
HD const Sense& afferent(Transit& t, Sense& f, const Animal& a,int step){
    // chart is the outward anatomical frame. Inward rays use its inverse.
    int inverse=(a.eye&65536)?a.eye:((-a.eye)&65535);
    orient(f,inverse);
    if(!a.ds)return f;
    int slot=step%a.ds;
    Sense before=t.sensed[slot];t.sensed[slot]=f;f=before;
    return f;
}
HD V efferent(Transit& t,V v,const Animal& a,int step){
    v=rotate(v,a.limb);
    if(!a.da)return v;
    int slot=step%a.da;
    V past=t.fired[slot];t.fired[slot]=v;
    return past;
}
}
