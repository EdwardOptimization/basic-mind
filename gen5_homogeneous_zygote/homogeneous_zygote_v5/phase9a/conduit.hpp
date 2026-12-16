#pragma once
#include "world2d.hpp"
namespace tide {
// Sensory and motor roots are independent signed bases. The sensory root
// acts on every physical vector, including muscle reafference and light.
// No transform or latency reaches a synapse as a number or token.
struct Cable {
    Sense signals[4];V commands[4];
    int ds,da,head,eye,hand;
};
HD V transform(V a,int q){
    int x=(q&4)?a.y:a.x,y=(q&4)?a.x:a.y;
    return {(q&1)?-x:x,(q&2)?-y:y};
}
HD void wire(Cable& c, U seed,int mode){
    c=Cable{};
    c.ds=mode<2?0:1+mix(seed+35u)%3;
    c.da=mode<2?0:1+mix(seed+75u)%3;
    c.eye=mix(seed+1345u)&7;
    c.hand=mix(seed+723u)&7;
}
HD void regraft(Cable& c,U seed){
    c.eye^=1+mix(seed+124u)%7;
    c.hand^=1+mix(seed+825u)%7;
}
HD void convey(Cable& c,const Sense& f){
    Sense& d=c.signals[c.head];
    int x=(c.eye&4)?2:0;
    if(c.eye&1)x=4-x;
    if(c.eye&2)x=-x;
    int sign=1-2*((c.eye^(c.eye>>1)^(c.eye>>2))&1);
    for(int k=0;k<8;k++){
        for(int j=0;j<D;j++)d.x[j][(x+sign*k+16)&7]=f.x[j][k];
    }
    d.noise=f.noise;d.quantum=f.quantum;
    d.load=transform(f.load,c.eye); d.flow=transform(f.flow,c.eye);
    d.spindle=transform(f.spindle,c.eye);
}
HD const Sense& readout(const Cable& c){return c.signals[(4+c.head-c.ds)&3];}
HD V transmit(Cable& c,V push){
    c.commands[c.head]=transform(push,c.hand);
    V out=c.commands[(4+c.head-c.da)&3];
    c.head=(c.head+1)&3;
    return out;
}
}
