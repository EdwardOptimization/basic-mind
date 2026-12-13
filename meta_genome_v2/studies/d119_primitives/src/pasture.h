#pragma once
#include "energy.h"
namespace v2 {
// Single-contact training only. One decision, one immediate consequence.
// A move may change the next touch surface, never a later food entitlement.
struct Pasture{
    Setting w; int loc,phase; U faults;
    V2 void open(const Setting& z){
        w=z;loc=int(roll(w.key,0,301)%w.count);phase=0;faults=broken(w.key,w.damage,0);
    }
    V2 Contact sense(int t,int){
        int p=w.kind<=1?0:w.stable?int(w.stable)-1:int((t+int(w.pad))/80)%2;
        if(phase!=p&&w.kind==3)faults=broken(w.key,w.damage,p);
        phase=p;
        if(w.kind<4)loc=int(roll(w.key,t,302)%w.count);
        int l=loc%4,r=loc/4;
        return tactile(w,t,l,r,faults);
    }
    V2 Result touch(int t,int m,int){
        int first=int(roll(w.key,loc,303)%5);
        int k=int(roll(w.key,loc,304)%4);
        int i=(first+1+k)%5;
        int s=(k+1+int(roll(w.key,loc,305)%3))%4;
        int goal=1+(phase?(first+1+s)%5:i);
        int amount=phase?14:24;
        int y=0;
        if(!m)y=0;
        else if(w.kind==0)y=m==goal?18:1;
        else if(m==goal)y=amount;
        else if(m==first+1)y=w.kind==5&&(roll(w.key,loc,309)%4==0)?-96:-48;
        else y=w.kind>=4?0:1;
        if(w.kind==5&&y>0&&roll(w.key,t,308)%7==0)y=0;
        if(w.kind>=4){
            int jump=1+int(roll(w.key,loc,306)%w.count);
            int next=(loc+jump*m)%w.count;
            if(!m||roll(w.key,t,307)%8==0)next=int(roll(w.key,t,310)%w.count);
            loc=next;
        }
        return {y,1};
    }
};
template<bool TRACE>
V2 void develop(const Gene& g,const Setting& w,int length,int cut,int branch,Stats& score,Event* tape){
    Brain animal{};Pasture field;field.open(w);
    run<TRACE>(g,animal,field,length,cut,branch,score,tape);
}
}
