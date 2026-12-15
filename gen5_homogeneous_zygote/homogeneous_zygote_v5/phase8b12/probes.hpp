#pragma once
#include "world2d.hpp"
namespace tide {
enum Probes {Idle,Mono,Shallow,Learn,LightOnly,ShortMemory,Bandit,SingleCone};
// Resolve a desired force on the two nearest physical muscles. Both the
// genome and all reference policies pass through the same quantized thrust().
HD Motor muscles(V v){
    v=limit(v,1024);Motor z{};
    z.lane[v.x>=0?0:2]=ab(v.x);z.lane[v.y>=0?1:3]=ab(v.y);
    return z;
}
// Probe-only filter. The caller supplies the privileged peak index;
// only this one band, antennae and damping reach the single-cone policy.
inline Sense one_cone(const Sense& f,int peak){
    Sense q{};
    for(int i=0;i<K;i++){
        q.x[0][i]=f.x[peak][i]*19/11;
        q.x[4][i]=f.x[4][i];q.x[5][i]=f.x[5][i];
    }
    return q;
}
struct Probe {
    int pref[3],prior,hold; U jitter;
    Motor act(const Sense& f,int de,int kind,int scan=-1){
        if(kind==Idle)return {};
        bool grey=kind==Mono || kind==LightOnly||kind==SingleCone;
        V w{},v{},c{},sum{},axis{},pale{};
        for(int i=0;i<K;i++){
            V dir=unit(i);
            c=c+scale(dir,f.x[3][i],4096);
            w=w+scale(dir,f.x[4][i],1024);
            v=v-scale(dir,f.x[5][i],16384);

            int light=lo(f.x[0][i],lo(f.x[1][i],f.x[2][i]));
            int bright=hi(f.x[0][i],hi(f.x[1][i],f.x[2][i]));
            light=light*light/hi(bright,1);
            pale=pale+scale(dir,light,1024);
        }
        if(kind==Shallow){
            int rate=56;
            V want=norm(pale)>=3?scale(pale,rate,norm(pale)):scale(v,rate,hi(norm(v),1));
            if(norm(v)<5)want=want+scale(unit(roll(jitter)&15),rate,256);
            want=want+scale(w,1,26);
            return muscles(limit(scale(want-v,7,1),304));
        }
        int best=-1,idx=0;
        if(!grey && prior){
            if(de< -260)pref[prior-1]=hi(-4,pref[prior-1]-2);
            if(de>160)pref[prior-1]=lo(6,pref[prior-1]+3);
        }
        prior=0;
        V drift{};
        for(int j=0;j<3;j++){
            V a{};
            for(int i=0;i<K;i++){
                int v=f.x[j][i];
                if(!grey)v=pos((19*v-4*(f.x[0][i]+f.x[1][i]+f.x[2][i]))/7);
                a=a+scale(unit(i),v,1024);
            }
            sum=sum+a;
            if(pref[j]<0){drift=drift-a;continue;}
            int score=norm(a)*(2+pref[j]);
            if(score>best){best=score;axis=a;idx=j;}
        }
        if(grey)axis=sum;
        if(kind==ShortMemory && norm(sum)<390)for(int& x:pref)x=0;
        int d=norm(axis);
        if(d>175)prior=idx+1;
        int speed=d>530?24:(d>340?42:90);
        if(!grey)speed=d>360?18:(d>255?40:92);
        if(scan>=0){
            int threshold=240+scan*72;
            int approach=176+32*(scan%4);
            V desired=scale(axis,56,hi(1,d))+scale(w,1,13);
            V pursuit=limit(scale(desired-v,14,1),approach);
            if(d>=threshold)return muscles(scale(axis,280,hi(1,d)));
            if(d>=239)return muscles(limit(scale(axis,153,d)+scale(v,-2,1),166));
            return muscles(pursuit);
        }
        V want=scale(axis,speed,hi(d,1))+scale(w,1,13);
        if(d<100 && best<0)want=scale(w,1,14);
        if(norm(drift)>600 && d<500)want=want+scale(drift,1,10);
        if(norm(v)<5&&d<(grey?256:320))want=want+scale(unit(roll(jitter)&15),40,256);
        if(kind==Mono)want=want+scale(c,20,hi(210,norm(c)));
        V steer=limit(scale(want-v,21,1),1024);
        if(d>425 || (!grey && d>300)){
            if((grey || pref[idx]>0) && norm(v)<11 && d>(grey?690:300)){
                hold++;return muscles(limit(scale(axis,grey?265:386,d),grey?265:386));
            }
            return muscles(limit(steer,!grey&&!pref[idx]?180:426));
        }
        return muscles(steer);
    }
};
}
