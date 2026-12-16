#pragma once
#include "world2d.hpp"
namespace tide {
enum Probes {Idle,Mono,Shallow,Learn,LightOnly,SingleCone};
inline Motor muscles(V v){
    v=limit(v,1024); Motor z{};
    z.lane[v.x>=0?0:2]=ab(v.x);z.lane[v.y>=0?1:3]=ab(v.y);
    return z;
}
// Reference strategies never see scene geometry. Only the single-band
// challenger is told one profitable peak, then sees no other light.
struct Probe {
    int pref[6],prior,hold,last; U jitter;
    Motor act(const Sense& f,int de,int kind,int peak,int samples=16,int scan=-1){
        if(kind==Idle)return {};
        bool grey=kind!=Learn;
        V w{},v{},c{},sum{},axis{},pale{},read[6]={};
        for(int b=0;b<samples;b++)for(int k=0;k<4;k++){
            int z=b*16/samples;
            V q=cardinal(k);
            V dir=scale(q,8-(z&7),8)+scale(unit(k*4+2),z&7,8);
            int ip=16*k+z;
            w=w+scale(dir,channel(f,7*K+ip,nullptr),256);
            v=v-scale(dir,channel(f,8*K+ip,nullptr),4096);
            if(kind!=SingleCone)c=c+scale(dir,channel(f,6*K+ip,nullptr),1024);
            if(kind==SingleCone){
                read[0]=read[0]+scale(dir,channel(f,peak*K+ip,nullptr)*14/8,256);
            }else{
                int light=0,o[6],mn=4096,mx=0;
                for(int j=0;j<6;j++){
                    o[j]=channel(f,j*K+ip,nullptr);
                    light+=o[j];mn=lo(mn,o[j]);mx=hi(mx,o[j]);
                }
                for(int j=0;j<6;j++){
                    int a=grey?o[j]*14/18:pos((14*o[j]-28*light/18)/6);
                    read[j]=read[j]+scale(dir,a,256);
                }
                pale=pale+scale(dir,mn*mn/hi(mx,1),256);
            }
        }
        w=scale(w,1,samples);v=scale(v,2,samples);c=scale(c,1,samples);
        pale=scale(pale,1,samples);
        if(kind==Shallow){
            V want=norm(pale)>=3?scale(pale,56,norm(pale)):scale(v,56,hi(norm(v),1));
            if(norm(v)<5)want=want+scale(unit(roll(jitter)&15),56,256);
            return muscles(limit(scale(want+scale(w,1,26)-v,7,1),304));
        }
        int best=-1,idx=0;
        if(!grey&&prior){
            if(de< -260)pref[prior-1]=hi(-4,pref[prior-1]-2);
            if(de>160)pref[prior-1]=lo(6,pref[prior-1]+3);
        }
        prior=0;V avoid{};
        for(int j=0;j<6;j++){
            V a=scale(read[j],1,samples);
            sum=sum+a;
            if(pref[j]<0){avoid=avoid-a;continue;}
            int score=norm(a)*(2+pref[j]);
            if(score>best){best=score;axis=a;idx=j;}
        }
        if(grey)axis=sum;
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
        if(d<100&&best<0)want=scale(w,1,14);
        if(norm(avoid)>600&&d<500)want=want+scale(avoid,1,10);
        if(norm(v)<5&&d<(grey?256:320))want=want+scale(unit(roll(jitter)&15),40,256);
        if(kind==Mono)want=want+scale(c,20,hi(210,norm(c)));
        V steer=limit(scale(want-v,21,1),416);
        if(d>425||(!grey&&d>300)){
            if((grey||pref[idx]>0)&&norm(v)<11&&d>(grey?690:300)){
                hold++;return muscles(limit(scale(axis,grey?265:386,d),grey?265:386));
            }
            return muscles(limit(steer,!grey&&!pref[idx]?180:416));
        }
        return muscles(steer);
    }
};
}
namespace tide {
enum ExtraRef{FullPush=6};
inline V instrument(Probe& p,const Sense& f,int de,int kind,int peak,int samples=16,int scan=-1){
    V u=thrust(p.act(f,de,kind==FullPush?Learn:kind,peak,samples,scan));
    if(kind==FullPush)return scale(u,416,hi(1,norm(u)));
    if(kind!=Learn)return u;
    // A deliberately strong laboratory comparator. It knows how to unload
    // under a growing normal reaction. Its coefficients never enter a DNA.
    int stress=norm(f.load),rise=pos(stress-p.last);
    p.last=stress;
    int z=stress+lo(rise,120)*2;
    int q=lo(1700,sq(lo(1300,z))/860);
    int keep=1024*65536/(65536+sq(q));
    return scale(u,keep,1024);
}
}
