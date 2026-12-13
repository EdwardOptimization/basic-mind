#pragma once
#include "mg2.h"
namespace v2 {
// The contact source and the energy ledger own no learner-readable state.
struct Result{int y,delivered;};
V2 U sample(U seed,int t,int channel,U code,U broken,int rate){
    U f=roll(seed,t,channel),err=0;
    if(rate>0){
        err=f&roll(seed,t,channel+1)&roll(seed,t,channel+2);
        if(rate>=4)err&=roll(seed,t,channel+3);
        if(rate>=5)err&=roll(seed,t,channel+4);
    }
    U mask=(seed%3==0?0u:seed%3==1?0xffffffu:0x555555u);
    U bad=(mask&roll(seed,0,106))|(~mask&roll(seed,t,channel+5));
    return (((code^err)&~broken)|(bad&broken))&0xffffffu;
}
V2 U broken(U seed,int width,int swap){
    U x=(1u<<width)-1u;
    int l=(roll(seed,0,120)+swap*6u)%12;
    int r=(roll(seed,0,121)+swap*6u)%12;
    return (((x<<l)|(x>>(12-l)))&4095)|((((x<<r)|(x>>(12-r)))&4095)<<12);
}
V2 Contact tactile(const Setting& w,int t,int left,int right,U faults){
    U code=(roll(w.key,left,101)&4095u)|((roll(w.key,right,102)&4095u)<<12);
    return {sample(w.key,t,16,code,faults,w.noise),sample(w.key,t,24,code,faults,w.noise),
            sample(w.key,t,32,code,faults,w.noise)};
}
V2 U foldstep(U h,int t,int motor,int y,int fuel,int stage){
    return mix(h+pair16(t,motor)+U(y)*59u+U(fuel)*101u+U(stage)*17u);
}
// No result array is ever given to the learner.
template<bool TRACE,class Animal,class Field>
V2 void run(const Gene& g,Animal& b,Field& world,int length,int cut,int branch,Stats& s,Event* tape){
    b.fuel=START;
    U h=123;
    int death=0;
    for(int t=0;t<length;t++){
        int op=t<branch?0:cut;
        const int start=b.fuel;
        const int parents=b.parents(),active=b.active(),load=b.load();
        int maintain=parents+2*active;
        s.v[TICKS]++;s.v[ACTIVE]+=active;s.v[LOAD]+=load;
        s.v[BASE]+=40;s.v[UPKEEP]+=maintain;
        b.fuel-=40+maintain;
        int after=b.fuel;
        Contact x{};U noise=0;
        Decision d{}; Changes paid{}; Result r{};
        int proposed=0,physical=0,imagined=0;
        if(b.fuel<=0)death=1;
        else{
            x=world.sense(t,op);
            noise=roll(world.w.dice,t,130);
            d=b.act(g,x,noise,op);
            s.v[UPDATE]+=d.signal!=0;s.v[ZERO]+=(d.signal>>27)&1;
            s.v[PREDICT]+=d.valid;s.v[CORRECT]+=d.correct;
            s.v[WAKES]+=d.wake;s.v[BIRTH]+=d.formed;s.v[PARALLEL]+=d.parallel;
            s.v[EVICT]+=d.evicted;s.v[SLEEPS]+=d.slept;s.v[TRANSFER]+=d.transfer;
            s.v[PLANS]+=d.flags&1;s.v[VETO]+=(d.flags>>1)&1;
            imagined=6*(d.flags&1);b.fuel-=imagined;s.v[THINK]+=imagined;
            if(b.fuel<=0)death=2;
            else{
                proposed=d.motor+1;physical=d.motor?80:24;
                s.v[MOTION]+=physical;b.fuel-=physical;
                if(b.fuel<=0)death=3;
                else{
                    s.v[MOVES]++;
                    r=world.touch(t,d.motor,op);
                    b.fuel+=64*r.y;
                    s.v[FOOD]+=64*max2(0,r.y);s.v[INJURY]+=64*max2(0,-r.y);
                    s.v[HITS]+=r.y>=12;s.v[ATTACKS]+=r.y<0;
                    s.v[HEAVY]+=r.y<=-192;
                    s.v[RECEIPTS]+=r.delivered;
                    if(b.fuel<=0)death=4;
                    else if(r.delivered){
                        paid=b.pay(g,r.y,op);
                        s.v[SLEEPS]+=paid.sleep;s.v[RETIRED]+=paid.fold;
                        s.v[DRIFT]+=paid.paid;
                    }
                }
            }
        }
        s.v[HIGH]=max2(s.v[HIGH],b.load());
        s.v[LOW]=max2(s.v[LOW],b.active());
        h=foldstep(h,t,proposed,r.y,b.fuel,death);
        if(TRACE){
            U* p=tape[t].w;
            p[0]=U(t+1);p[1]=x.x;p[2]=x.y;p[3]=x.z;p[4]=noise;
            p[5]=start;p[6]=words(parents,active,maintain,death);p[7]=after;
            p[8]=d.code;p[9]=d.mask;p[10]=words(d.at,d.slot+1,d.age,d.queued);
            p[11]=d.signal;p[12]=words(d.before,d.next,d.motor,d.flags);
            p[13]=d.options;p[14]=pair16(d.gate,d.refuse);p[15]=after-imagined;p[16]=after-imagined-physical;
            p[17]=words(proposed,r.delivered,r.y,r.y>>8);p[18]=b.fuel;
            p[19]=pair16(load,b.load());p[20]=words(d.formed,d.evicted,d.wake,d.slept);
            p[21]=paid.delta[0];p[22]=paid.delta[1];p[23]=words(paid.paid,paid.sleep,paid.fold,d.transfer);
            p[24]=d.route;p[25]=d.parents;p[26]=d.alpha;p[27]=d.signature;
            p[28]=words(d.parallel,d.valid,d.correct,b.active());p[29]=h;
        }
        if(death)break;
    }
    s.v[ENERGY]=b.fuel;s.v[SURPLUS]=max2(0,b.fuel-START);s.v[ALIVE]=b.fuel>0;
    s.v[DEATH]=death;s.v[HASH]=int(h);
    s.v[INVALID]=int(b.fuel!=START-s.v[BASE]-s.v[UPKEEP]-s.v[THINK]-s.v[MOTION]+s.v[FOOD]-s.v[INJURY]||
                     (death==0)!=(b.fuel>0)||(!death&&s.v[MOVES]!=length)||s.v[HIGH]>SPACE||
                     s.v[LOW]>16||b.active()<0);
}
}
