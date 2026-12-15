#pragma once
#include "kernel.hpp"
// Ecological development only. No target physics, task or motor identity crosses this API.
namespace nursery {
using namespace germ;
constexpr int S=9,A=3,WINDOW=24,LIFE=192,E0=49152;
using Animal = Body<S,A>;
struct Record {
    int surplus, steps, fractures, starvation, births, lost, cells, links, ate, taxes, reserve, contacts;
};
ZF int toss(U &r,int n){ r=mix(r+0x846ca68bu);return int(r%U(n));}
ZF int coin(U &r){return 2*toss(r,2)-1;}
struct Wiring {
    int index, sign, bias;
};
ZF void permute(Wiring *bank,int n,U &r){
    for(int k=0;k<n;++k){
        int dest=toss(r,k+1);
        if(k!=dest) bank[k]=bank[dest];
        bank[dest]={k,coin(r),toss(r,193)-96};
    }
}
struct Site {
    int kind, ds, da, lag, ret, fragile, drive, inertia, memory, coupling, hidden, fatigue;
    int trim[A], xy[A], vel[A], raw[S], received[S], lead[A], buffering[4][S], outgoing[4][A];
    Wiring motor[A], sense[S];
    U weather;
    ZF void start(U address,int stage){
        U r=mix(address+0x37bc27u);
        int level=toss(r,100);
        kind=stage==0?0:(stage==1?(level<30?0:1):(level<12?0:(level<36?1:2)));
        da=1+toss(r,kind==0?2:3); ds=2*da+1+toss(r,S-2*da);
        lag=kind==0?toss(r,2):1+toss(r,3);
        ret=kind==0?toss(r,2):1+toss(r,3);
        drive=toss(r,2);
        inertia=5+toss(r,7);
        fragile=(kind==2?99:(kind==1?150:240))+toss(r,75);
        memory=coin(r); hidden=coin(r);
        coupling=kind*(4+toss(r,7));
        fatigue=156+toss(r,74);
        for(int j=0;j<da;++j) trim[j]=toss(r,381)-190;
        permute(motor,da,r); permute(sense,ds,r);
        weather=mix(r+132197u);
    }
    ZF void sense_step(int t){
        int k=t%WINDOW,lap=t/WINDOW;
        if(k==0) {
            for(int j=0;j<da;++j) xy[j]=vel[j]=0;
            if(kind && lap==4) memory=-memory;
        }
        // A brief cue for the persistent regime. Opposed fast currents remain observable.
        for(int j=0;j<da;++j){
            int chirp=dev(mix(weather+U(t/3)*2137u+U(j)*581u));
            int polarity=kind?(((lap+j)%3==1?-1:1)*hidden):hidden;
            int crest=polarity*(800+(kind?chirp/6:chirp/18));
            lead[j]=kind?crest*memory:crest;
            raw[j]=unit(crest-xy[j]); raw[da+j]=unit(vel[j]*5);
        }
        raw[2*da]=(kind && k<3 && lap%4==0)?memory*896:0;
        for(int j=2*da+1;j<ds;++j) raw[j]=unit(xy[(j+1)%da]+dev(mix(weather+57u*j+t))/8);
        for(int j=0;j<ds;++j){
            Wiring w=sense[j];
            buffering[t%4][j]=unit(w.sign*raw[w.index]+w.bias);
            received[j]=k<lag?0:buffering[(t+4-lag)%4][j];
        }
    }
    ZF int move(int t,const int *decision,int &danger,int &arrival,int &touch){
        int last=0, dist=0, cost=0, nv[A], k=t%WINDOW;
        for(int j=0;j<da;++j){
            Wiring w=motor[j];
            outgoing[t%4][j]=unit(decision[w.index]*w.sign+w.bias);
            int effort=(k<ret?0:outgoing[(t+4-ret)%4][j])-trim[j];
            effort-=drive*xy[j]/3;
            int wind=dev(mix(weather+31337u*j+U(t)*15031u))*(kind+1)/40;
            int joint=(vel[(j+1)%da]-vel[j])*coupling/128;
            nv[j]=clip(vel[j]*fatigue/256+(effort+wind)/inertia+joint,-460,460);
            cost+=decision[j]*decision[j]/65536;
        }
        for(int j=0;j<da;++j){
            last+=absq(lead[j]-xy[j]);
            vel[j]=nv[j]; xy[j]+=vel[j];
            if(absq(xy[j])>1140){
                int impact=absq(vel[j])+absq(nv[(j+1)%da])*coupling/64;
                touch=1; danger|=int(impact>fragile);
                xy[j]=clip(xy[j],-1140,1140);
                vel[j]=-vel[j]/3;
                cost+=impact/2;
            }
            dist+=absq(lead[j]-xy[j]);
        }
        int closeness=clip(800-dist/da,0,800);
        arrival=int(dist<260*da);
        // Net resource flux along a concentration gradient and food in the fertile region.
        return 12+(last-dist)*2/da+closeness*closeness/3200-cost-8;
    }
};
struct Contestant {
    Animal animal;
    Site site;
    Record ledger;
    int energy, satiated;
    ZF void start(U address,int stage,U coin_seed){
        site.start(address,stage);
        animal.birth(site.ds,site.da,coin_seed);
        ledger=Record{}; energy=E0;
    }
    ZF int emit(const DNA&g,Cut cut,Work &work,int t,int &net){
        if(!energy) return 0;
        if(t%WINDOW==0) satiated=0;
        site.sense_step(t);
        Bill b=animal.act(g,cut,site.received,work);
        int fee=b.tax(animal.n,animal.edges);
        ledger.taxes+=fee; ledger.births+=b.born; ledger.lost+=b.lost;
        int broken=0, arrived=0,touch=0;
        net=site.move(t,animal.command,broken,arrived,touch)-fee;
        ++ledger.steps; ledger.contacts+=touch;
        if(broken){ledger.fractures=1; energy=0; return 0;}
        int claim=arrived && !satiated; satiated|=arrived; return claim;
    }
    ZF void settle(const DNA &g,Cut cut,Work &work,int net,int pellet){
        if(!energy) return;
        net+=pellet*1728; ledger.ate+=pellet;
        energy+=net;
        if(energy<=0){ledger.starvation=1; energy=0; return;}
        animal.feedback(g,cut,site.received,work,net);
    }
    ZF Record finish(){
        ledger.cells=animal.n; ledger.links=animal.edges;
        ledger.surplus=clip(energy-E0,0,10000000); ledger.reserve=energy;
        return ledger;
    }
};
// A uniform lottery breaks exact same-tick arrivals, never replaces an earlier arrival.
ZF int ticket(int arrived,U address,int t,int seat) {
    return arrived?((int(mix(address+U(t)*234791u+U(seat)*1097u)&0xfffffu)<<2)+seat+1):0;
}
ZF int higher(int a,int b){return a>b?a:b;}
inline void scalar_match(const DNA *pop, int limit, U address, int stage, U start, Record *out){
    Contestant a[4]; Work w[4]; int net[4]={};
    Cut cut=limit?Single:Intact;
    for(int i=0;i<4;++i) a[i].start(address,stage,mix(start+U(i)*4051u));
    int open=1;
    for(int t=0;t<LIFE;++t){
        if(t%WINDOW==0) open=1;
        int value[4],winner=0;
        for(int i=0;i<4;++i){
            int arrived=a[i].emit(pop[i],cut,w[i],t,net[i]);
            value[i]=ticket(arrived,address,t,i); winner=higher(winner,value[i]);
        }
        for(int i=0;i<4;++i){
            int pellet=a[i].site.kind<2?int(value[i]!=0):int(open && winner && value[i]==winner);
            a[i].settle(pop[i],cut,w[i],net[i],pellet);
        }
        if(winner) open=0;
    }
    for(int i=0;i<4;++i) out[i]=a[i].finish();
}
} // namespace nursery
