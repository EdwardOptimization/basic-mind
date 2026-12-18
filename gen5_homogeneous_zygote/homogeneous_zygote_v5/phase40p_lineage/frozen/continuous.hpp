#pragma once
#include "match.hpp"
namespace line40 {
using namespace tide;
constexpr int MAX_SLOTS=512;
struct Core {
    Basin b[NV];
    int n,nodes,pitch,res,clock,shift,season,phase1,phase2,rich,side;
    int species,env,umax,km,quantum;
    U photons;
    int eps[S]; L boundaryV,boundaryM[S],extracted[S];
    int water0,pool0[S],stock0[S]; L ventOut[S],drainOut[S],recharged[S],recharge_overflow[S];
    int recharge;
};
struct World : Core {
    Animal a[MAX_SLOTS];
    int stable[MAX_SLOTS];
};
inline void import_water(Core& s,const Lagoon& a,int recharge){
    static_assert(sizeof(s.b)==sizeof(a.b));
    std::memcpy(s.b,a.b,sizeof(s.b));
    s.recharge=recharge;
    s.n=a.n;
    s.nodes=a.nodes;
    s.pitch=a.pitch;
    s.res=a.res;
    s.clock=a.clock;
    s.shift=a.shift;
    s.season=a.season;
    s.phase1=a.phase1;
    s.phase2=a.phase2;
    s.rich=a.rich;
    s.side=a.side;
    s.species=a.species;
    s.env=a.env;
    s.umax=a.umax;
    s.km=a.km;
    s.quantum=a.quantum;
    s.photons=a.photons;
    s.boundaryV=a.boundaryV;
    s.water0=a.water0;
    for(int k=0;k<S;++k){
        s.eps[k]=a.eps[k]; s.pool0[k]=a.pool0[k]; s.stock0[k]=a.stock0[k];
        s.boundaryM[k]=a.boundaryM[k]; s.extracted[k]=a.extracted[k];
        s.ventOut[k]=a.ventOut[k]; s.drainOut[k]=a.drainOut[k];
    }
}
HD int boxof(const World& s,V p){return p.y/s.pitch*NX+p.x/s.pitch;}
HD V centre(const World& s,int j){return {(j%NX)*s.pitch+s.pitch/2,(j/NX)*s.pitch+s.pitch/2};}
HD int pore(const World& s,int j,int k){
    if(k==0)return s.b[j].rx;
    if(k==1)return s.b[j].ry;
    if(k==2)return j%NX?s.b[j-1].rx:0;
    return j>=NX?s.b[j-NX].ry:0;
}
HD void ledger13_cont(World& s,bool initial){
    L water=0, pool[S]={}, reserve[S]={};
    for(int i=0;i<s.nodes;i++){
        const Basin& b=s.b[i];
        assert(b.water>0 && b.store>=0);
        water+=b.water;
        if(b.kind==1)reserve[b.band]+=b.store;
        for(int k=0;k<S;k++){
            assert(b.m[k]>=0);
            pool[k]+=b.m[k];
        }
    }
    if(initial)s.water0=int(water);
    assert(water==L(s.water0)+s.boundaryV);
    for(int k=0;k<S;k++){
        if(initial){s.pool0[k]=int(pool[k]);s.stock0[k]=int(reserve[k]);}
        L out=L(s.ventOut[k])+s.drainOut[k];
        assert(out>=0 && s.extracted[k]>=0);
        assert(pool[k]+reserve[k]+out+s.extracted[k]==L(s.pool0[k])+s.stock0[k]+s.recharged[k]);
        assert(L(s.stock0[k])+s.recharged[k]-reserve[k]-out==s.boundaryM[k]);
        assert(s.recharged[k]+s.recharge_overflow[k]==L(s.recharge)*s.clock);
    }
}

HD void occlude_cont(World& s,V p){
    int j=boxof(s,p),half=s.pitch/2;
    V d=p-centre(s,j);
    for(int k=0;k<4;k++){
        if(!pore(s,j,k))continue;
        int a=dot(d,cardinal(k))/256,h=ab(dot(d,cardinal((k+1)&3))/256);
        int blocked=pos(a-half+2*RAD)*pos(2*RAD-h)/(2*RAD);
        Basin& b=s.b[k<2?j:j+delta(k)];if(k&1)b.oy+=blocked;else b.ox+=blocked;
    }
}
HD void coast_cont(World& s,Basin& b){
    int head=0,c=0;
    int phi=b.freq*s.clock+b.phase;
    int amp=b.freq?period(phi,9800)+period(2*phi+91,2000):0;
    if(b.kind<=2){
        if(b.kind==1){
            if(b.freq){
                int slot=(b.band/2)+3*(b.band&1);
                int tq=(4*s.clock+(s.water0&1023)+1024-(slot*1024)/6)&1023;
                if(tq<144){
                    head=35000+period(phi,3000);
                    c=tq*(144-tq)*7/2;
                }else{
                    head=11000+period(phi,1500);
                    c=0;
                }
            }else{
                head=17600;
                c=5900;
            }
        }else{
            head=7000+amp;
        }
    }else{
        int rise=period(3*s.clock+s.phase1,2950)+period(7*s.clock+s.phase2,1370);
        head=b.kind<=4?37768+rise*2:(b.kind==5?31100+rise/2:6300-rise/2);
        if(b.kind<=4){
            int sign=2*(b.kind-3)-1,h=3*s.clock+s.shift+(sign==s.side?0:512);
            int lens=pos(period(h,900)+period(5*s.clock+s.season*4,260)-370);
            c=6+int(L(lens)*lens*s.rich/(sign==s.side?400000:8000000));
        }
    }
    if(b.kind==1){
        assert(0<=b.store && b.store<=2100000);
        int inflow=lo(s.recharge,2100000-b.store);
        b.store+=inflow;
        s.recharged[b.band]+=inflow;
        s.recharge_overflow[b.band]+=s.recharge-inflow;
    }
    int q=hi(-b.water/6,(head-b.water-b.bed)/8);
    b.dv+=q;s.boundaryV+=q;
    for(int k=0;k<s.species;k++){
        int f=hi(-b.m[k]/6,q*(q>0?(k==b.band?c:0):int(b.c[k]))/1024);
        if(f>0){
            assert(q>0 && b.kind==1 && k==b.band);
            // Finite stock with progressively slower release at low stock.
            f=lo(b.store,int(L(f)*b.store/(b.store+524288)));
            b.store-=f;
        }else if(f<0){
            assert(q<0 && (b.kind==1 || b.kind==2));
            if(b.kind==1)s.ventOut[k]-=f;
            else s.drainOut[k]-=f;
        }
        b.dm[k]+=f;s.boundaryM[k]+=f;
    }
}
HD void tide_step_cont(World& s,bool open=true){
    for(int j=0;j<s.nodes;j++){
        Basin& b=s.b[j];b.dv=0;b.ox=b.oy=0;b.flux={};
        for(int k=0;k<s.species;k++)b.dm[k]=0;
    }
    for(int i=0;i<s.n;i++)if(s.a[i].e)occlude_cont(s,s.a[i].p);
    for(int j=0;j<s.nodes;j++){
        Basin& b=s.b[j];
        if(b.rx)transfer(b,s.b[j+1],b.rx-b.ox,0,s.res,s.species);
        if(b.ry)transfer(b,s.b[j+7],b.ry-b.oy,1,s.res,s.species);
        if(open&&b.kind)coast_cont(s,b);
    }
    for(int j=0;j<s.nodes;j++){
        Basin& b=s.b[j];b.water+=b.dv;
        for(int k=0;k<s.species;k++){b.m[k]+=b.dm[k];b.c[k]=density(b.m[k],b.water);}
    }
    s.clock++;s.photons+=0x9e3779b9U;
}
HD void see_cont(const World& s,int id,Patch&,Sense& f){
    f={};f.noise=mix(s.photons+U(s.stable[id])*0x723a91u);f.quantum=s.quantum;
    const Animal& a=s.a[id];int j=boxof(s,a.p),half=s.pitch/2;
    const Basin& b=s.b[j];V loc=a.p-centre(s,j),water=velocity(b);
    for(int k=0;k<4;k++){
        V e=cardinal(k);int w=pore(s,j,k),along=dot(loc,e)/256;
        int lateral=ab(dot(loc,cardinal((k+1)&3)))/256;
        int gap=pos(w-lateral),vis=lo(256,gap*256/half);
        int jj=gap?j+delta(k):j;
        int scatter=0;
        for(int i=0;i<S;i++){
            int m=i%3;
            int local=lo(32000,int(b.c[2*m])+b.c[2*m+1]),adj=lo(32000,int(s.b[jj].c[2*m])+s.b[jj].c[2*m+1]);
            int w_open=(vis*lo(256,pos(128+along*128/s.pitch)))/256;
            int flux=(local*(256-w_open)+adj*w_open)/256;
            int light=lo(1450,flux/6);
            f.x[i][2*k]=light;scatter+=light;
        }
        for(int i=0;i<S;i++)f.x[i][2*k]=(10*f.x[i][2*k]+scatter/2)/16;
        f.x[8][2*k]=bound(-dot(a.v-water,e)/40,1536);
        f.x[9][2*k]=bound(dot(a.force,e)/12-pos(along)*(256-vis)/256,1536);
    }
    for(int i=0;i<D;i++)for(int k=1;k<8;k+=2)f.x[i][k]=(f.x[i][k-1]+f.x[i][(k+1)&7])/2;
}
// Simultaneous normal impulses at corners. The two face contributions commute.
HD void confine_cont(const World& s,Animal& a,int j){
    V d=a.p-centre(s,j),v=a.v;int half=s.pitch/2;
    for(int k=0;k<4;k++){
        V e=cardinal(k);int dist=half-dot(d,e)/256;
        if(dist>=RAD)continue;
        int gap=pore(s,j,k)-ab(dot(d,cardinal((k+1)&3))/256);
        if(gap>=RAD)continue;
        int J=pos(dot(v,e)/256)*320/256;V dv=scale(e,-J,256);
        a.p=a.p-scale(e,RAD-dist+1,256);a.v=a.v+dv;a.force=a.force+dv;
        impact(a,J);
    }
}
HD void uptake_cont(World& s,const int* slot,L* deficit){
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[slot[i]];if(!a.e)continue;
        int j=boxof(s,a.p),count=0;
        if(a.contacts)continue;
        for(int l=i;l<s.n;l++)count+=s.a[slot[l]].e&&boxof(s,s.a[slot[l]].p)==j;
        Basin& b=s.b[j];int total=0,gain=0,cost=0,mass=0;
        for(int k=0;k<s.species;k++)total+=b.c[k];
        for(int k=0;k<s.species;k++){
            int take=lo(b.m[k]/count,s.umax*b.c[k]/(s.km+total));
            b.m[k]-=take*count;s.extracted[k]+=take*count;mass+=take;
            gain+=take*pos(s.eps[k]);cost+=take*pos(-s.eps[k]);
            b.c[k]=density(b.m[k],b.water);
        }
        for(int l=i;l<s.n;l++)if(s.a[slot[l]].e&&boxof(s,s.a[slot[l]].p)==j){
            Animal& z=s.a[slot[l]];deficit[slot[l]]+=pos(cost-gain-z.e);z.e=pos(z.e+gain-cost);z.income+=gain;z.loss+=cost;z.absorbed+=mass;
        }
        for(int l=i+1;l<s.n;l++)if(boxof(s,s.a[slot[l]].p)==j)s.a[slot[l]].contacts=1;
    }
}
}
