// No state is written to the tissue by the observer. A probe is evaluated
// against a frozen membrane snapshot and not used in the next update.
#include "health.hpp"
#include <omp.h>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdio>
using namespace tide;
struct Trial{int seed,mode,cap,cut,env,old;DNA gene;};
static_assert(sizeof(Trial)==104);
enum Field{seed,level,cap,cut,env,old,R,final_e,alive,ticks,cells,edges,hidden,peak,terminal_n,divs,deaths,term_degree,motor,rent,hurt,hits,income,loss,absorbed,max_force,stable,latency,early,late,interact,early_rent,late_rent,first_r,first_g,until_zero,vol_resid,chemical1,chemical2,chemical3,chemical4,chemical5,chemical6,draw1,draw2,draw3,draw4,draw5,draw6,ports,reach,hidden_active,slow,fast,components,back,conduct,trace,iback,iconduct,itrace,corr_changes,observed,raw_seen,bodyhash,brainhash,waterhash,open_motion,initial_rate,terminal_rate,ds,da,opposite,visits,late_visits,epE,blockN=epE+8,blockE=blockN+8,startV=blockE+24,endV,netV,pool0,stock0=pool0+6,poolEnd=stock0+6,storeEnd=poolEnd+6,ventOut=storeEnd+6,drainOut=ventOut+6,signs=drainOut+6,store96=signs+6,positive96=store96+48,posInV=positive96+8,clearInV,c0Ticks,c0PosQTicks,thrust_ticks,peak_mount,peak_reach,end_mount,end_reach,x0,spawn_y,mass0,drag0,eye0,limb0,key0,accel_ticks,columns};
static_assert(columns==233 && T==8*96 && sizeof(L)==8);
static_assert(back==55 && conduct==56 && iback==58 && iconduct==59 && posInV==216);
static inline void inlet_sample(const Lagoon& s,L* z){
    int sources=0;
    for(int j=0;j<s.nodes;j++){
        const Basin& b=s.b[j];
        int phi=b.freq*s.clock+b.phase;
#if WORLD_ID == 18
        if(b.kind!=1)continue;
        int head=17600+(b.freq?period(phi,11000)+period(2*phi+91,2000):0);
        int c=b.freq?pos(period(phi+44,12000)-3600)*2:5900;
#elif WORLD_ID == 19
        if(b.kind!=2)continue;
        int amp=b.freq?period(phi,9800)+period(2*phi+91,2000):0;
        int head=16200+amp;
        int c=0;
#else
#error W18 or W19 required
#endif
        ++sources;
        int q=hi(-b.water/6,(head-b.water-b.bed)/8);
        if(q>0)z[posInV]+=q;
        if(c==0){
            ++z[c0Ticks];
            if(q>0){++z[c0PosQTicks];z[clearInV]+=q;}
        }
    }
#if WORLD_ID == 18
    assert(sources==6);
#else
    assert(sources==4);
#endif
}

struct Output{L a[columns];};
static inline void mark(L& h,U v){h=L((uint64_t(h)*0x100000001b3ull^v)&0x7fffffffffffffffull);}
static inline void sample(const Pool& p,L* z,int treatment){
    bool mute=treatment==Isolate||treatment==Silent;
    for(int i=0;i<p.n;i++){
        const auto& c=p.z[i];
        if(!c.na&&!c.no){
            int active=0;
            for(int h=0;h<4;h++){
                z[components]++;z[slow]+=c.alpha[h]<=7;z[fast]+=c.alpha[h]>=150;
                active|=c.s[h]|c.ac[h];
            }
            z[hidden_active]+=!!active;
        }
        int parts[FAN][4]={},A[4]={},B[4]={},n=0;
        for(int j=0;j<c.degree;j++){
            const auto& e=c.in[j];auto& b=p.z[e.src];
            if(treatment==Isolate||(treatment==Silent&&!b.na&&!b.no))continue;
            int f=1;
#if !LEGACY
            int q=0;for(auto w:e.weight)q+=ab(w);f=resistance(q/4);
#endif
            for(int k=0;k<4;k++)for(int h=0;h<4;h++)
                parts[j][k]+=f*e.weight[4*k+h]*b.s[h];
            if(b.na){
                for(int k=0;k<4;k++)A[k]+=parts[j][k];
            }else{
                ++n;
                for(int k=0;k<4;k++)B[k]+=parts[j][k];
            }
        }
        for(int j=0;j<c.degree;j++){
            auto& e=c.in[j];auto& b=p.z[e.src];
            if(b.na||b.no)continue;
            int effective=0,elig=0,signal=0;
            for(int k=0;k<4;k++){
                signal|=parts[j][k];
                if(!mute && n>0){
                    int with_j=A[k]+B[k]/n+c.charge[k];
                    int without_j=A[k]+(B[k]-parts[j][k])/n+c.charge[k];
                    effective|=(with_j/256-without_j/256);
                }
            }
            for(auto v:e.elig)elig|=v;
            if(c.na||c.no){
                z[back]++;z[raw_seen]+=!!signal;z[conduct]+=!mute&&effective;z[trace]+=!mute&&elig;
            }else {z[iback]++;z[iconduct]+=!mute&&effective;z[itrace]+=!mute&&elig;}
        }
    }
}
struct Snapshot{I w[CAP][FAN][16],src[CAP][FAN],degree[CAP];int n;};
inline void take(const Pool& p,Snapshot& d){
    d.n=p.n;for(int i=0;i<p.n;i++){
        const auto& c=p.z[i];d.degree[i]=c.degree;
        for(int j=0;j<c.degree;j++){d.src[i][j]=c.in[j].src;memcpy(d.w[i][j],c.in[j].weight,32);}
    }
}
inline void changes(const Pool& p,const Snapshot& d,L* z){
    for(int i=0;i<lo(d.n,p.n);i++)for(int j=0;j<lo(d.degree[i],p.z[i].degree);j++){
        auto& e=p.z[i].in[j];if(e.src!=d.src[i][j])continue;
        z[observed]+=16;
        for(int h=0;h<16;h++)z[corr_changes]+=e.weight[h]!=d.w[i][j][h];
    }
}
inline void connected(const Pool& p,L* z,int intervention){
    bool used[CAP]={};int stack[CAP],n=0;
    for(int i=0;i<p.n;i++)if(p.z[i].no){stack[n++]=i;used[i]=true;}
    if(intervention==Isolate||intervention==Silent)return;
    for(int l=0;l<n;l++){
        auto& a=p.z[stack[l]];
        for(int j=0;j<a.degree;j++){
            int v=a.in[j].src;if(used[v])continue;
            used[v]=true;stack[n++]=v;z[reach]+=!p.z[v].na&&!p.z[v].no;
        }
    }
}
