// No state is written to the tissue by the observer. A probe is evaluated
// against a frozen membrane snapshot and not used in the next update.
#include "diagnostics.hpp"
#include <omp.h>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdio>
using namespace tide;
struct Trial{int seed,mode,cap,cut,env,old;DNA gene;};
static_assert(sizeof(Trial)==104);
enum Field{seed,level,cap,cut,env,old,R,final_e,alive,ticks,cells,edges,hidden,peak,terminal_n,divs,deaths,term_degree,motor,rent,hurt,hits,income,loss,absorbed,max_force,stable,latency,early,late,interact,early_rent,late_rent,first_r,first_g,until_zero,vol_resid,chemical1,chemical2,chemical3,chemical4,chemical5,chemical6,draw1,draw2,draw3,draw4,draw5,draw6,ports,reach,hidden_active,slow,fast,components,back,conduct,trace,iback,iconduct,itrace,corr_changes,observed,raw_seen,bodyhash,brainhash,waterhash,open_motion,initial_rate,terminal_rate,ds,da,opposite,visits,late_visits,epE,blockN=epE+8,blockE=blockN+8,startV=blockE+24,endV,netV,pool0,stock0=pool0+6,poolEnd=stock0+6,storeEnd=poolEnd+6,ventOut=storeEnd+6,drainOut=ventOut+6,signs=drainOut+6,store96=signs+6,positive96=store96+48,posInV=positive96+8,clearInV,c0Ticks,c0PosQTicks,thrust_ticks,peak_mount,peak_reach,end_mount,end_reach,x0,spawn_y,mass0,drag0,eye0,limb0,key0,accel_ticks,multi_pos_ticks,diag_start,columns=diag_start+sizeof(Diagnostics)/sizeof(L)};
static_assert(diag_start==234 && columns==241 && T==8*96 && sizeof(L)==8);
static_assert(back==55 && conduct==56 && iback==58 && iconduct==59 && posInV==216);
struct Window {
    L pos_q_ticks,clear_q_ticks,c0_ticks,pos_in,clear_in,multi,steps,rent,positive,negative,absorbed;
    L pool_end,vent_end,drain_end,store_end,over16_ticks,internal_cell_ticks;
    L vent_negative,vent_neg_q_ticks,drain_in,drain_negative,drain_pos_q_ticks,drain_neg_q_ticks,water_end;
};
struct Output{L a[columns];};
#include "continuous.hpp"
// Reading the unmodified heads is exact here. transfer() changes dv/dm, not b.water.
static inline int inlet_sample(const Lagoon& s,L* z,Window& win,Window& cycle,WaterTick* raw){
    int sources=0,drains=0,net=0;
    for(int j=0;j<s.nodes;j++){
        const Basin& b=s.b[j];if(!b.kind)continue;
        int phi=b.freq*s.clock+b.phase;
        int head=0,c=0;
        if(b.kind==1){
            assert(b.freq>=3&&b.freq<=9);
#if WORLD_ID == 18
            head=17600+period(phi,11000)+period(2*phi+91,2000);
            c=pos(period(phi+44,12000)-3600)*2;
#elif WORLD_ID == 34
            int shift=(b.band%2*3+b.band/2)*1024/6;
            int qphase=(s.water0+4*s.clock-shift)&1023;
            head=qphase<144?35000+period(phi,3000):11000+period(phi,1500);
            c=qphase<144?qphase*(144-qphase)*7/2:0;
#else
#error Invalid world
#endif
            if(raw)raw->pre_water[b.band]=b.water;
            ++sources;
        }else{
            assert(b.kind==2&&drains<4);
            if(raw)raw->pre_water[6+drains]=b.water;
            ++drains;head=7000+(b.freq?period(phi,9800)+period(2*phi+91,2000):0);
        }
        int q=hi(-b.water/6,(head-b.water-b.bed)/8);
        net+=q;
        if(b.kind==1){
            z[posInV]+=pos(q);z[c0Ticks]+=c==0;z[c0PosQTicks]+=!c&&q>0;
            if(!c)z[clearInV]+=pos(q);
        }
        for(Window* w:{&win,&cycle}){
            if(b.kind==1){
                w->pos_q_ticks+=q>0;w->clear_q_ticks+=!c&&q>0;w->c0_ticks+=!c;
                w->pos_in+=pos(q);w->clear_in+=!c?pos(q):0;
                w->vent_negative+=pos(-q);w->vent_neg_q_ticks+=q<0;
            }else{
                w->drain_in+=pos(q);w->drain_negative+=pos(-q);
                w->drain_pos_q_ticks+=q>0;w->drain_neg_q_ticks+=q<0;
            }
        }
    }
    assert(sources==6&&drains==4);
    return net;
}
static inline void stocks(const Lagoon& s,Window& w){
    for(const Basin& b:s.b){
        w.store_end+=b.store;w.water_end+=b.water;
        for(int k=0;k<S;k++)w.pool_end+=b.m[k];
    }
    L initial=0;
    for(int k=0;k<S;k++){
        w.vent_end+=s.ventOut[k];w.drain_end+=s.drainOut[k];initial+=s.pool0[k]+s.stock0[k];
    }
    assert(w.water_end==s.water0+s.boundaryV);
    assert(initial==w.pool_end+w.vent_end+w.drain_end+w.store_end+s.a[0].absorbed);
}
static inline void mark(L& h,U v){h=L((uint64_t(h)*0x100000001b3ull^v)&0x7fffffffffffffffull);}
static inline void sample(const Pool& p,const DNA& gene,L* z,int treatment){
    const int rec_num=32;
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
        int parts[FAN][4]={},total_in[4]={},active_deg=0,conduct_sum=0;
        for(int j=0;j<c.degree;j++){
            const auto& e=c.in[j];const auto& b=p.z[e.src];
            if(treatment==Isolate||(treatment==Silent&&!b.na&&!b.no))continue;
            int conduct=0;for(auto v:e.weight)conduct+=ab(v);conduct/=4;conduct_sum+=conduct;++active_deg;
            for(int k=0;k<4;k++){
                for(int h=0;h<4;h++)parts[j][k]+=e.weight[4*k+h]*b.s[h];
                total_in[k]+=parts[j][k];
            }
        }
        for(int j=0;j<c.degree;j++){
            auto& e=c.in[j];auto& b=p.z[e.src];
            if(b.na||b.no)continue;
            int effective=0,elig=0,signal=0;
            for(int k=0;k<4;k++){
                signal|=parts[j][k];
                if(!mute&&active_deg>0){
                    int with_j=int(L(total_in[k])*rec_num/(48+conduct_sum))+c.charge[k];
                    int without_j=int(L(total_in[k]-parts[j][k])*rec_num/(48+conduct_sum))+c.charge[k];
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
void play(const Trial& task,Output& o,Window* windows,Window* cycles,Tape* tape,Continuous* cf){
    assert((tape!=nullptr)==(cf!=nullptr)&&(task.cut==Intact)==(cf!=nullptr));
    static thread_local auto buffers=std::make_unique<Forks>();
    static thread_local auto priv=std::make_unique<Pool>();
    Pool& p=*priv;
    static thread_local Snapshot snap;
    Lagoon s{};const int salt=task.seed^0x54dbdc4;
    flood(s,{task.seed,task.mode,salt,task.cap,task.env},1);
    Budget start=inventory(s);auto& a=s.a[0];
    std::memset(&p,0,sizeof p);
    germ(p,birthkey(salt,0));Transit pipe{};Patch scratch{};
    if(cf){
        tape->birth_basin=boxof(s,a.p);
        buffers->minus.clone(p,s,pipe);
        buffers->minus.segment(task,0,256,s.eps,-1);
    }
    int initial=BIRTH,streak=0,early_e=BIRTH,previous_income=0;
    L* z=o.a;z[seed]=task.seed;z[level]=task.mode;z[cap]=task.cap;z[cut]=task.cut;z[old]=LEGACY;z[env]=task.env;
    z[ds]=a.ds;z[da]=a.da;z[opposite]=(a.eye^a.limb)>>16;
    z[x0]=a.p.x;z[spawn_y]=a.p.y;z[mass0]=a.mass;z[drag0]=a.drag;
    z[eye0]=a.eye;z[limb0]=a.limb;z[key0]=birthkey(salt,0);
    z[peak]=p.n;wiring_health(p,z[peak_mount],z[peak_reach]);
    Diagnostics stats{};
    U seen=0;int last_pool=boxof(s,a.p);
    for(int t=0;t<T;t++){
        V u{};int bill=0;
        if(t==256&&cf)forks_at_256(task,p,s,pipe,*buffers,*cf);
        Window& win=windows[t/96];Window& cycle=cycles[t/256];
        auto* wet=tape?&tape->tide[t]:nullptr;
        auto* life=tape?&tape->life[t]:nullptr;
        const int before=a.e,mx=a.motor,dmg=a.hurt,net0=s.boundaryV;
        if(a.e){
            int internal=0;
            for(int h=0;h<p.n;h++)internal+=!p.z[h].na&&!p.z[h].no;
            for(Window* w:{&win,&cycle}){
                w->over16_ticks+=p.n>16;w->internal_cell_ticks+=internal;
            }
            z[cells]+=p.n;z[blockN+t/96]+=p.n;z[edges]+=p.bonded-p.pruned;
            z[hidden]+=p.n-used_sites(p.sensory);z[ports]+=used_sites(p.sensory);
            int treatment=task.cut==10?(t<96?Intact:Fixed):task.cut;
            Sense f;see(s,0,scratch,f);const auto& input=afferent(pipe,f,a,t);
            bool probe=(t&15)==15;
            if(probe){sample(p,task.gene,z,treatment);take(p,snap);}
            int died=p.deaths,pruned=p.pruned;
            stats.before(p,task.gene,a.e,task.cap);
            Motor m=tick(p,task.gene,input,a.flow,a.e,task.cap,treatment,bill);
            stats.after(p,task.cap);
            if(probe&&died==p.deaths&&pruned==p.pruned)changes(p,snap,z);
            V thrust0=thrust(m);z[max_force]=hi(z[max_force],norm(thrust0));
            u=efferent(pipe,thrust0,a,t);mark(z[brainhash],U(p.n+bill*2048));mark(z[brainhash],U(m.lane[0]+m.lane[1]*512+m.lane[2]*262144)^U(m.lane[3])*7147);
            z[thrust_ticks]+=(norm2(thrust0)>0);z[accel_ticks]+=(norm2(scale(u,1,a.mass))>0);
            if(p.n>z[peak]){
                z[peak]=p.n;wiring_health(p,z[peak_mount],z[peak_reach]);
            }
            if(t<96)z[initial_rate]+=norm(thrust0);
            if(t>=T-96)z[terminal_rate]+=norm(thrust0);
        }
        int net=inlet_sample(s,z,win,cycle,wet);
        int old_draw[S],old_gain=a.income,old_loss=a.loss,old_steps=a.aliveTicks,old_rent=a.rent;
        for(int h=0;h<S;h++)old_draw[h]=s.extracted[h];
        advance(s,&u,&bill);balance(s,start);
        assert(net==s.boundaryV-net0&&s.clock==t+1);
        if(wet){
            wet->water=s.water0+s.boundaryV;
            for(const auto& b:s.b){
                wet->store+=b.store;
                for(auto m:b.m)wet->pool+=m;
            }
            for(int h=0;h<S;h++){wet->vent+=s.ventOut[h];wet->drain+=s.drainOut[h];}
        }
        int npos=0,gained=0,lost=0;
        for(int h=0;h<S;h++){
            const int take_k=s.extracted[h]-old_draw[h];assert(take_k>=0);
            if(life){assert(take_k<=s.umax);life->take[h]=uint16_t(take_k);}
            if(s.eps[h]>0){npos+=(take_k>0);gained+=take_k;}else lost+=take_k;
        }
        z[multi_pos_ticks]+=(npos>=2);
        for(Window* w:{&win,&cycle}){
            w->multi+=(npos>=2);w->steps+=a.aliveTicks-old_steps;w->rent+=a.rent-old_rent;
            w->positive+=gained;w->negative+=lost;w->absorbed+=gained+lost;
        }
        if(life&&before){
            life->step=1;life->after=a.e>0;life->energy=a.e;
            life->motor=a.motor-mx;life->hurt=a.hurt-dmg;life->rent=a.rent-old_rent;
            life->entered=before>BASE+life->motor+life->hurt+life->rent;
            // In Solo no position is updated after confine and before the end of this step.
            life->basin=boxof(s,a.p);
            assert(life->basin<49&&life->entered==bool(a.e||gained||lost));
        }
        if(!before)assert(!a.e&&!gained&&!lost&&old_steps==a.aliveTicks);
        if((t+1)%256==0)stocks(s,cycle);
        assert(gained==a.income-old_gain && lost==a.loss-old_loss);
        assert(a.e==pos(BIRTH+a.income-a.loss-BASE*a.aliveTicks-a.rent-a.motor-a.hurt));
        if(a.e){
            int site=boxof(s,a.p);if(site!=last_pool){z[visits]++;z[late_visits]+=t>=T/2;last_pool=site;}
            z[open_motion]+=norm(a.v);
            if(!z[first_r]&&a.e>BIRTH)z[first_r]=t+1;
            if(!z[first_g]&&a.income)z[first_g]=t+1;
            z[interact]+=a.flow+BASE>0;
        }
        mark(z[bodyhash],U(a.p.x+32768*a.p.y)^U(a.e)*73481u);
        mark(z[waterhash],U(s.boundaryV)^U(s.boundaryM[t%6])*6437u);
        if((t+1)%32==0){
            streak=a.e>initial?streak+1:0;initial=a.e;
            if(!z[stable]&&streak>=3)z[stable]=t+1;
            z[blockE+t/32]=a.e;
        }
        if((t+1)%96==0){
            int w=t/96;
            z[epE+w]=a.e;
            const Lagoon& observed_state=s;
            int mask=0;
            for(int j=0;j<s.nodes;j++){
                const Basin& b=observed_state.b[j];
                if(b.kind==1){
                    assert(!(mask&(1<<b.band)));
                    mask|=1<<b.band;
                    z[store96+S*w+b.band]=b.store;
                }
            }
            assert(mask==63);
            stocks(s,win);
            z[positive96+w]=a.income-previous_income;
            previous_income=a.income;
        }
        if(t+1==T/2){early_e=a.e;z[early_rent]=a.rent;}
    }
    z[early]=early_e-BIRTH;z[late]=a.e-early_e;
    z[late_rent]=a.rent-z[early_rent];
    z[R]=pos(a.e-BIRTH);z[final_e]=a.e;z[alive]=a.e>0;z[ticks]=a.aliveTicks;
    z[latency]=(a.e&&z[stable])?z[stable]:T+32;
    z[until_zero]=a.e?T+1:a.aliveTicks;
    z[terminal_n]=p.n;z[divs]=p.divisions;z[deaths]=p.deaths;z[term_degree]=p.bonded-p.pruned;
    z[motor]=a.motor;z[rent]=a.rent;z[hurt]=a.hurt;z[hits]=a.hits;
    z[income]=a.income;z[loss]=a.loss;z[absorbed]=a.absorbed;
    wiring_health(p,z[end_mount],z[end_reach]);
    stats.done(p,a.rent,z[cells]);
    assert(stats.maint_rent==(z[cells]+4*z[edges]+4*(z[ports]+z[ticks]))/2048);
    std::memcpy(z+diag_start,&stats,sizeof stats);
    connected(p,z,task.cut);
    auto end=inventory(s);z[vol_resid]=end.v-start.v;
    for(int k=0;k<S;k++){z[chemical1+k]=end.m[k]-start.m[k];z[draw1+k]=s.extracted[k];}
    z[startV]=s.water0;z[endV]=end.v+s.boundaryV;z[netV]=s.boundaryV;
    for(int k=0;k<S;k++){
        z[pool0+k]=s.pool0[k];z[stock0+k]=s.stock0[k];
        z[ventOut+k]=s.ventOut[k];z[drainOut+k]=s.drainOut[k];z[signs+k]=s.eps[k];
        for(int j=0;j<s.nodes;j++){
            const Basin& b=s.b[j];z[poolEnd+k]+=b.m[k];
            if(b.kind==1&&b.band==k)z[storeEnd+k]+=b.store;
        }
    }
    assert(a.absorbed==a.income+a.loss);
    assert(!a.e||a.e==BIRTH+a.income-a.loss-a.aliveTicks*BASE-a.rent-a.motor-a.hurt);
    if(cf){
        L mass[6]={},signed_draw=0;
        for(const auto& b:tape->life)for(int k=0;k<S;k++)mass[k]+=b.take[k];
        for(int k=0;k<S;k++){assert(mass[k]==z[draw1+k]);signed_draw+=mass[k]*s.eps[k];}
        assert(signed_draw==a.income-a.loss);
        contrast(*cf,s,o);
    }
}
