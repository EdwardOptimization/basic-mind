// Phase37P-PLAN v1.1. Inputs to branches are const. No selection.
#include "switches.hpp"
#include <omp.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>
#include <type_traits>
#include <cstddef>
#include <algorithm>
#ifdef NDEBUG
#error Assertions are mandatory
#endif
using namespace tide;
static_assert(sizeof(DNA)==80 && sizeof(Edge)==65*sizeof(I) && sizeof(I)==2 && FAN==16 && CAP==1024 && S==6);
static_assert(std::is_trivially_copyable_v<Pool> && std::is_trivially_copyable_v<Lagoon> && sizeof(L)==8);
struct Account {
    L executed,e0,e1,steps,income,loss,motor,rent,hurt,absorbed,Y,Z,clip,x,y,basin,n,divisions,deaths,bonded,pruned,frac,water,net_water;
    L draw[S],pool[S],store[S],vent[S],drain[S];
};
struct World {
    L water_id,w,seed,salt,birth_key,x0,y0,mass,drag,ds,da,eye,limb,photons_native,photons_pre,photons_base,water0,water_base,boundary_base;
    L eps[S],vent_order[S],stock0[S],pool_base[S],store_base[S],vent_base[S],drain_base[S];
    L spatial[8],temporal[8],raw_equal,delayed_zero,delivered;
};
struct Entry {Lagoon native,base,clean,iso[3];};
template<class T> inline bool equal_bytes(const T& a,const T& b){return std::memcmp(&a,&b,sizeof(T))==0;}
template<class T> inline void copy_to(T& a,const T& b){std::memcpy(&a,&b,sizeof(T));}
static void signs(Lagoon& s,const Lagoon& native,int idx){
    for(int k=0;k<6;++k)s.eps[k]=native.eps[k]*((idx>>(k/2)&1)?-1:1);
}
static void account(Account& z,const Lagoon& init,const Lagoon& last,const Pool* p=nullptr,bool neutral=false){
    const Animal &a=init.a[0],&b=last.a[0];
    assert(a.e>0 && !z.executed);
    z.executed=1;z.e0=a.e;z.e1=b.e;z.steps=b.aliveTicks-a.aliveTicks;
    z.income=b.income-a.income;z.loss=b.loss-a.loss;z.motor=b.motor-a.motor;
    z.rent=b.rent-a.rent;z.hurt=b.hurt-a.hurt;z.absorbed=b.absorbed-a.absorbed;
    z.Y=z.e1-z.e0;z.Z=z.income-z.loss-BASE*z.steps-z.motor-z.rent-z.hurt;
    z.clip=std::max<L>(0,-z.e0-z.Z);assert(z.Y==z.Z+z.clip);
    z.x=b.p.x;z.y=b.p.y;z.basin=boxof(last,b.p);
    if(p){
        z.n=p->n;z.divisions=p->divisions;z.deaths=p->deaths;z.bonded=p->bonded;z.pruned=p->pruned;z.frac=p->frac;
        assert(p->n==1+p->divisions-p->deaths);
    }
    L draw=0,in=0,out=0;
    for(int j=0;j<last.nodes;j++){
        const Basin& cell=last.b[j];z.water+=cell.water;
        if(cell.kind==1)z.store[cell.band]+=cell.store;
        for(int k=0;k<S;k++)z.pool[k]+=cell.m[k];
    }
    z.net_water=last.boundaryV;assert(z.water==last.water0+z.net_water);
    for(int k=0;k<S;k++){
        z.vent[k]=last.ventOut[k];z.drain[k]=last.drainOut[k];
        z.draw[k]=last.extracted[k]-init.extracted[k];assert(z.draw[k]>=0);
        draw+=z.draw[k];(last.eps[k]>0?in:out)+=z.draw[k];
        assert(z.pool[k]+z.store[k]+z.vent[k]+z.drain[k]+last.extracted[k]==L(last.pool0[k])+last.stock0[k]);
    }
    assert(draw==z.absorbed && z.income==(neutral?0:in) && z.loss==(neutral?0:out));
}
static void prepare(Entry& init,World& meta,int seed,int w,Lagoon& scratch){
    Lagoon& native=init.native;Lagoon& base=init.base;
    int salt=seed^0x54dbdc4;
    flood(native,{seed,4,salt,16,1},1);
    const Animal born=native.a[0];const V birth_p=born.p;
    assert(born.e==BIRTH && born.ds>=1 && born.ds<=3 && born.da>=1 && born.da<=3);
    meta.water_id=WORLD_ID;meta.w=w;meta.seed=seed;meta.salt=salt;meta.birth_key=birthkey(salt,0);
    meta.x0=birth_p.x;meta.y0=birth_p.y;meta.mass=born.mass;meta.drag=born.drag;
    meta.ds=born.ds;meta.da=born.da;meta.eye=born.eye;meta.limb=born.limb;
    meta.photons_native=native.photons;assert(native.photons==mix(U(seed)^0x720bf80cu));
    flood(base,{seed,4,salt,16,1},1);
    assert(equal_bytes(native,base));base.a[0].e=0;
    base.photons=mix(U(seed)^0x51a7c3d9u);meta.photons_pre=base.photons;
    for(int t=0;t<256;t++){
        tide_step(base,true);ledger13(base,false);
        assert(!base.a[0].e && !base.a[0].absorbed);
        for(auto x:base.extracted)assert(x==0);
        for(const auto& b:base.b)assert(!b.ox&&!b.oy);
    }
    Animal& a=base.a[0];a={};a.p=birth_p;a.e=BIRTH;
    a.mass=born.mass;a.drag=born.drag;a.ds=born.ds;a.da=born.da;a.eye=born.eye;a.limb=born.limb;
    assert(equal_bytes(a,born) && !a.flow && base.clock==256);
    meta.photons_base=base.photons;meta.water0=base.water0;meta.boundary_base=base.boundaryV;
    int n=0;
    for(int i=0;i<24;i++){
        const Basin& b=base.b[outlet(i)];
        if(b.kind==1){assert(n<6);meta.vent_order[n++]=b.band;}
    }
    assert(n==6);
    for(const auto& b:base.b){
        meta.water_base+=b.water;
        if(b.kind==1)meta.store_base[b.band]+=b.store;
        for(int k=0;k<6;k++)meta.pool_base[k]+=b.m[k];
    }
    for(int k=0;k<6;k++){
        meta.eps[k]=native.eps[k];meta.stock0[k]=base.stock0[k];meta.vent_base[k]=base.ventOut[k];meta.drain_base[k]=base.drainOut[k];
    }
    Sense raw{};Patch film{};see(base,0,film,raw);
    int counts[7]={};
    for(int h=0;h<8;h++){
        copy_to(scratch,base);signs(scratch,native,h);Sense f{};see(scratch,0,film,f);
        assert(equal_bytes(f,raw));meta.raw_equal++;
        Transit pipe{};Sense empty{},directed=raw;
        orient(directed,(a.eye&65536)?a.eye:((-a.eye)&65535));
        for(int t=0;t<=a.ds;t++){
            Sense current=raw;
            const Sense& sent=afferent(pipe,current,a,t);
            if(t<a.ds){assert(equal_bytes(sent,empty));meta.delayed_zero++;}
            else {assert(equal_bytes(sent,directed));meta.delivered++;}
        }
        int temp[]={0,2,4,1,3,5};
        for(int j=0;j<6;j++){
            int u=(j+1)%6;
            meta.spatial[h]+=scratch.eps[meta.vent_order[j]]!=scratch.eps[meta.vent_order[u]];
            if constexpr(WORLD_ID==34)meta.temporal[h]+=scratch.eps[temp[j]]!=scratch.eps[temp[u]];
        }
        assert(meta.spatial[h]==2 || meta.spatial[h]==4 || meta.spatial[h]==6);
        if constexpr(WORLD_ID==34)counts[meta.temporal[h]]++;
    }
    if constexpr(WORLD_ID==34)assert(counts[2]==6 && counts[4]==0 && counts[6]==2);
}
static void zero_clean(const Lagoon& s){
    const auto& a=s.a[0];
    assert(!a.absorbed && !a.income && !a.loss);
    for(int k=0;k<S;++k){
        assert(!s.eps[k] && !s.pool0[k] && !s.stock0[k] && !s.extracted[k]);
        assert(!s.ventOut[k] && !s.drainOut[k] && !s.boundaryM[k]);
    }
    for(int j=0;j<s.nodes;++j){
        const auto& b=s.b[j];
        assert(!b.store);
        for(int k=0;k<S;++k)assert(!b.m[k] && !b.c[k]);
    }
}

static void clean_entry(Entry& init,int gseed,int salt){
    auto& s=init.clean;
    const auto& parent=init.native.a[0];
    flood(s,{gseed,4,salt,16,1},1);
    for(auto& b:s.b){
        b.store=0;
        for(int k=0;k<S;k++)b.m[k]=b.c[k]=0;
    }
    for(int k=0;k<S;k++)s.ventOut[k]=s.drainOut[k]=s.boundaryM[k]=s.extracted[k]=s.eps[k]=0;
    s.boundaryV=0;ledger13(s,true);zero_clean(s);
    s.a[0].e=0;s.photons=mix(U(gseed)^0x51a7c3d9u);
    for(int t=0;t<48;t++){
        tide_step(s,true);ledger13(s,false);zero_clean(s);
        for(const auto& b:s.b)assert(!b.ox && !b.oy);
    }
    Animal& a=s.a[0];a={};a.p=centre(s,24);a.e=BIRTH;
    a.mass=parent.mass;a.drag=parent.drag;a.ds=parent.ds;a.da=parent.da;a.eye=parent.eye;a.limb=parent.limb;
    assert(s.clock==48 && !a.flow && !a.aliveTicks && !norm2(a.v) && !norm2(a.force));
}
// The base ledger is retained on the active pair. Never rebase water0 here.
template<int u> static inline void absent(const Lagoon& a){
    int residual=0;
    for(int k=0;k<S;++k)if(k/2!=u)
        residual|=a.pool0[k]|a.stock0[k]|a.extracted[k]|a.boundaryM[k]|a.ventOut[k]|a.drainOut[k];
    for(const auto& b:a.b){
        if(b.kind==1 && b.band/2!=u)residual|=b.store;
        for(int k=0;k<S;++k)if(k/2!=u)residual|=b.m[k]|b.c[k]|b.dm[k];
    }
    assert(residual==0);
}
static inline void absent(const Lagoon& a,int u){
    if(u==0)absent<0>(a);
    else if(u==1)absent<1>(a);
    else {assert(u==2);absent<2>(a);}
}
static void isolate(Entry& data){
    const auto& full=data.base;
    for(int u=0;u<3;u++){
        auto& a=data.iso[u];
        copy_to(a,full);
        for(auto& b:a.b){
            for(int k=0;k<6;k++)if(k/2!=u)b.m[k]=b.dm[k]=b.c[k]=0;
            if(b.kind==1 && b.band/2!=u)b.store=0;
        }
        for(int k=0;k<S;k++)if(k/2!=u)
            a.pool0[k]=a.stock0[k]=a.extracted[k]=a.boundaryM[k]=a.ventOut[k]=a.drainOut[k]=0;
        ledger13(a,false);absent(a,u);
        assert(a.water0==full.water0 && a.clock==full.clock && a.photons==full.photons && a.boundaryV==full.boundaryV);
        assert(equal_bytes(a.a,full.a) && equal_bytes(a.eps,full.eps));
        for(int j=0;j<NV;j++){
            const auto& b=a.b[j];const auto& c=full.b[j];
            assert(b.water==c.water && b.kind==c.kind && b.phase==c.phase && b.freq==c.freq && b.band==c.band);
            for(int k=2*u;k<=2*u+1;k++)assert(b.m[k]==c.m[k] && b.dm[k]==c.dm[k] && b.c[k]==c.c[k]);
        }
    }
}

static void clone(Pool& dst,const Pool& src,int cap){
    static_assert(offsetof(Pool,copy)==CAP*sizeof(Cell));
    assert(src.n>=1 && src.n<=cap);
    if(cap==CAP){copy_to(dst,src);return;}
    std::memcpy(dst.z,src.z,cap*sizeof(Cell));
    constexpr size_t at=offsetof(Pool,copy);
    std::memcpy(reinterpret_cast<char*>(&dst)+at,reinterpret_cast<const char*>(&src)+at,sizeof(Pool)-at);
}

constexpr int W=128,CL=12,MAX_TICKS=18944;
constexpr int checkpoints[]={64,128,256};
constexpr int limits[]={16,16,64,256,1024};
constexpr int gen[]={0,31,31,31,31};
static_assert(MAX_TICKS==9*256+8*64+126*128);
struct Branch {
    Account a;
    L alive,raw_n,peak_n,at_cap_pre,at_cap_post,K_ticks,K_bouts,K_pairs,K_mask,dx32,dy32,accel32,thrust,accel;
    L flow,synthesis,settled_sum,settled_nonzero,edge_slots,memory[25];
};
struct Row {
    L world_id,w,seed,salt,gap_seed,agent,cluster,cfg,generation,cap,birth_key,x0,y0;
    L native_checks,snapshot_checks,gap_checks,entry_resets,eps[6];
    Branch exp[3][9],gap[8],frozen[118],live[8];
    L eight_F[4][3][3],eight_all[3],two_U[3],two_U_all[3];
    int32_t exp_flow[9][256],gap_flow[8][64],frozen_flow[118][128],live_flow[8][128];
    uint16_t exp_take[9][256][6];
    uint8_t exp_flags[9][256],gap_flags[8][64],frozen_flags[118][128],live_flags[8][128];
};

struct Trace {
    int32_t flow[MAX_TICKS];
    int16_t y[MAX_TICKS][12];
    uint16_t magnitude[MAX_TICKS];
    uint8_t action[MAX_TICKS],shared_checks[2304];
    uint64_t scene_checksum[2304];
};
static_assert(sizeof(Entry)==ENTRY_BYTES && sizeof(World)==WORLD_BYTES && sizeof(Trace)==TRACE_BYTES);
static_assert(sizeof(Account)==432 && sizeof(Branch)==784 && sizeof(Row)==ROW_BYTES);
static_assert(sizeof(Pool)==2506808 && sizeof(Lagoon)==5512 && sizeof(Motor)==8);
struct Memory { L value,Wb[12],E[12]; };
struct Witness {Lagoon water;Transit pipe;Motor motor;};
static_assert(sizeof(Memory)==25*sizeof(L));
struct Agent {Pool p;Memory mem;};
struct State {Agent brain;Lagoon scene;Transit pipe;};
struct Buffers {Agent birth,snap,gap_snap;State path,run,hold,independent;};
struct Setup {
    const Entry& e;const DNA& dna;
    int controller,cap;
    Trace* trace; Witness* shared;
};
static void duplicate(Agent& dst,const Agent& src,const Setup& s){
    if(!s.controller)clone(dst.p,src.p,s.cap);
    else copy_to(dst.mem,src.mem);
}
static void exact(const Agent& a,const Agent& b,const Setup& s){
    if(!s.controller)assert(equal_bytes(a.p,b.p));
    else assert(equal_bytes(a.mem,b.mem));
}
static void frozen_check(const Agent& snap,const Agent& end,Branch& out,const Setup& s){
    if(s.controller){assert(equal_bytes(snap.mem,end.mem));return;}
    auto& p=end.p;auto& a=snap.p;
    assert(p.n==a.n && p.divisions==a.divisions && p.deaths==a.deaths && p.bonded==a.bonded && p.pruned==a.pruned);
    assert(p.muscular==a.muscular && p.sensory==a.sensory && p.created==a.created && p.lost==a.lost && p.recycled==a.recycled);
    for(int i=0;i<p.n;i++){
        const Cell &c=p.z[i],&d=a.z[i];
        assert(c.na==d.na && c.no==d.no && c.degree==d.degree && c.degree>=0 && c.degree<=FAN);
        assert(equal_bytes(c.quad,d.quad) && c.synthesis==0);
        assert(equal_bytes(c.aff,d.aff) && equal_bytes(c.out,d.out) && equal_bytes(c.in,d.in));
        out.edge_slots+=18;
    }
}
// Policy input is exactly twelve fibres plus delivered flow and the phase-local step.
static void fibres(const Sense& f,int16_t* y){
    for(int b=0;b<3;b++)for(int q=0;q<4;q++){
        L value=L(channel(f,64*b+16*q,nullptr));
        assert(0<=value && value<=4096);
        y[b*4+q]=int16_t(value);
    }
}
static int star(int t){
    constexpr int f[]={0,2,1,3},b[]={2,0,3,1};
    assert(t>=0 && t<256);
    return t<64?f[t/16]:t<192?f[(t-64)/32]:b[(t-192)/16];
}
static Motor simple(Memory& m,int type,const int16_t* y,int de,int t,bool fixed,bool exposure){
    Motor u{};
    assert(type>=1 && type<=4 && !(exposure && fixed));
    if(type<=3 && !fixed && t>=1)
        m.value=std::clamp<L>(m.value+L(de)+BASE,-1000000,1000000);
    if(type==1){
        u.lane[0]=(fixed?m.value>0:m.value>=0)?264:0;
        return u;
    }
    L light[4]={};
    for(int q=0;q<4;q++)for(int b=0;b<3;b++)light[q]+=L(y[4*b+q]);
    if(type==4){
        L B[12]={},mean[3]={};
        for(int j=0;j<12;j++){
            B[j]=std::max<L>(0,L(10)*y[j]-light[j%4]);
            mean[j/4]+=B[j];
        }
        for(auto& v:mean)v/=4;
        if(!fixed && t>=1){
            for(int j=0;j<12;j++)
                m.Wb[j]=std::clamp<L>(m.Wb[j]+(L(de)+BASE)*m.E[j]/1024,-1000000000LL,1000000000LL);
            for(int j=0;j<12;j++)
                m.E[j]=(3*m.E[j]+(B[j]-mean[j/4]))/4;
        }
        if(!exposure){
            L score[4]={};
            for(int j=0;j<12;j++)score[j%4]+=m.Wb[j]*mean[j/4];
            int best=0;for(int i=1;i<4;i++)if(score[i]>score[best])best=i;
            if(score[best]>0)u.lane[best]=264;
        }
    }else if(!exposure){
        int least=0,most=0;
        for(int q=1;q<4;q++){
            if(light[q]>light[most])most=q;
            if(light[q]<light[least])least=q;
        }
        if(light[most]!=light[least]){
            L amplitude=type==2?264:std::clamp<L>(std::abs(m.value)/32,0,264);
            if(amplitude)u.lane[m.value>0?most:least]=I(amplitude);
        }
    }
    if(exposure)u.lane[star(t)]=264;
    return u;
}
// Stored fingerprints corroborate, but do not replace, the direct byte comparisons.
static uint64_t trace_digest(const Lagoon& a){
    uint64_t h=0x243f6a8885a308d3ULL;
    for(size_t j=0;j<sizeof(a);j+=8){
        uint64_t b;std::memcpy(&b,reinterpret_cast<const unsigned char*>(&a)+j,8);
        h=(h^b)*0x100000001b3ULL;
    }
    return h;
}
static void compare_star(const Setup& s,const State& state,const Motor& cmd,int j){
    Witness& a=s.shared[j];
    if(s.controller==2){
        copy_to(a.water,state.scene);copy_to(a.motor,cmd);copy_to(a.pipe,state.pipe);
    }
    const int bits=equal_bytes(a.motor,cmd)+2*equal_bytes(a.water.a[0],state.scene.a[0])
                  +4*equal_bytes(a.water,state.scene)+8*equal_bytes(a.pipe,state.pipe);
    assert(bits==15);
    s.trace->shared_checks[j]=bits;
    s.trace->scene_checksum[j]=trace_digest(state.scene);
}

static void initialize_state(State& dst,const Agent& in,const Lagoon& base,int h,const Setup& s,Branch* log,bool fixed=false){
    duplicate(dst.brain,in,s);
    if(log && s.controller==4 && !fixed)for(auto& v:dst.brain.mem.E)v=0;
    if(log && !s.controller){
        Pool& p=dst.brain.p;
        for(int i=0;i<p.n;i++){
            log->settled_sum+=p.z[i].synthesis;
            log->settled_nonzero+=p.z[i].synthesis!=0;
            p.z[i].synthesis=0;
        }
    }
    copy_to(dst.scene,base);dst.pipe={};
    if(h>=0 && h<8)signs(dst.scene,s.e.native,h);
    else if(h==8)for(auto& x:dst.scene.eps)x=0;
    else assert(h==-1 && base.clock==48);
    const Animal& a=dst.scene.a[0];
    assert(a.e==41000 && !a.flow && !a.absorbed && !a.rent && !norm2(a.v) && !norm2(a.force));
    if(h!=-1)assert(dst.scene.clock==256 && equal_bytes(a,s.e.native.a[0]));
}
struct Stats {
    Sense first;V first_motor;
    int peak,pre,post,K_ticks,K_bouts,K_mask,dx,dy,accel32,thrust,accel;
};
static constexpr Flags Frozen{false,true,true,true},Neutral{false,false,false,true};
template<bool fixed,bool blank>
static inline void step(State& dst,const Setup& s,const Lagoon& base,int t,uint8_t* flags,int offset,Stats& u,uint16_t* uptake=nullptr){
    auto& pool=dst.brain.p;auto& scene=dst.scene;auto& a=scene.a[0];
    int previous=a.e,inc=a.income,cost=a.loss,bill=0;
    V applied{};uint8_t flag=0;
    Motor m{};
    int old[S];std::memcpy(old,scene.extracted,sizeof old);
    if(previous){
        if(t){
            const int prior=flags[t-1];
            u.K_mask|=(prior>>1)&7;
            if(prior&1){
                ++u.K_ticks;
                u.K_bouts+=t==1 || !(flags[t-2]&1);
            }
        }
        Sense raw{};Patch film{};see(scene,0,film,raw);
        if(!t) {
            u.first=raw;
            orient(u.first,(a.eye&65536)?a.eye:((-a.eye)&65535));
        }
        const Sense& input=afferent(dst.pipe,raw,a,t);
        if(t<a.ds)assert(equal_bytes(input,Sense{}));
        if(t==a.ds)assert(equal_bytes(input,u.first));
        if(s.controller){
            auto& tr=*s.trace;
            int j=offset+t;
            auto* y=tr.y[j];
            fibres(input,y);
            if(base.clock==48 || t<a.ds)for(int d=0;d<12;d++)assert(y[d]==0);
            m=simple(dst.brain.mem,s.controller,y,a.flow,t,fixed,offset<2304);
            for(int q=0;q<4;q++)if(m.lane[q]){
                assert(!tr.action[j] && m.lane[q]>0 && m.lane[q]<=264);
                tr.action[j]=q+1;
                tr.magnitude[j]=m.lane[q];
            }
        }else{
            if(pool.n==s.cap){u.pre++;flag|=64;}
            u.peak=hi(u.peak,pool.n);
            if constexpr(fixed){
                int cost0=upkeep(pool);
                m=probe_tick(Frozen,pool,s.dna,input,a.flow,a.e,s.cap,Fixed,bill);
                assert(cost0/2048==bill && pool.frac==cost0%2048);
                for(int i=0;i<pool.n;i++)assert(pool.z[i].synthesis==0);
            }else{
                m=tick(pool,s.dna,input,a.flow,a.e,s.cap,Intact,bill);
            }
            assert(pool.n>=1 && pool.n<=s.cap);
            u.peak=hi(u.peak,pool.n);
            if(pool.n==s.cap){u.post++;flag|=128;}
        }
        const V cmd=thrust(m);applied=efferent(dst.pipe,cmd,a,t);
        if(!t)u.first_motor=rotate(cmd,a.limb);
        if(t<a.da)assert(!norm2(applied));
        if(t==a.da)assert(equal_bytes(applied,u.first_motor));
        if(norm2(cmd)>0){u.thrust++;flag|=32;}
        if(norm2(scale(applied,1,a.mass))>0){u.accel++;flag|=16;u.accel32+=t<32;}
    }
    if constexpr(fixed)probe_advance(Frozen,scene,&applied,&bill);
    else if constexpr(blank)probe_advance(Neutral,scene,&applied,&bill);
    else advance(scene,&applied,&bill);
    assert(a.flow==a.e-previous);
    L net=L(a.income)-a.loss-BASE*L(a.aliveTicks)-a.motor-a.rent-a.hurt;
    assert(L(a.e)-BIRTH==net+std::max<L>(0,-BIRTH-net));
    if(s.controller){
        if(s.controller>=2 && offset<2304)compare_star(s,dst,m,offset+t);
        assert(!bill && !a.rent && offset+t<MAX_TICKS);
        s.trace->flow[offset+t]=a.flow;
    }
    int sum=0,dE=0;
    for(int k=0;k<S;k++){
        int take=scene.extracted[k]-old[k];
        assert(take>=0 && take<=scene.umax && (previous || !take));
        sum+=scene.extracted[k];
        dE+=scene.eps[k]*take;
        if(uptake)uptake[k]=uint16_t(take);
        if(k%2 && take!=scene.extracted[k-1]-old[k-1])flag|=2<<(k/2);
    }
    assert(a.absorbed==sum);
    if constexpr(fixed || blank)assert(a.income==0 && a.loss==0);
    else assert(a.income+a.loss==a.absorbed && a.income-inc-(a.loss-cost)==dE);
    if((a.income-inc)!=(a.loss-cost))flag|=1;
    if(!previous)assert(!a.e && !flag);
    flags[t]=flag;
    if(t==31){u.dx=a.p.x-base.a[0].p.x;u.dy=a.p.y-base.a[0].p.y;}
}
static void record(Branch& z,const State& dst,const Setup& s,const Lagoon& base,const Stats& u,bool neutral){
    auto& p=dst.brain.p;
    account(z.a,base,dst.scene,s.controller?nullptr:&p,neutral);
    z.alive=z.a.e1>0;z.raw_n=z.a.n;z.a.n*=z.alive;
    z.flow=dst.scene.a[0].flow;
    if(!s.controller)for(int i=0;i<p.n;i++)z.synthesis+=p.z[i].synthesis;
    else{
        const auto& m=dst.brain.mem;
        std::memcpy(z.memory,&m,sizeof(m));
    }
    z.peak_n=u.peak;z.at_cap_pre=u.pre;z.at_cap_post=u.post;
    z.K_ticks=u.K_ticks;z.K_bouts=u.K_bouts;z.K_mask=u.K_mask;z.K_pairs=__builtin_popcount(u.K_mask);
    z.dx32=u.dx;z.dy32=u.dy;z.accel32=u.accel32;z.accel=u.accel;z.thrust=u.thrust;
}

static constexpr int G_OFF=2304,F_OFF=2816,L_OFF=17920;
static_assert(L_OFF+8*128==MAX_TICKS);
template<bool fixed> static void test(Buffers& b,Row& r,const Setup& s,const Agent& snap,int id,int h,int uidx=-1){
    assert(id>=0 && id<(fixed?118:8));
    Branch& z=fixed?r.frozen[id]:r.live[id];
    assert(!z.a.executed && (fixed || h==0 || h==7));
    uint8_t* tap=fixed?r.frozen_flags[id]:r.live_flags[id];
    int offset=(fixed?F_OFF:L_OFF)+id*128;
    auto& state=b.run;
    assert(uidx<3 && (fixed || uidx<0));
    const auto& base=uidx<0?s.e.base:s.e.iso[uidx];
    initialize_state(state,snap,base,fixed?0:h,s,&z,fixed);
    r.entry_resets++;
    Stats u{};
    for(int t=0;t<128;t++){
        step<fixed,false>(state,s,base,t,tap,offset,u);
        (fixed?r.frozen_flow[id]:r.live_flow[id])[t]=state.scene.a[0].flow;
        if(uidx>=0)absent(state.scene,uidx);
    }
    assert(state.scene.clock==384);
    record(z,state,s,base,u,fixed);
    if constexpr(fixed){
        frozen_check(snap,state.brain,z,s);
        assert(!z.synthesis && !z.a.income && !z.a.loss);
    }
}
static void live_two(Buffers& b,Row& r,const Setup& s,const Agent& snap,int start){
    test<false>(b,r,s,snap,start,0);
    test<false>(b,r,s,snap,start+1,7);
}
static void interval(Buffers& b,Row& r,const Setup& s,int h){
    assert(h<8 && r.exp[2][h].alive);
    auto& clean=s.e.clean;
    auto& z=r.gap[h];auto& path=b.hold;
    initialize_state(path,b.snap,clean,-1,s,&z);
    r.entry_resets++;
    Stats u{};
    for(int g=0;g<64;g++){
        step<false,false>(path,s,clean,g,r.gap_flags[h],G_OFF+h*64,u);
        r.gap_flow[h][g]=path.scene.a[0].flow;
        zero_clean(path.scene);
    }
    assert(path.scene.clock==112);
    record(z,path,s,clean,u,false);
    if(!z.alive)return;
    duplicate(b.gap_snap,path.brain,s);
    for(int u=0;u<3;u++)test<true>(b,r,s,b.gap_snap,94+3*h+u,h,u);
    exact(b.gap_snap,path.brain,s);
    r.gap_checks++;
}
// No snapshotting or diagnostics on the uninterrupted reference path.
// Sham has zero eps here, so the original uptake books zero income and loss.
static void native_check(Buffers& b,Row& r,const Setup& s,int h){
    auto& state=b.independent;
    initialize_state(state,b.birth,s.e.base,h,s,nullptr);
    for(int t=0;t<256;t++){
        auto& water=state.scene;auto& a=water.a[0];int bill=0;
        V v{};
        if(a.e>0){
            Sense f{};Patch film{};see(water,0,film,f);
            const Sense& raw=afferent(state.pipe,f,a,t);
            int16_t y[12]={};if(s.controller)fibres(raw,y);
            Motor m=s.controller?simple(state.brain.mem,s.controller,y,a.flow,t,false,true):
                                tick(state.brain.p,s.dna,raw,a.flow,a.e,s.cap,Intact,bill);
            v=efferent(state.pipe,thrust(m),a,t);
        }
        advance(water,&v,&bill);
    }
    assert(state.scene.clock==512 && equal_bytes(state.scene,b.path.scene) && equal_bytes(state.pipe,b.path.pipe));
    exact(state.brain,b.path.brain,s);
    r.native_checks++;
}
static void expose(Buffers& b,Row& r,const Setup& s,int h){
    auto& path=b.path;
    initialize_state(path,b.birth,s.e.base,h,s,nullptr);
    Stats u{};
    int t=0;
    for(int j=0;j<3;j++){
        for(;t<checkpoints[j];t++){
            if(h==8)step<false,true>(path,s,s.e.base,t,r.exp_flags[h],h*256,u,r.exp_take[h][t]);
            else step<false,false>(path,s,s.e.base,t,r.exp_flags[h],h*256,u,r.exp_take[h][t]);
            r.exp_flow[h][t]=path.scene.a[0].flow;
        }
        assert(path.scene.clock==256+checkpoints[j]);
        auto& mark=r.exp[j][h];
        record(mark,path,s,s.e.base,u,h==8);
        if(!mark.alive)continue;
        duplicate(b.snap,path.brain,s);
        int start=h==8?4+3*j:14+3*(8*j+h);
        for(int u=0;u<3;u++)test<true>(b,r,s,b.snap,start+u,h,u);
        if(j==2){
            test<true>(b,r,s,b.snap,h==8?13:86+h,h);
            if(h==0 || h==7 || h==8)live_two(b,r,s,b.snap,h==8?6:2+2*(h/7));
            if(h!=8)interval(b,r,s,h);
        }
        exact(b.snap,path.brain,s);
        r.snapshot_checks++;
    }
    if(r.w<16)native_check(b,r,s,h);
}
static void signed_effects(Row& r){
    for(int j=0;j<4;j++)for(int u=0;u<3;u++){
        const int start=(j==3?94:14+24*j)+u,k=2*u;
        for(int m=0;m<3;m++)for(int a=0;a<8;a++)if(!(a&(1<<m))){
            int b=a^(1<<m);
            auto diff=[&](const Account& x,const Account& y){
                return (x.executed && y.executed)?r.eps[k]*(x.draw[k]-x.draw[k+1]-y.draw[k]+y.draw[k+1]):L(0);
            };
            r.eight_F[j][u][m]+=diff(r.frozen[start+3*a].a,r.frozen[start+3*b].a);
            if(j==2 && m==u)r.eight_all[m]+=diff(r.frozen[86+a].a,r.frozen[86+b].a);
        }
    }
    auto* l=r.live+2;
    L Account::*keys[3]={&Account::Y,&Account::Z,&Account::clip};
    assert(l[0].a.executed==l[1].a.executed && l[2].a.executed==l[3].a.executed);
    for(int k=0;k<3;k++){
        auto key=keys[k];
        L all=l[0].a.*key-l[1].a.*key-l[2].a.*key+l[3].a.*key;
        r.two_U_all[k]=all;
        r.two_U[k]=(l[0].a.executed && l[2].a.executed)?all:0;
    }
    assert(r.two_U[0]==r.two_U[1]+r.two_U[2]);
}

static void run_row(Buffers& b,Row& r,const Setup& s,int seed,int gap_seed,int w,int cluster,int cfg){
    r.world_id=WORLD_ID;r.w=w;r.seed=seed;r.salt=seed^0x54dbdc4;r.gap_seed=gap_seed;
    r.agent=s.controller;r.cluster=cluster;r.cfg=cfg;r.generation=cfg<0?-1:gen[cfg];r.cap=s.cap;
    r.birth_key=birthkey(r.salt,0);
    const auto& native=s.e.native;
    assert(native.clock==0 && s.e.base.clock==256 && s.e.clean.clock==48);
    r.x0=native.a[0].p.x;r.y0=native.a[0].p.y;
    assert(equal_bytes(native.a[0],s.e.base.a[0]) && native.photons==mix(U(seed)^0x720bf80cu));
    for(int i=0;i<6;i++)r.eps[i]=native.eps[i];
    if(!s.controller){
        germ(b.birth.p,U(r.birth_key));assert(b.birth.p.n==1);
    }else b.birth.mem={};
    for(int u=0;u<3;u++)test<true>(b,r,s,b.birth,u,0,u);
    test<true>(b,r,s,b.birth,3,0);
    live_two(b,r,s,b.birth,0);
    for(int h=0;h<9;h++)expose(b,r,s,h);
    signed_effects(r);
    assert(r.native_checks==(w<16?9:0));
}
static void test_integer_policy(){
    static_assert(L(-37)/1024==0 && L(-1025)/1024==-1 && L(-3)/4==0 && L(-5)/4==-1);
    int16_t y[12]={16,0,0,0},none[12]={};
    Memory m{};
    assert(!norm2(thrust(simple(m,1,y,6,0,true,false))));
    assert(simple(m,1,none,6,0,false,true).lane[0]==264 && !m.value);
    assert(!norm2(thrust(simple(m,1,none,-62,1,false,true))) && m.value==-11);
    m.value=999999;assert(simple(m,1,y,4,2,false,false).lane[0]==264 && m.value==1000000);
    assert(simple(m,1,none,-100000,3,true,false).lane[0]==264 && m.value==1000000);
    m={};
    assert(simple(m,2,y,-999,0,true,false).lane[1]==264);
    assert(simple(m,2,y,-50,1,false,false).lane[0]==264 && m.value==1);
    assert(!norm2(thrust(simple(m,2,none,-52,2,false,false))) && !m.value);
    assert(!norm2(thrust(simple(m,3,y,0,0,true,false))));
    m.value=-1055;
    auto v=simple(m,3,y,555,1,true,false);
    assert(v.lane[1]==32 && m.value==-1055 && norm2(thrust(v))==1024);
    m.value=1056;
    v=simple(m,3,y,0,0,true,false);assert(v.lane[0]==33 && norm2(thrust(v))==1024);
    m.value=10000;assert(simple(m,3,y,-51,1,false,false).lane[0]==264);
    m={};
    assert(simple(m,4,y,1000,0,false,true).lane[0]==264 && m.E[0]==0);
    // B=(144,0,0,0), mean=36. Negative values use signed truncation.
    assert(simple(m,4,y,13,1,false,true).lane[0]==264 && m.Wb[0]==0 && m.E[0]==27 && m.E[1]==-9);
    assert(simple(m,4,y,973,2,false,true).lane[0]==264 && m.Wb[0]==27 && m.Wb[1]==-9 && m.E[0]==47 && m.E[1]==-15);
    Memory old=m;
    assert(simple(m,4,y,-99,3,true,false).lane[0]==264 && equal_bytes(old,m));
    assert(!norm2(thrust(simple(m,4,none,7,0,false,false))));
    m={};m.Wb[1]=m.Wb[3]=1;
    assert(simple(m,4,y,0,0,true,false).lane[1]==264);
    m.E[1]=-1025;m.Wb[1]=-999999999;m.E[3]=2560;m.Wb[3]=999999999;
    assert(simple(m,4,y,-50,1,false,false).lane[3]==264 && m.Wb[1]==-1000000000 && m.Wb[3]==1000000000);
    for(int kind=2;kind<=4;kind++){
        int counts[4]={};
        m={};const int order[]={0,2,1,3,0,0,2,2,1,1,3,3,2,0,3,1};
        for(int t=0;t<256;t++){
            auto a=simple(m,kind,y,-52,t,false,true);
            int j=order[t/16];assert(a.lane[j]==264);
            counts[j]++;
        }
        for(auto c:counts)assert(c==64);
        if(kind!=4)assert(m.value==-255);
    }
}

int main(int argc,char**argv){
    assert(argc==5 && getpriority(PRIO_PROCESS,0)==19);
    struct rlimit st{};assert(!getrlimit(RLIMIT_STACK,&st) && st.rlim_cur>=64UL*1024*1024);
    assert(!std::strcmp(std::getenv("OMP_STACKSIZE"),"128M") && !std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),""));
    struct stat meta{};assert(!stat("../../CPU_START.json",&meta) && (meta.st_mode&0777)==0444);
    int seed=std::atoi(argv[2]),gap=std::atoi(argv[3]),cfg=std::atoi(argv[4]);
    const bool dev=seed==(WORLD_ID==18?919900928:920700288);
    if(!dev){
        assert(!stat("../../RECHECK_LOCK.json",&meta) && (meta.st_mode&0777)==0444);
        assert(seed==(WORLD_ID==18?948700288:948899456) && gap==(WORLD_ID==18?948899968:953501056));
    }else assert(gap==(WORLD_ID==18?919900416:921500032));
    assert(omp_get_max_threads()==16 && !omp_get_dynamic());
    test_integer_policy();
    std::vector<Entry> entries(W);
    double started=omp_get_wtime(),tprep=0,done=0;
    if(!std::strcmp(argv[1],"prepare")){
        assert(cfg==-1);
        std::vector<World> out(W);
        #pragma omp parallel num_threads(16)
        {
            assert(omp_get_num_threads()==16 && getpriority(PRIO_PROCESS,0)==19);
            auto scratch=std::make_unique<Lagoon>();
            #pragma omp for schedule(dynamic,1)
            for(int w=0;w<W;w++){
                prepare(entries[w],out[w],seed+w,w,*scratch);
                clean_entry(entries[w],gap+w,(seed+w)^0x54dbdc4);
                isolate(entries[w]);
            }
        }
        tprep=omp_get_wtime()-started;
        assert(std::fwrite(out.data(),sizeof(World),W,stdout)==W);
        assert(std::fwrite(entries.data(),sizeof(Entry),W,stdout)==W);
        done=omp_get_wtime()-started;
    }else{
        bool ctrl=!std::strcmp(argv[1],"simple");
        assert((ctrl && cfg==-1) || (!std::strcmp(argv[1],"bio") && cfg>=0 && cfg<5));
        assert(std::fread(entries.data(),sizeof(Entry),W,stdin)==W && std::fgetc(stdin)==EOF);
        DNA dna[36]{};
        if(!ctrl){
            FILE* file=std::fopen("genes.bin","rb");
            assert(file && std::fread(dna,80,36,file)==36 && std::fgetc(file)==EOF);std::fclose(file);
        }
        int nrows=(ctrl?4:CL)*W;
        std::vector<Row> out(nrows);
        std::vector<Trace> log(ctrl?nrows:0);
        #pragma omp parallel num_threads(16)
        {
            assert(omp_get_num_threads()==16 && getpriority(PRIO_PROCESS,0)==19);
            auto work=std::make_unique<Buffers>();
            auto shared=std::make_unique<Witness[]>(ctrl?9*256:0);
            #pragma omp for schedule(dynamic,1)
            for(int task=0;task<(ctrl?W:nrows);task++){
                int w=ctrl?task:task/CL;
                for(int i=0;i<(ctrl?4:1);i++){
                    int id=ctrl?i:task%CL,j=id*W+w,di=ctrl?0:3*id+(cfg?2:0);
                    const Setup s{entries[w],dna[di],ctrl?id+1:0,ctrl?0:limits[cfg],ctrl?&log[j]:nullptr,shared.get()};
                    run_row(*work,out[j],s,seed+w,gap+w,w,ctrl?-1:id,cfg);
                }
            }
        }
        done=omp_get_wtime()-started;
        assert(std::fwrite(out.data(),sizeof(Row),out.size(),stdout)==out.size());
        if(ctrl)assert(std::fwrite(log.data(),sizeof(Trace),log.size(),stdout)==log.size());
    }
    std::fprintf(stderr,R"json({"nice":19,"threads":16,"stack":%lu,"omp_stack":134217728,"pool":%zu,"buffers":%zu,"entry":%zu,"row":%zu,"world":%zu,"trace":%zu,"assertions":true,"integer_policy":true,"controllers":4,"preflow_seconds":%.9f,"task_seconds":%.9f})json",
        (unsigned long)st.rlim_cur,sizeof(Pool),sizeof(Buffers),sizeof(Entry),sizeof(Row),sizeof(World),sizeof(Trace),tprep,done-tprep);
}
