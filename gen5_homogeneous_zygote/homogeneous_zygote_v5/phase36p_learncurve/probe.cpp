// Phase36P-PLAN v1.2. Inputs to branches are const. No selection.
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
struct Value {
    L eight_drift,eight_geom,eight_m[3],twentyfour_1cue,eight_max1,eight_bit,eight_3cue,eight_taste1,tied,flip_any;
    L argmax[8],disjoint[3];
};
struct Oracle {World world;Account a[5][8];L first_take[S],x1,y1,taste[8];Value value[2];};
struct Entry {Lagoon native,base,clean;};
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
static void ladder(Oracle& o,int j){
    Value& v=o.value[j];
    auto y=[&](int a,int h){const Account& b=o.a[a][h];return j?b.Z:b.Y;};
    constexpr L low=-(1LL<<52);
    v.eight_geom=v.eight_bit=v.eight_max1=low;
    for(int a=0;a<5;++a){
        L sum=0;for(int h=0;h<8;h++)sum+=y(a,h);
        if(!a)v.eight_drift=sum;
        v.eight_geom=std::max(v.eight_geom,sum);
        for(int b=0;b<5;b++){
            L bits=0;for(int h=0;h<8;h++)bits+=std::max(y(a,h),y(b,h));
            v.eight_bit=std::max(v.eight_bit,bits);
        }
    }
    for(int h=0;h<8;h++){
        L best=low;
        for(int a=0;a<5;a++)best=std::max(best,y(a,h));
        v.eight_3cue+=best;
        for(int a=0;a<5;a++)if(y(a,h)==best)v.argmax[h]|=1<<a;
        assert(v.argmax[h]);v.tied+=bool(v.argmax[h]&(v.argmax[h]-1));
    }
    for(int m=0;m<3;m++){
        for(int bit=0;bit<2;bit++){
            L best=low;
            for(int a=0;a<5;++a){
                L sum=0;for(int h=0;h<8;h++)if(((h>>m)&1)==bit)sum+=y(a,h);
                best=std::max(best,sum);
            }
            v.eight_m[m]+=best;
        }
        v.twentyfour_1cue+=v.eight_m[m];v.eight_max1=std::max(v.eight_max1,v.eight_m[m]);
        for(int h=0;h<8;h++)if(!(h&(1<<m)))v.disjoint[m]+=!(v.argmax[h]&v.argmax[h^(1<<m)]);
    }
    for(int g=-1;g<=1;g++){
        L best=low;
        for(int a=0;a<5;a++){
            L sum=0;for(int h=0;h<8;h++)if(o.taste[h]==g)sum+=y(a,h);
            best=std::max(best,sum);
        }
        v.eight_taste1+=best;
    }
    int common=31;for(auto b:v.argmax)common&=b;
    v.flip_any=!common;assert(v.flip_any==(v.eight_3cue>v.eight_geom));
    
    assert(v.eight_geom<=v.eight_bit && v.eight_bit<=v.eight_3cue);
    assert(v.eight_geom<=v.eight_taste1 && v.eight_taste1<=v.eight_3cue);
}
static void oracle(const Entry& e,Oracle& o,Lagoon& s){
    for(int a=0;a<5;++a)for(int h=0;h<8;++h){
        copy_to(s,e.base);signs(s,e.native,h);Animal& z=s.a[0];
        Transit pipe{};Motor m{};if(a)m.lane[a-1]=264;
        for(int t=0;t<128 && z.e>0;t++){
            V u=efferent(pipe,thrust(m),z,t);int rent=0;advance(s,&u,&rent);
            if(!t){
                assert(!u.x&&!u.y);
                if(!a && !h){
                    o.x1=z.p.x;o.y1=z.p.y;
                    for(int k=0;k<6;k++)o.first_take[k]=s.extracted[k];
                }
                assert(z.p.x==o.x1 && z.p.y==o.y1);
                for(int k=0;k<6;k++)assert(o.first_take[k]==s.extracted[k]);
                L g=(z.income>z.loss)-(z.income<z.loss);
                if(!a)o.taste[h]=g;
                assert(o.taste[h]==g);
            }
        }
        account(o.a[a][h],e.base,s);
        assert(!z.rent && s.clock==256+z.aliveTicks);
    }
    ladder(o,0);ladder(o,1);
}
static void clone(Pool& dst,const Pool& src,int cap){
    static_assert(offsetof(Pool,copy)==CAP*sizeof(Cell));
    assert(src.n>=1 && src.n<=cap);
    if(cap==CAP){copy_to(dst,src);return;}
    std::memcpy(dst.z,src.z,cap*sizeof(Cell));
    constexpr size_t at=offsetof(Pool,copy);
    std::memcpy(reinterpret_cast<char*>(&dst)+at,reinterpret_cast<const char*>(&src)+at,sizeof(Pool)-at);
}
constexpr int W=128,CL=12,MAX_TICKS=13568;
constexpr int times5[]={16,32,64,128,256};
constexpr int limits[]={16,16,16,64,256,1024};
constexpr int gen[]={0,16,31,31,31,31};
static_assert(MAX_TICKS==9*256+8*64+84*128);
struct Branch {
    Account a;
    L alive,raw_n,peak_n,at_cap_pre,at_cap_post,K_ticks,K_bouts,K_pairs,K_mask,dx32,dy32,accel32,thrust,accel;
    L flow,synthesis,settled_sum,settled_nonzero,edge_slots,memory[13];
};
struct Row {
    L world_id,w,seed,salt,gap_seed,agent,cluster,cfg,generation,cap,birth_key,x0,y0;
    L native_checks,snapshot_checks,gap_checks,entry_resets,eps[6];
    Branch exp[5][9],gap[8],frozen[54],live[30];
    L eight_F[6][3],twentyfour_F_1pair[6],two_U[5][3],two_U_all[5][3];
    uint16_t exp_take[9][256][6];
    uint8_t exp_flags[9][256],gap_flags[8][64],frozen_flags[54][128],live_flags[30][128];
};
struct Trace {int32_t flow[MAX_TICKS];uint8_t action[MAX_TICKS];};
static_assert(sizeof(Entry)==ENTRY_BYTES && sizeof(Oracle)==ORACLE_BYTES && sizeof(Trace)==TRACE_BYTES);
static_assert(sizeof(Account)==432 && sizeof(Branch)==688 && sizeof(Row)==ROW_BYTES);
static_assert(sizeof(Pool)==2506808 && sizeof(Lagoon)==5512 && sizeof(Motor)==8);
struct Memory { L value,Q[4];int32_t E[4],prev[4]; };
struct Agent {Pool p;Memory mem;};
struct State {Agent brain;Lagoon scene;Transit pipe;};
struct Buffers {Agent birth,snap,gap_snap;State path,run,hold,independent;};
struct Setup {
    const Entry& e;const DNA& dna;
    int controller,cap;
    Trace* trace;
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
// There is no scene or body handle in the controller interface.
static Motor simple(Memory& m,int type,const Sense&,int de,int t,bool fixed){
    Motor u{};
    if(type==1){
        if(!fixed && t>=1)m.value=std::clamp<L>(m.value+de+BASE,-1000000,1000000);
        u.lane[0]=(fixed?m.value>0:m.value>=0)?264:0;
    }else{
        assert(type==2);
        if(fixed){
            int best=0;
            for(int q=1;q<4;q++)if(m.Q[q]>m.Q[best])best=q;
            if(m.Q[best]>0)u.lane[best]=264;
        }else{
            if(t>=1){
                L r=L(de)+BASE;
                for(int q=0;q<4;q++)m.Q[q]=std::clamp<L>(m.Q[q]+r*m.E[q]/256,-1000000000,1000000000);
                for(int q=0;q<4;q++)m.E[q]=(3*m.E[q]+m.prev[q])/4;
            }
            int q=t<64?(t/16)&3:t<192?((t-64)/32)&3:((t-192)/16)&3;
            u.lane[q]=264;
            for(int j=0;j<4;j++)m.prev[j]=u.lane[j];
        }
    }
    return u;
}
static void initialize_state(State& dst,const Agent& in,const Lagoon& base,int h,const Setup& s,Branch* log){
    duplicate(dst.brain,in,s);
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
    int peak,pre,post,K_ticks,K_bouts,K_mask,dx,dy,accel32,thrust,accel;
};
static constexpr Flags Frozen{false,true,true,true},Neutral{false,false,false,true};
template<bool fixed,bool blank>
static inline void step(State& dst,const Setup& s,const Lagoon& base,int t,uint8_t* flags,int offset,Stats& u,uint16_t* uptake=nullptr){
    auto& pool=dst.brain.p;auto& scene=dst.scene;auto& a=scene.a[0];
    int previous=a.e,inc=a.income,cost=a.loss,bill=0;
    V applied{};uint8_t flag=0;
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
        const Sense& input=afferent(dst.pipe,raw,a,t);
        Motor m{};
        if(s.controller){
            m=simple(dst.brain.mem,s.controller,input,a.flow,t,fixed);
            for(int q=0;q<4;q++)if(m.lane[q])s.trace->action[offset+t]=q+1;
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
        if(norm2(cmd)>0){u.thrust++;flag|=32;}
        if(norm2(scale(applied,1,a.mass))>0){u.accel++;flag|=16;u.accel32+=t<32;}
    }
    if constexpr(fixed)probe_advance(Frozen,scene,&applied,&bill);
    else if constexpr(blank)probe_advance(Neutral,scene,&applied,&bill);
    else advance(scene,&applied,&bill);
    assert(a.flow==a.e-previous);
    if(s.controller){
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
        z.memory[0]=m.value;
        for(int j=0;j<4;j++){z.memory[1+j]=m.Q[j];z.memory[5+j]=m.E[j];z.memory[9+j]=m.prev[j];}
    }
    z.peak_n=u.peak;z.at_cap_pre=u.pre;z.at_cap_post=u.post;
    z.K_ticks=u.K_ticks;z.K_bouts=u.K_bouts;z.K_mask=u.K_mask;z.K_pairs=__builtin_popcount(u.K_mask);
    z.dx32=u.dx;z.dy32=u.dy;z.accel32=u.accel32;z.accel=u.accel;z.thrust=u.thrust;
}
static constexpr int G_OFF=2304,F_OFF=2816,L_OFF=9728;
static_assert(L_OFF+30*128==MAX_TICKS);
template<bool fixed> static void test(Buffers& b,Row& r,const Setup& s,const Agent& snap,int id,int h){
    assert(id>=0 && id<(fixed?54:30));
    Branch& z=fixed?r.frozen[id]:r.live[id];
    assert(!z.a.executed && (fixed || h==0 || h==7));
    uint8_t* tap=fixed?r.frozen_flags[id]:r.live_flags[id];
    int offset=(fixed?F_OFF:L_OFF)+id*128;
    auto& state=b.run;
    const auto& base=s.e.base;
    initialize_state(state,snap,base,fixed?0:h,s,&z);
    r.entry_resets++;
    Stats u{};
    for(int t=0;t<128;t++)step<fixed,false>(state,s,base,t,tap,offset,u);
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
    assert(h<8 && r.exp[4][h].alive);
    auto& clean=s.e.clean;
    auto& z=r.gap[h];auto& path=b.hold;
    initialize_state(path,b.snap,clean,-1,s,&z);
    r.entry_resets++;
    Stats u{};
    for(int g=0;g<64;g++){
        step<false,false>(path,s,clean,g,r.gap_flags[h],G_OFF+h*64,u);
        zero_clean(path.scene);
    }
    assert(path.scene.clock==112);
    record(z,path,s,clean,u,false);
    if(!z.alive)return;
    duplicate(b.gap_snap,path.brain,s);
    test<true>(b,r,s,b.gap_snap,46+h,h);
    if(h==0 || h==7)live_two(b,r,s,b.gap_snap,26+2*(h/7));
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
            Motor m=s.controller?simple(state.brain.mem,s.controller,raw,a.flow,t,false):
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
    for(int j=0;j<5;j++){
        for(;t<times5[j];t++){
            if(h==8)step<false,true>(path,s,s.e.base,t,r.exp_flags[h],h*256,u,r.exp_take[h][t]);
            else step<false,false>(path,s,s.e.base,t,r.exp_flags[h],h*256,u,r.exp_take[h][t]);
        }
        assert(path.scene.clock==256+times5[j]);
        auto& mark=r.exp[j][h];
        record(mark,path,s,s.e.base,u,h==8);
        if(!mark.alive)continue;
        duplicate(b.snap,path.brain,s);
        test<true>(b,r,s,b.snap,h==8?1+j:6+8*j+h,h);
        if(j>0 && (h==0 || h==7 || h==8)){
            int id=2+6*(j-1)+(h==8?4:2*(h/7));
            live_two(b,r,s,b.snap,id);
        }
        if(j==4 && h!=8)interval(b,r,s,h);
        exact(b.snap,path.brain,s);
        r.snapshot_checks++;
    }
    if(r.w<16)native_check(b,r,s,h);
}
static void signed_effects(Row& r){
    for(int j=0;j<6;j++){
        const auto* f=r.frozen+6+8*j;
        for(int m=0;m<3;m++){
            int k=2*m;
            for(int a=0;a<8;a++){
                if(a&(1<<m))continue;
                int b=a^(1<<m);
                const auto &p=f[a].a,&q=f[b].a;
                if(p.executed && q.executed)
                    r.eight_F[j][m]+=r.eps[k]*(p.draw[k]-p.draw[k+1]-q.draw[k]+q.draw[k+1]);
            }
            r.twentyfour_F_1pair[j]+=r.eight_F[j][m];
        }
    }
    L Account::*keys[3]={&Account::Y,&Account::Z,&Account::clip};
    for(int j=0;j<5;j++){
        const auto* l=r.live+2+j*6;
        assert(l[0].a.executed==l[1].a.executed && l[2].a.executed==l[3].a.executed);
        for(int k=0;k<3;k++){
            auto key=keys[k];
            L all=l[0].a.*key-l[1].a.*key-l[2].a.*key+l[3].a.*key;
            r.two_U_all[j][k]=all;
            r.two_U[j][k]=(l[0].a.executed && l[2].a.executed)?all:0;
        }
        assert(r.two_U[j][0]==r.two_U[j][1]+r.two_U[j][2]);
    }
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
    test<true>(b,r,s,b.birth,0,0);
    live_two(b,r,s,b.birth,0);
    for(int h=0;h<9;h++)expose(b,r,s,h);
    signed_effects(r);
    assert(r.native_checks==(w<16?9:0));
}
static void test_integer_policy(){
    assert(L(-37)/256==0 && L(-257)/256==-1);
    Memory m{}; Sense none{};
    auto u=simple(m,1,none,1,0,true);assert(!norm2(thrust(u)));
    u=simple(m,1,none,1,0,false);assert(u.lane[0]==264 && !m.value);
    u=simple(m,1,none,-62,1,false);assert(!norm2(thrust(u)) && m.value==-11);
    m={};m.Q[1]=m.Q[3]=2;
    assert(simple(m,2,none,0,1,true).lane[1]==264);
    m={};int h[4]={};
    for(int t=0;t<256;t++){
        Motor v=simple(m,2,none,-52,t,false);
        for(int i=0;i<4;i++)h[i]+=(v.lane[i]==264);
        if(t==1)assert(m.E[0]==66 && !m.Q[0]);
        if(t==2)assert(!m.Q[0]);
    }
    for(auto x:h)assert(x==64);
}
int main(int argc,char**argv){
    assert(argc==5 && getpriority(PRIO_PROCESS,0)==19);
    struct rlimit st{};assert(!getrlimit(RLIMIT_STACK,&st) && st.rlim_cur>=64UL*1024*1024);
    assert(!std::strcmp(std::getenv("OMP_STACKSIZE"),"128M") && !std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),""));
    struct stat meta{};assert(!stat("../../CPU_START.json",&meta) && (meta.st_mode&0777)==0444);
    int seed=std::atoi(argv[2]),gap=std::atoi(argv[3]),cfg=std::atoi(argv[4]);
    const bool dev=seed==(WORLD_ID==18?809000192:811000064);
    if(!dev){
        assert(!stat("../../RECHECK_LOCK.json",&meta) && (meta.st_mode&0777)==0444);
        assert(seed==(WORLD_ID==18?833000192:882000128) && gap==(WORLD_ID==18?881000192:892000000));
    }else assert(gap==(WORLD_ID==18?810000128:813000192));
    assert(omp_get_max_threads()==16 && !omp_get_dynamic());
    test_integer_policy();
    std::vector<Entry> entries(W);
    double started=omp_get_wtime(),tprep=0,done=0;
    if(!std::strcmp(argv[1],"oracle")){
        assert(cfg==-1);
        std::vector<Oracle> out(W);
        #pragma omp parallel num_threads(16)
        {
            assert(omp_get_num_threads()==16 && getpriority(PRIO_PROCESS,0)==19);
            auto scratch=std::make_unique<Lagoon>();
            #pragma omp for schedule(dynamic,1)
            for(int w=0;w<W;w++){
                prepare(entries[w],out[w].world,seed+w,w,*scratch);
                clean_entry(entries[w],gap+w,(seed+w)^0x54dbdc4);
            }
        }
        tprep=omp_get_wtime()-started;
        #pragma omp parallel num_threads(16)
        {
            auto scratch=std::make_unique<Lagoon>();
            #pragma omp for schedule(dynamic,1)
            for(int w=0;w<W;w++)oracle(entries[w],out[w],*scratch);
        }
        done=omp_get_wtime()-started;
        assert(std::fwrite(out.data(),sizeof(Oracle),W,stdout)==W);
        assert(std::fwrite(entries.data(),sizeof(Entry),W,stdout)==W);
    }else{
        bool ctrl=!std::strcmp(argv[1],"simple");
        assert((ctrl && cfg==-1) || (!std::strcmp(argv[1],"bio") && cfg>=0 && cfg<6));
        assert(std::fread(entries.data(),sizeof(Entry),W,stdin)==W && std::fgetc(stdin)==EOF);
        DNA dna[36]{};
        if(!ctrl){
            FILE* file=std::fopen("genes.bin","rb");
            assert(file && std::fread(dna,80,36,file)==36 && std::fgetc(file)==EOF);std::fclose(file);
        }
        int nrows=(ctrl?2:CL)*W;
        std::vector<Row> out(nrows);
        std::vector<Trace> log(ctrl?nrows:0);
        #pragma omp parallel num_threads(16)
        {
            assert(omp_get_num_threads()==16 && getpriority(PRIO_PROCESS,0)==19);
            auto work=std::make_unique<Buffers>();
            #pragma omp for schedule(dynamic,1)
            for(int task=0;task<nrows;task++){
                int groups=ctrl?2:CL;
                int w=task/groups,id=task%groups,j=id*W+w;
                int di=ctrl?0:3*id+std::min(cfg,2);
                const Setup s{entries[w],dna[di],ctrl?id+1:0,ctrl?0:limits[cfg],ctrl?&log[j]:nullptr};
                run_row(*work,out[j],s,seed+w,gap+w,w,ctrl?-1:id,cfg);
            }
        }
        done=omp_get_wtime()-started;
        assert(std::fwrite(out.data(),sizeof(Row),out.size(),stdout)==out.size());
        if(ctrl)assert(std::fwrite(log.data(),sizeof(Trace),log.size(),stdout)==log.size());
    }
    std::fprintf(stderr,R"json({"nice":19,"threads":16,"stack":%lu,"omp_stack":134217728,"pool":%zu,"buffers":%zu,"entry":%zu,"row":%zu,"oracle":%zu,"trace":%zu,"assertions":true,"preflow_seconds":%.9f,"task_seconds":%.9f})json",
        (unsigned long)st.rlim_cur,sizeof(Pool),sizeof(Buffers),sizeof(Entry),sizeof(Row),sizeof(Oracle),sizeof(Trace),tprep,done-tprep);
}
