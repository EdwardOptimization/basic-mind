// Phase39P-PLAN v1.1. Two physical seats. Only experience inside the juvenile is retained.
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
#include <ctime>
#include <unistd.h>
#ifdef NDEBUG
#error Assertions required
#endif
using namespace tide;
static_assert(sizeof(DNA)==80 && sizeof(Edge)==130 && sizeof(I)==2 && FAN==16 && CAP==1024 && S==6);
static_assert(std::is_trivially_copyable_v<Pool> && std::is_trivially_copyable_v<Lagoon> && sizeof(L)==8);
static_assert(sizeof(Pool)==2506808 && sizeof(Lagoon)==5512 && sizeof(Motor)==8);
static_assert(offsetof(Pool,copy)==sizeof(Cell)*CAP);
static_assert(3*256+11*128+12*(128+2*256)==9856);
constexpr int W=128,ALL_T=11264;
constexpr int caps[]={16,64,256,1024,16,1024,0};
constexpr int from_pre[]={0,1,2,-1,1,0,2,-1,0,1,2};
constexpr int signs[]={1,1,1,1,-1,-1,-1,-1,0,0,0};
constexpr int initial[]={1,-1,0};
template<class T> inline bool eq(const T& a,const T& b){return std::memcmp(&a,&b,sizeof(T))==0;}
template<class T> inline void copy_to(T& a,const T& b){std::memcpy(&a,&b,sizeof(T));}

struct Memory{L Wb[12],E[12],age;};
struct Entry{Lagoon native,base;};
struct Account{
    L executed,alive,steps,e,flow,income,loss,motor,rent,hurt,hits,absorbed,Y,Z,clip,R;
    L n0,raw_n,terminal_n,peak_n,cell_ticks,K_ticks,K_bouts,K_mask,K_pairs,thrust,accel,cap_pre,cap_post,edge_slots;
    L x,y,basin,divisions,deaths,bonded,pruned,frac,draw[6];
    Memory memory;
};
struct Water{L clock,water,boundaryV,pool[6],store[6],vent[6],drain[6],boundaryM[6],extracted[6];};
struct Diff{
    L valid,changed,first,optical,flow,force,other,noise,quantum,de,stock,sense_ticks,de_ticks,stock_ticks;
    L equal_alive,absent_equiv,trajectory_steps;
};
struct Row{
    L family,cfg,cluster,gene_index,cap,w,seed,salt,birth0,birth1,native256,first_equal,steps,living;
    L branch_count,frozen_count,fixed_slots,equal_inputs,absent_pairs,trajectory_checks,eps[6];
    Account pre[3],co[11][2],freeze[12],live[12][2][3];
    Water water[50];
    Diff diff[55];
    L collisions[11],same_basin[11],both_contact_window[11];
};
struct Trace{int32_t flow[ALL_T];uint16_t take[6][ALL_T],n[ALL_T],flags[ALL_T];};
struct Input{Sense f;int de,stock;};
struct Inputs{Input juvenile[11][128];I contact[11][128][4];};
static_assert(sizeof(Row)==ROW_BYTES && sizeof(Trace)==TRACE_BYTES && sizeof(Inputs)==INPUT_BYTES && sizeof(Input)==176);
static_assert(sizeof(Entry)==11024 && sizeof(Account)==552);
struct Observation{int take[2][6];I contact[4];};
#include "observe.hpp"

// Policy sees a delayed fibre vector, previous flow and a local clock only.
static Motor learn(Memory& m,const L y[12],int de,int t,bool fixed){
    L mean[3]={},b[12]={},score[4]={};
    for(int q=0;q<4;q++){
        L light=y[q]+y[4+q]+y[8+q];
        for(int r=0;r<3;r++){
            int j=r*4+q;
            b[j]=std::max<L>(0,L(10)*y[j]-light);
            mean[r]+=b[j];
        }
    }
    for(L &a:mean)a/=4;
    if(!fixed && t>=1){
        for(int j=0;j<12;j++)
            m.Wb[j]=std::clamp<L>(m.Wb[j]+(L(de)+BASE)*m.E[j]/1024,-1000000000LL,1000000000LL);
        for(int j=0;j<12;j++)
            m.E[j]=(L(3)*m.E[j]+b[j]-mean[j/4])/4;
    }
    Motor u{};
    if(!fixed && m.age<64){
        constexpr int star[]={0,2,1,3};
        u.lane[star[m.age/16]]=264;
    }else{
        for(int j=0;j<12;j++)score[j%4]+=m.Wb[j]*mean[j/4];
        int best=0;
        for(int q=1;q<4;q++)if(score[q]>score[best])best=q;
        if(score[best]>0)u.lane[best]=264;
    }
    return u;
}
static Motor control(Memory& m,const Sense& f,int de,int t,bool fixed){
    L y[12];
    for(int b=0;b<3;b++)for(int q=0;q<4;q++){
        auto &v=y[4*b+q];v=L(channel(f,64*b+16*q,nullptr));
        assert(v>=0 && v<=4096);
    }
    return learn(m,y,de,t,fixed);
}
static void selftest(){
    static_assert(L(-37)/1024==0 && L(-1025)/1024==-1 && L(-3)/4==0 && L(-5)/4==-1);
    L y[12]={};y[0]=16;
    Memory m{};auto z=m;
    Motor none{};
    assert(eq(learn(m,y,0,0,true),none) && eq(z,m));
    for(int i=0;i<64;i++){
        auto motor=learn(m,y,-BASE,i,false);
        assert(motor.lane[(i<16?0:i<32?2:i<48?1:3)]==264);
        if(i==0)assert(eq(m,z));
        if(i==1)assert(m.E[0]==27 && m.E[1]==-9);
        m.age++;
    }
    assert(eq(learn(m,y,0,0,false),none));
    m.E[0]=1024;m.E[1]=-1024;
    auto out=learn(m,y,1024-BASE,1,false);
    assert(out.lane[0]==264 && m.Wb[0]==1024 && m.Wb[1]==-1024);
    assert(m.E[0]==795 && m.E[1]==-777);
    m.Wb[1]=m.Wb[0];m.age=256;
    z=m;assert(learn(m,y,-20000,1,true).lane[0]==264 && eq(m,z));
    assert(learn(m,y,-20000,0,false).lane[0]==264 && eq(m,z));
    m.Wb[0]=999999999;m.Wb[1]=-999999999;
    learn(m,y,10000,1,false);
    assert(m.Wb[0]==1000000000 && m.Wb[1]==-1000000000);
    assert(std::getenv("CUDA_VISIBLE_DEVICES") && !*std::getenv("CUDA_VISIBLE_DEVICES"));
    assert(omp_get_max_threads()==16 && !omp_get_dynamic() && getpriority(PRIO_PROCESS,0)==19);
    rlimit lim;assert(getrlimit(RLIMIT_STACK,&lim)==0 && lim.rlim_cur>=64*1024*1024);
    assert(std::getenv("OMP_STACKSIZE") && std::strcmp(std::getenv("OMP_STACKSIZE"),"128M")==0);
}
struct Brain{Pool p; Memory mem;};
struct Player{
    Brain brain;
    Transit pipe;
    Account stats;
    Motor motor;
    bool ref,fixed,entered;
    int cap,offset;
};
struct State{Lagoon s;Player a[2];};
struct InputData{const Entry& world;const DNA& gene;int cfg,salt,w;};
struct Arena{
    Brain newborn[2],adult[3],juvenile[12],native_brain[2];
    State single,co[11],test[12];
    Lagoon native_scene;
};
static void clone(Brain& d,const Brain& s,bool ref,int cap){
    if(ref){copy_to(d.mem,s.mem);return;}
    assert(s.p.n>=1 && s.p.n<=cap);
    // Each worker handles one cap only. All higher storage stays zero for the process.
    std::memcpy(d.p.z,s.p.z,sizeof(Cell)*cap);
    constexpr auto at=offsetof(Pool,copy);
    std::memcpy(reinterpret_cast<char*>(&d.p)+at,reinterpret_cast<const char*>(&s.p)+at,sizeof(Pool)-at);
}
static bool exact(const Brain& a,const Brain& b,bool ref){
    return ref?eq(a.mem,b.mem):eq(a.p,b.p);
}
static void settled(Brain& dst,const Brain& src,bool ref,int cap,int age){
    clone(dst,src,ref,cap);
    if(ref){
        assert(dst.mem.age==age);
        std::memset(dst.mem.E,0,sizeof(dst.mem.E));
    }else for(int j=0;j<dst.p.n;j++)dst.p.z[j].synthesis=0;
}
static void frozen(const Player& end,const Brain& snap){
    if(end.ref){assert(eq(end.brain.mem,snap.mem));return;}
    const Pool& p=end.brain.p;const Pool& a=snap.p;
    assert(p.n==a.n && p.divisions==a.divisions && p.deaths==a.deaths && p.bonded==a.bonded && p.pruned==a.pruned);
    assert(p.muscular==a.muscular && p.sensory==a.sensory && p.created==a.created && p.lost==a.lost && p.recycled==a.recycled);
    for(int i=0;i<p.n;i++){
        const Cell &c=p.z[i],&d=a.z[i];
        assert(c.na==d.na && c.no==d.no && c.degree==d.degree && c.degree>=0 && c.degree<=FAN);
        assert(eq(c.quad,d.quad) && !c.synthesis && !d.synthesis);
        assert(eq(c.aff,d.aff) && eq(c.out,d.out) && eq(c.in,d.in));
    }
}
static void prepare(Entry& v,int seed){
    auto &n=v.native,&s=v.base;
    flood(n,{seed,4,seed^0x54dbdc4,16,1},2);
    assert(n.clock==0 && n.n==2 && n.photons==mix(U(seed)^0x720bf80cu));
    copy_to(s,n);
    for(int i=0;i<2;i++)s.a[i].e=0;
    s.photons=mix(U(seed)^0x51a7c3d9u);
    for(int t=0;t<256;t++){
        tide_step(s,true);ledger13(s,false);
        for(int i=0;i<2;i++)assert(!s.a[i].e && !s.a[i].absorbed);
        for(int k:s.extracted)assert(!k);
        for(auto& b:s.b)assert(!b.ox && !b.oy);
    }
    assert(s.clock==256);
    for(int i=0;i<2;i++){
        s.a[i]=n.a[i];const auto& a=s.a[i];
        assert(a.e==BIRTH && !a.flow && !norm2(a.v) && !norm2(a.force) && !a.aliveTicks);
        assert(!a.contacts && !a.absorbed && !a.income && !a.loss && !a.rent && !a.motor && !a.hurt);
        assert(a.ds>=1 && a.ds<=3 && a.da>=1 && a.da<=3);
    }
}
static void reset(State& v,const InputData& c,int sign,const Brain* j,const Brain* a,bool fj,bool fa,int jo,int ao){
    copy_to(v.s,c.world.base);
    assert(v.s.clock==256 && v.s.n==2 && eq(v.s.a,c.world.native.a));
    for(int k=0;k<6;k++)v.s.eps[k]=sign*c.world.native.eps[k];
    for(int i=0;i<2;i++){
        auto& pl=v.a[i];const auto* source=i?a:j;
        pl.ref=(i?c.cfg>=4:c.cfg==6);pl.fixed=i?fa:fj;
        pl.cap=pl.ref?0:i?16:caps[c.cfg];
        pl.offset=i?ao:jo;
        pl.entered=source!=nullptr;pl.pipe={};pl.stats={};pl.motor={};
        if(!source){v.s.a[i].e=0;continue;}
        assert(pl.offset>=0);
        clone(pl.brain,*source,pl.ref,pl.cap);
        auto& z=pl.stats;
        z.executed=1;
        if(pl.ref){
            for(auto value:pl.brain.mem.E)assert(!value);
        }else{
            z.n0=z.peak_n=pl.brain.p.n;
            for(int b=0;b<pl.brain.p.n;b++)assert(!pl.brain.p.z[b].synthesis);
        }
    }
    ledger13(v.s,false);
}
static Motor policy(Player& pl,const InputData& c,const Sense& f,const Animal& a,int t,int& bill){
    if(pl.ref)return control(pl.brain.mem,f,a.flow,t,pl.fixed);
    Pool &p=pl.brain.p;
    if(!pl.fixed)return tick(p,c.gene,f,a.flow,a.e,pl.cap,Intact,bill);
    const int cost=upkeep(p);
    Motor out=probe_tick({false,true,true,true},p,c.gene,f,a.flow,a.e,pl.cap,Fixed,bill);
    assert(bill==cost/2048 && p.frac==cost%2048);
    return out;
}
static inline void close_energy(const Animal& a){
    L z=L(a.income)-a.loss-L(BASE)*a.aliveTicks-a.motor-a.rent-a.hurt;
    assert(a.e>=0 && a.e-BIRTH==z+std::max<L>(0,-BIRTH-z));
    assert(pos(a.e-BIRTH)==std::max<L>(0,z));
}
static void step(State& v,const InputData& c,int t,Trace& trace,Row& r,Inputs* obs=nullptr,int co=-1){
    Lagoon& s=v.s;
    assert(s.clock==256+t);
    V u[2]={};int bill[2]={},before[2]={},abs0[2]={},gain[2]={},loss[2]={},old[6];
    for(int k=0;k<6;k++)old[k]=s.extracted[k];
    for(int i=0;i<2;i++){
        auto& a=s.a[i];auto& pl=v.a[i];before[i]=a.e;
        if(!a.e)continue;
        assert(pl.entered && a.aliveTicks==t);
        abs0[i]=a.absorbed;gain[i]=a.income;loss[i]=a.loss;
        Account& z=pl.stats;
        const int at=pl.offset+t;assert(at>=0 && at<ALL_T);
        if(t>0){
            assert(trace.flow[at-1]==a.flow && (trace.flags[at-1]&2));
            z.K_mask|=(trace.flags[at-1]>>9)&7;
            if(trace.flags[at-1]&4096){
                z.K_ticks++;
                z.K_bouts+=t==1 || !(trace.flags[at-2]&4096);
            }
        }else assert(a.e==BIRTH && !a.flow);
        const int n=pl.ref?0:pl.brain.p.n;
        if(!pl.ref)assert(n>=1 && n<=pl.cap);
        z.cell_ticks+=n;trace.n[at]=n;z.cap_pre+=n>0 && n==pl.cap;
        Sense f{};Patch scratch{};
        see(s,i,scratch,f);afferent(pl.pipe,f,a,t);
        if(t<a.ds)assert(eq(f,Sense{}));
        if(i==0 && obs)obs->juvenile[co][t]={f,a.flow,a.e};
        pl.motor=policy(pl,c,f,a,t,bill[i]);
        V raw=thrust(pl.motor);
        u[i]=efferent(pl.pipe,raw,a,t);
        if(t<a.da)assert(!norm2(u[i]));
        const int thrust_tick=norm2(raw)>0,accel_tick=norm2(scale(u[i],1,a.mass))>0;
        z.thrust+=thrust_tick;z.accel+=accel_tick;
        int action=0,after=0;
        if(pl.ref){
            assert(!bill[i]);
            for(int b=0;b<4;b++)if(pl.motor.lane[b]){
                assert(!action && pl.motor.lane[b]==264);action=b+1;
            }
        }else{
            after=pl.brain.p.n;
            assert(after>=1 && after<=pl.cap);
            z.peak_n=std::max<L>(after,z.peak_n);z.cap_post+=after==pl.cap;
        }
        assert(!trace.flags[at]);
        trace.flags[at]=1|(thrust_tick<<2)|(accel_tick<<3)|((n>0 && n==pl.cap)<<4)|
            ((after>0 && after==pl.cap)<<5)|(action<<6);
        r.living++;
    }
    Observation o{};for(auto& q:o.contact)q=-1;
    observed_advance(s,u,bill,o); // includes original ledger13(s,false)
    if(obs){
        copy_to(obs->contact[co][t],o.contact);
        if(o.contact[0]>=0){
            V x{o.contact[0],o.contact[1]},y{o.contact[2],o.contact[3]};
            r.both_contact_window[co]++;
            r.same_basin[co]+=boxof(s,x)==boxof(s,y);
            r.collisions[co]+=norm2(x-y)<sq(2*RAD);
        }
    }
    r.steps++;
    L total=0;
    for(int k=0;k<S;k++){
        assert(s.extracted[k]-old[k]==o.take[0][k]+o.take[1][k]);
        total+=s.extracted[k]-c.world.base.extracted[k];
    }
    assert(total==L(s.a[0].absorbed)+s.a[1].absorbed);
    for(int i=0;i<2;i++){
        auto& pl=v.a[i];auto& a=s.a[i];
        if(!before[i]){
            assert(!a.e && !a.flow);
            for(int x:o.take[i])assert(!x);
            continue;
        }
        if(pl.ref && !pl.fixed)pl.brain.mem.age++;
        close_energy(a);
        const int at=pl.offset+t;
        int mass=0,in=0,out=0,mask=0;
        for(int k=0;k<6;k++){
            int x=o.take[i][k];assert(x>=0 && x<=s.umax);
            trace.take[k][at]=x;pl.stats.draw[k]+=x;
            mass+=x;in+=x*pos(s.eps[k]);out+=x*pos(-s.eps[k]);
            if((k&1) && x!=o.take[i][k-1])mask|=1<<(k/2);
        }
        assert(a.absorbed-abs0[i]==mass && a.income-gain[i]==in && a.loss-loss[i]==out);
        if(!s.eps[0])assert(!a.income && !a.loss);
        assert(a.flow==a.e-before[i]);
        trace.flow[at]=a.flow;
        trace.flags[at]|=(int(a.e>0)<<1)|(mask<<9)|(int(in!=out)<<12);
    }
}
static void save_account(Account& z,const State& st,int i){
    auto& pl=st.a[i];auto& a=st.s.a[i];
    if(!pl.entered){assert(eq(z,Account{}) && !a.aliveTicks);return;}
    close_energy(a);
    z=pl.stats;z.alive=a.e>0;z.steps=a.aliveTicks;z.e=a.e;z.flow=a.flow;z.income=a.income;z.loss=a.loss;
    z.motor=a.motor;z.rent=a.rent;z.hurt=a.hurt;z.hits=a.hits;z.absorbed=a.absorbed;
    z.Y=z.e-BIRTH;z.Z=z.income-z.loss-BASE*z.steps-z.motor-z.rent-z.hurt;
    z.clip=std::max<L>(0,-BIRTH-z.Z);z.R=pos(a.e-BIRTH);
    z.x=a.p.x;z.y=a.p.y;z.basin=boxof(st.s,a.p);z.K_pairs=__builtin_popcount(unsigned(z.K_mask));
    assert(z.executed && z.steps>0 && z.steps<=st.s.clock-256);
    if(pl.ref)z.memory=pl.brain.mem;
    else{
        const Pool& p=pl.brain.p;z.raw_n=p.n;z.terminal_n=z.alive*p.n;
        z.divisions=p.divisions;z.deaths=p.deaths;z.bonded=p.bonded;z.pruned=p.pruned;z.frac=p.frac;
        assert(p.n==1+p.divisions-p.deaths);
        if(pl.fixed)z.edge_slots=18*p.n;
    }
}
static void save_water(Row& r,int j,const State& st){
    const auto& s=st.s;
    auto& b=r.water[j];assert(!b.clock);
    b.clock=s.clock;b.boundaryV=s.boundaryV;
    for(auto& box:s.b){
        b.water+=box.water;
        for(int k=0;k<6;k++)b.pool[k]+=box.m[k];
        if(box.kind==1)b.store[box.band]+=box.store;
    }
    assert(b.water==s.water0+b.boundaryV);
    for(int k=0;k<6;k++){
        b.vent[k]=s.ventOut[k];b.drain[k]=s.drainOut[k];b.boundaryM[k]=s.boundaryM[k];b.extracted[k]=s.extracted[k];
        assert(b.pool[k]+b.store[k]+b.vent[k]+b.drain[k]+b.extracted[k]==L(s.pool0[k])+s.stock0[k]);
    }
    r.branch_count++;
}
// Uninterrupted 256-tick reference path. Uses original advance, no observation wrapper.
static void native_check(Arena& buf,const InputData& c,const Brain& src,const State& last,int i,int sign,Row& r){
    if(c.w>=16)return;
    auto& s=buf.native_scene;copy_to(s,c.world.base);s.a[1-i].e=0;
    for(int k=0;k<6;k++)s.eps[k]*=sign;
    const auto& pl=last.a[i];assert(!pl.fixed);
    auto& brain=buf.native_brain[i];clone(brain,src,pl.ref,pl.cap);
    Transit pipe{};Patch film{};
    for(int t=0;t<256;t++){
        V u[2]={};int bill[2]={};auto& a=s.a[i];
        bool active=a.e>0;
        if(active){
            Sense f{};see(s,i,film,f);
            const Sense& input=afferent(pipe,f,a,t);
            Motor m=pl.ref?control(brain.mem,input,a.flow,t,false):
                tick(brain.p,c.gene,input,a.flow,a.e,pl.cap,Intact,bill[i]);
            u[i]=efferent(pipe,thrust(m),a,t);
        }
        advance(s,u,bill);
        if(active && pl.ref)brain.mem.age++;
        int draw=0;for(int value:s.extracted)draw+=value;
        assert(draw==s.a[i].absorbed);
        close_energy(s.a[i]);
    }
    assert(eq(pipe,pl.pipe) && eq(s,last.s) && exact(brain,pl.brain,pl.ref));
    r.native256++;
}
// The tail above min(cap,1+divisions) stays zero from birth. On every tick
// compare all bytes ever touched, including vacated cells, and all pool metadata.
static void twins(const State& x,const State& y,Row& r){
    auto& a=x.a[0];auto& b=y.a[0];
    assert(eq(x.s,y.s) && eq(a.pipe,b.pipe) && eq(a.motor,b.motor) && eq(a.stats,b.stats));
    if(a.ref)assert(eq(a.brain.mem,b.brain.mem));
    else{
        const Pool& p=a.brain.p;const Pool& q=b.brain.p;
        constexpr size_t at=offsetof(Pool,copy);
        assert(!std::memcmp(reinterpret_cast<const char*>(&p)+at,reinterpret_cast<const char*>(&q)+at,sizeof(Pool)-at));
        assert(!std::memcmp(p.z,q.z,lo(a.cap,1+p.divisions)*sizeof(Cell)));
    }
    r.trajectory_checks++;
}
static void difference(Diff& d,const Input x[128],const Input y[128]){
    d.first=-1;
    for(int t=0;t<128;t++){
        auto& a=x[t];auto& b=y[t];
        if(!a.stock || !b.stock)continue;
        d.valid++;
        if(eq(a,b))continue;
        if(d.first<0)d.first=t;
        d.changed++;d.sense_ticks+=!eq(a.f,b.f);
        for(int j=0;j<10;j++)for(int k=0;k<8;k++){
            L l=ab(int(a.f.x[j][k])-b.f.x[j][k]);
            if(j<6)d.optical+=l;
            else if(j==8)d.flow+=l;
            else if(j==9)d.force+=l;
            else d.other+=l;
        }
        d.noise+=a.f.noise!=b.f.noise;d.quantum+=a.f.quantum!=b.f.quantum;
        d.de+=ab(a.de-b.de);d.stock+=ab(a.stock-b.stock);
        d.de_ticks+=a.de!=b.de;d.stock_ticks+=a.stock!=b.stock;
    }
}
static bool present(const Row& r,int j){
    return from_pre[j]>=0 && r.pre[from_pre[j]].alive;
}
static void row_run(Arena& b,const InputData& c,Row& r,Trace& tr,Inputs& in,int cluster){
    const bool jr=c.cfg==6,ar=c.cfg>=4;
    const int cap=caps[c.cfg];const auto& entry=c.world;
    r.family=WORLD_ID;r.cfg=c.cfg;r.cap=cap;r.cluster=cluster;r.gene_index=jr?-1:3*cluster+2;
    r.salt=c.salt;r.seed=c.salt^0x54dbdc4;r.w=c.w;
    r.birth0=birthkey(c.salt,0);r.birth1=birthkey(c.salt,1);
    for(int k=0;k<6;k++)r.eps[k]=entry.base.eps[k];
    for(int i=0;i<2;i++){
        Brain& u=b.newborn[i];if(i?ar:jr)u.mem={};else germ(u.p,birthkey(c.salt,i));
    }
    // Stage 1. The three histories are physically unique, even when the adult is a controller.
    for(int j=0;j<3;j++){
        State& st=b.single;
        reset(st,c,initial[j],nullptr,&b.newborn[1],false,false,-1,j*256);
        for(int t=0;t<256;t++)step(st,c,t,tr,r);
        save_account(r.pre[j],st,1);save_water(r,j,st);
        native_check(b,c,b.newborn[1],st,1,initial[j],r);
        if(r.pre[j].alive)settled(b.adult[j],st.a[1].brain,ar,16,256);
    }
    // Stage 2. Restore both native bodies before disabling an absent seat.
    Sense first{};Patch film{};see(entry.base,0,film,first);
    for(int j=0;j<11;j++){
        State& v=b.co[j];
        reset(v,c,signs[j],&b.newborn[0],present(r,j)?&b.adult[from_pre[j]]:nullptr,
            false,j>=8,768+j*256,896+j*256);
        Sense raw{};see(v.s,0,film,raw);
        assert(eq(v.s.a[0],entry.native.a[0]) && v.s.photons==entry.base.photons && eq(raw,first));
        assert(birthkey(c.salt,0)==r.birth0 && exact(v.a[0].brain,b.newborn[0],jr));
        r.first_equal++;
    }
    for(int t=0;t<128;t++){
        for(int j=0;j<11;j++)step(b.co[j],c,t,tr,r,&in,j);
        for(int j=0;j<8;j++)if(j%4!=3 && !present(r,j)){
            const int solo=j/4*4+3;
            twins(b.co[j],b.co[solo],r);
            assert(eq(in.juvenile[j][t],in.juvenile[solo][t]));
        }
    }
    clone(b.juvenile[0],b.newborn[0],jr,cap);
    bool ready[12]={true};
    for(int j=0;j<11;j++){
        auto& v=b.co[j];
        for(int i=0;i<2;i++)save_account(r.co[j][i],v,i);
        save_water(r,3+j,v);
        if(j>=8 && present(r,j)){
            frozen(v.a[1],b.adult[from_pre[j]]);r.fixed_slots+=r.co[j][1].edge_slots;
        }
        ready[j+1]=r.co[j][0].alive;
        if(ready[j+1])settled(b.juvenile[j+1],v.a[0].brain,jr,cap,128);
    }
    int link[12];std::fill_n(link,12,-1);
    int z=0;
    for(int j=0;j<11;j++)for(int k=j+1;k<11;k++){
        auto& d=r.diff[z++];difference(d,in.juvenile[j],in.juvenile[k]);
        d.absent_equiv=j<8 && j%4!=3 && k==j/4*4+3 && !present(r,j);
        if(d.absent_equiv){
            assert(!d.changed && eq(r.co[j],r.co[k]) && eq(r.water[3+j],r.water[3+k]));
            assert(exact(b.co[j].a[0].brain,b.co[k].a[0].brain,jr));
            r.absent_pairs++;
        }
        d.equal_alive=ready[j+1] && ready[k+1] && !d.changed;
        if(d.equal_alive){
            assert(d.valid==128 && exact(b.juvenile[j+1],b.juvenile[k+1],jr));
            if(link[k+1]<0)link[k+1]=j+1;
            r.equal_inputs++;
        }
    }
    // Stage 3. Same physical test sign across all eleven snapshots plus birth.
    // Equal inputs form equivalence classes. Compare all trajectories with each class's first member.
    for(int test=-1;test<2;test++){
        bool fixed=test<0;int sign=fixed?0:1-2*test;
        for(int j=0;j<12;j++)if(ready[j]){
            reset(b.test[j],c,sign,&b.juvenile[j],nullptr,fixed,false,
                  fixed?3584+128*j:5120+512*j+256*test,-1);
            if(jr)assert(b.test[j].a[0].brain.mem.age==(j?128:0));
        }
        for(int t=0;t<(fixed?128:256);t++){
            for(int j=0;j<12;j++)if(ready[j]){
                State& v=b.test[j];step(v,c,t,tr,r);
                if(link[j]>=0)twins(v,b.test[link[j]],r);
                if(!fixed && (t==63 || t==127 || t==255)){
                    int time=t==63?0:t==127?1:2;
                    save_account(r.live[j][test][time],v,0);
                }
            }
        }
        for(int j=0;j<12;j++)if(ready[j]){
            auto& v=b.test[j];
            if(link[j]>=0)assert(exact(v.a[0].brain,b.test[link[j]].a[0].brain,jr));
            if(fixed){
                frozen(v.a[0],b.juvenile[j]);
                save_account(r.freeze[j],v,0);save_water(r,14+j,v);
                r.fixed_slots+=r.freeze[j].edge_slots;r.frozen_count++;
                if(!j && jr)assert(!r.freeze[j].thrust);
            }else{
                save_water(r,26+2*j+test,v);
                native_check(b,c,b.juvenile[j],v,0,sign,r);
            }
        }
    }
    z=0;
    for(int j=0;j<11;j++)for(int k=j+1;k<11;k++){
        auto& d=r.diff[z++];
        if(d.equal_alive || d.absent_equiv){
            assert(eq(r.freeze[j+1],r.freeze[k+1]) && eq(r.live[j+1],r.live[k+1]));
            d.trajectory_steps=d.equal_alive?640:0;
        }
    }
    L score0=0,score7=0;
    for(int k=0;k<S;k++){
        score0+=r.eps[k]*r.freeze[0].draw[k];
        score7-=r.eps[k]*r.freeze[0].draw[k];
    }
    assert(score0+score7==0);
    assert(r.native256==(c.w<16?3+2*r.frozen_count:0));
    assert(r.steps==2176+r.frozen_count*640 && r.steps<=9856);
    assert(r.branch_count==14+3*r.frozen_count && r.first_equal==11);
}
template<class T> static void write_vec(const std::vector<T>& a){
    assert(std::fwrite(a.data(),sizeof(T),a.size(),stdout)==a.size());
}
static double mono(){
    timespec t;assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);return t.tv_sec+t.tv_nsec*1e-9;
}
int main(int argc,char** argv){
    assert(argc==5);
    const int base=std::atoi(argv[1]),cfg=std::atoi(argv[2]),stage=std::atoi(argv[3]);
    const double deadline=std::atof(argv[4]);
    const double start=mono();
    assert(stage==0 || stage==1);
    assert(cfg>=-1 && cfg<7 && base%128==0 && start<deadline);
    if(stage==1){
        struct stat st{};
        assert(stat("../../RECHECK_LOCK.json",&st)==0 && S_ISREG(st.st_mode) && (st.st_mode&0777)==0444);
        assert(base==(WORLD_ID==18?378000000:378250112));
    }else assert(base==(WORLD_ID==18?377500032:377750016));
    selftest();
    std::vector<Entry> entry(W);
    int rows=0;
    if(cfg<0){
        #pragma omp parallel for schedule(static)
        for(int w=0;w<W;w++){
            assert(omp_get_num_threads()==16);
            prepare(entry[w],base+w);
        }
        write_vec(entry);
    }else{
        assert(std::fread(entry.data(),sizeof(Entry),W,stdin)==W && std::fgetc(stdin)==EOF);
        DNA genes[36]{};FILE* file=std::fopen("genes.bin","rb");
        assert(file && std::fread(genes,sizeof(DNA),36,file)==36 && std::fgetc(file)==EOF);
        assert(std::fclose(file)==0);
        const int count=cfg==6?1:12;
        std::vector<Row> r(W);
        std::vector<Trace> tr(W);
        std::vector<Inputs> inputs(W);
        DNA blank{};
        #pragma omp parallel
        {
            assert(omp_get_num_threads()==16 && !omp_get_dynamic());
            auto buf=std::make_unique<Arena>();
            for(int id=0;id<count;id++){
                #pragma omp for schedule(dynamic,1)
                for(int w=0;w<W;w++){
                    if(mono()>=deadline)std::_Exit(124);
                    std::memset(&r[w],0,sizeof(Row));
                    std::memset(&tr[w],0,sizeof(Trace));
                    std::memset(&inputs[w],0,sizeof(Inputs));
                    const DNA& gene=cfg==6?blank:genes[3*id+2];
                    InputData c{entry[w],gene,cfg,(base+w)^0x54dbdc4,w};
                    row_run(*buf,c,r[w],tr[w],inputs[w],cfg==6?-1:id);
                }
                #pragma omp single
                {
                    write_vec(r);write_vec(tr);write_vec(inputs);
                    rows+=W;
                }
            }
        }
    }
    assert(std::fflush(stdout)==0);
    std::fprintf(stderr,"{\"world\":%d,\"config\":%d,\"rows\":%d,\"threads\":16,\"nice\":19,\"dynamic\":false,\"seconds\":%.9f,\"pool_bytes\":%zu,\"arena_bytes_per_thread\":%zu,\"assertions\":true,\"controller_unit\":true}\n",WORLD_ID,cfg,rows,mono()-start,sizeof(Pool),sizeof(Arena));
}
