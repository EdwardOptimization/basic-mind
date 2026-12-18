// Pairs are evaluated from two independently germinated arenas. Only the focal
// argument of advance changes, after efferent has already updated its buffer.
#include "observer.hpp"
#include <sys/resource.h>
#include <cstddef>
#include <type_traits>
#include <array>
#include <cstdlib>
#include <vector>
#ifdef NDEBUG
#error assertions required
#endif
static_assert(BIRTH==41000 && BASE==51 && CAP==1024 && T==768 && S==6 && NV==49);
static_assert(sizeof(DNA)==80 && sizeof(Ledger)==56 && sizeof(Output)==233*8);
// Byte-compatible 23E F1a layout.
struct Seat {
    L cap,key,x,y,mass,drag,ds,da,eye,limb,cell_ticks,peak_n;
    L commanded_thrust_ticks,peak_mount,peak_reach,end_mount,end_reach,commanded_accel_ticks;
    L ledger[14];
};
struct Game {
    L seed,salt,ticks,photons,water0,water,net_water;
    L eps[S],initial_pool[S],initial_store[S],pool[S],store[S],vent_out[S],drain_out[S],draw[S];
    Seat seat[4];
};
struct Tail {L applied_accel_ticks,Z,negative_part,x,y,vx,vy,fx,fy,flow;};
struct Arm {Game game; Output solo; Tail tail[4]; int basins[NV][S+2];};
struct Pair {L pkg,panel,cap,island,w,focal,prefix_equal_ticks,terminal_checked,compared_bytes;Arm arm[2];};
struct Event {Motor m;V thrust0,u_raw,acceleration;int charge;};
struct MatchArena {
    Pool p[4];Lagoon s;Transit pipes[4];Patch scratch[4];Event events[4];
    int initial,streak,early_e,previous_income,last_pool;
    Snapshot snap;
};
static_assert(std::is_trivially_copyable_v<MatchArena> && std::is_standard_layout_v<Pool>);
static_assert(sizeof(Seat)==32*8 && sizeof(Game)==183*8 && sizeof(Pair)==PAIR_BYTES);

static void begin(MatchArena& a,Arm& r,int id,int n,int f,int ceiling){
    // Indices beyond cap cannot be active. Clear even the unused tail of each scheduled pool.
    std::memset(a.p,0,sizeof(Pool)*n);
    std::memset(&a.s,0,sizeof(a.s));std::memset(a.pipes,0,sizeof(a.pipes));
    std::memset(a.events,0,sizeof(a.events));
    Game& g=r.game;g.seed=id;g.salt=id^0x54dbdc4;
    flood(a.s,{id,4,int(g.salt),n==1?ceiling:16,1},n);
    g.photons=a.s.photons;
    for(int i=0;i<n;i++){
        const Animal& x=a.s.a[i];Pool& p=a.p[i];
        U key=birthkey(g.salt,i);
        germ(p,key);
        assert(x.e==BIRTH && p.n==1 && p.z[0].degree==0);
        Seat& v=g.seat[i];
        v=Seat{i==f?ceiling:16,key,x.p.x,x.p.y,x.mass,x.drag,x.ds,x.da,x.eye,x.limb,0,p.n};
        wiring_health(p,v.peak_mount,v.peak_reach);
    }
    if(n==1){
        L* z=r.solo.a;auto& v=g.seat[0];
        z[seed]=id;z[level]=4;z[cap]=ceiling;z[cut]=Intact;z[env]=1;z[old]=LEGACY;
        z[ds]=v.ds;z[da]=v.da;z[opposite]=(v.eye^v.limb)>>16;
        z[x0]=v.x;z[spawn_y]=v.y;z[mass0]=v.mass;z[drag0]=v.drag;
        z[eye0]=v.eye;z[limb0]=v.limb;z[key0]=v.key;
        z[peak]=1;z[peak_mount]=v.peak_mount;z[peak_reach]=v.peak_reach;
        a.initial=a.early_e=BIRTH;a.streak=a.previous_income=0;a.last_pool=boxof(a.s,a.s.a[0].p);
    }
}
static inline void solo_post(MatchArena& state,L* z,int t){
    const auto& s=state.s;const auto& a=s.a[0];
    auto& last_pool=state.last_pool;auto& streak=state.streak;auto& initial=state.initial;
    auto& previous_income=state.previous_income;auto& early_e=state.early_e;
    // Read-only observation statements copied verbatim from 23E.
    #include "post.inc"
}
static bool step(MatchArena& h,Arm& r,const DNA& gene,int f,int t,bool drift){
    auto& s=h.s;
    const bool solo=s.n==1;
    int charge[4]={};V u_applied[4]={};bool any_live=false;
    L* z=r.solo.a;
    for(int i=0;i<s.n;i++){
        auto& a=s.a[i];
        Event& ev=h.events[i];ev=Event{};
        if(!a.e)continue;
        any_live=true;
        Seat& v=r.game.seat[i];Pool& p=h.p[i];
        v.cell_ticks+=p.n;
        bool probe=solo && (t&15)==15;
        if(solo){
            z[cells]+=p.n;z[blockN+t/96]+=p.n;z[edges]+=p.bonded-p.pruned;
            z[hidden]+=p.n-used_sites(p.sensory);z[ports]+=used_sites(p.sensory);
        }
        Sense field;see(s,i,h.scratch[i],field);
        const Sense& input=afferent(h.pipes[i],field,a,t);
        if(probe){sample(p,z,Intact);take(p,h.snap);}
        int died=p.deaths,pruned=p.pruned;
        Motor m=tick(p,gene,input,a.flow,a.e,int(v.cap),Intact,charge[i]);
        if(probe && died==p.deaths && pruned==p.pruned)changes(p,h.snap,z);
        assert(p.n>=1 && p.n<=v.cap);
        if(p.n>v.peak_n){
            v.peak_n=p.n;wiring_health(p,v.peak_mount,v.peak_reach);
        }
        V thrust0=thrust(m);
        V u_raw=efferent(h.pipes[i],thrust0,a,t);
        v.commanded_thrust_ticks+=norm2(thrust0)>0;
        v.commanded_accel_ticks+=norm2(scale(u_raw,1,a.mass))>0;
        u_applied[i]=(drift && i==f)?V{0,0}:u_raw;
        V acc=scale(u_applied[i],1,a.mass);
        r.tail[i].applied_accel_ticks+=norm2(acc)>0;
        ev={m,thrust0,u_raw,acc,charge[i]};
        if(solo){
            z[max_force]=hi(z[max_force],norm(thrust0));
            mark(z[brainhash],U(p.n+charge[i]*2048));
            mark(z[brainhash],U(m.lane[0]+m.lane[1]*512+m.lane[2]*262144)^U(m.lane[3])*7147);
            z[thrust_ticks]=v.commanded_thrust_ticks;z[accel_ticks]=v.commanded_accel_ticks;
            z[peak]=v.peak_n;z[peak_mount]=v.peak_mount;z[peak_reach]=v.peak_reach;
            if(t<96)z[initial_rate]+=norm(thrust0);
            if(t>=T-96)z[terminal_rate]+=norm(thrust0);
        }
    }
    if(!solo && !any_live)return false;
    if(solo)inlet_sample(s,z);
    advance(s,u_applied,charge); // Includes ledger13(s,false) for each physical step.
    L gap=0;
    for(int i=0;i<s.n;i++){
        const Animal& a=s.a[i];
        assert(a.income+a.loss==a.absorbed);
        gap+=a.absorbed;
    }
    for(int m:s.extracted)gap-=m;
    assert(gap==0 && s.clock==t+1);
    if(solo)solo_post(h,z,t);
    return true;
}
static void finish_arm(MatchArena& h,Arm& r){
    auto& s=h.s;auto& g=r.game;
    g.ticks=s.clock;g.water0=s.water0;g.net_water=s.boundaryV;
    for(int j=0;j<NV;j++){
        const auto& b=s.b[j];
        r.basins[j][0]=b.water;r.basins[j][1]=b.store;
        g.water+=b.water;
        if(b.kind==1)g.store[b.band]+=b.store;
        for(int k=0;k<S;k++){r.basins[j][k+2]=b.m[k];g.pool[k]+=b.m[k];}
    }
    assert(g.water==g.water0+g.net_water);
    for(int k=0;k<S;k++){
        g.eps[k]=s.eps[k];g.initial_pool[k]=s.pool0[k];g.initial_store[k]=s.stock0[k];
        g.vent_out[k]=s.ventOut[k];g.drain_out[k]=s.drainOut[k];g.draw[k]=s.extracted[k];
        assert(g.initial_pool[k]+g.initial_store[k]==g.pool[k]+g.store[k]+g.vent_out[k]+g.drain_out[k]+g.draw[k]);
    }
    for(int i=0;i<s.n;i++){
        const Animal& a=s.a[i];const Pool& p=h.p[i];Seat& v=g.seat[i];
        assert(p.n==1+p.divisions-p.deaths);
        wiring_health(p,v.end_mount,v.end_reach);
        Ledger y=finish(a,p);
        int ledger[14];std::memcpy(ledger,&y,sizeof y);
        for(int k=0;k<14;k++)v.ledger[k]=ledger[k];
        L net=L(a.income)-a.loss-51LL*a.aliveTicks-a.motor-a.rent-a.hurt;
        L floor=std::max(-net,L(0));
        assert(y.surplus==std::max(net,L(0)) && y.surplus==net+floor && a.e==std::max(BIRTH+net,L(0)));
        r.tail[i]={r.tail[i].applied_accel_ticks,net,floor,a.p.x,a.p.y,a.v.x,a.v.y,a.force.x,a.force.y,a.flow};
    }
    if(s.n==1){
        auto& a=s.a[0];auto& p=h.p[0];L* z=r.solo.a;
        int early_e=h.early_e;
        Budget start{};start.v=s.water0;
        for(int k=0;k<S;k++)start.m[k]=s.pool0[k];
        constexpr int intervention=Intact;
        #include "final.inc"
    }
}
template<class T0>
static void same(const T0& a,const T0& b,L& bytes){
    assert(!std::memcmp(&a,&b,sizeof(T0)));bytes+=sizeof(T0);
}
static void check_equal(const MatchArena& a,const MatchArena& b,const Pair& r,L& bytes,bool terminal){
    same(a.s,b.s,bytes);same(a.pipes,b.pipes,bytes);same(a.events,b.events,bytes);
    for(int i=0;i<a.s.n;i++){
        const Pool& x=a.p[i];const Pool& y=b.p[i];
        constexpr size_t off=offsetof(Pool,copy);
        static_assert(off==sizeof(Cell)*CAP);
        size_t len=terminal?off:size_t(r.arm[0].game.seat[i].peak_n)*sizeof(Cell);
        assert(!std::memcmp(x.z,y.z,len));
        assert(!std::memcmp(reinterpret_cast<const char*>(&x)+off,reinterpret_cast<const char*>(&y)+off,sizeof(Pool)-off));
        bytes+=len+sizeof(Pool)-off;
    }
    same(r.arm[0],r.arm[1],bytes);
}
static void run(const DNA& gene,int panel_id,int ceiling,int base,int island,int w,MatchArena* h,Pair& r){
    r.pkg=PACKAGE_ID;r.panel=panel_id;r.cap=ceiling;r.island=island;r.w=w;
    int f=panel_id?w%4:0,n=panel_id?4:1;r.focal=f;
    for(int j=0;j<2;j++)begin(h[j],r.arm[j],base+w,n,f,ceiling);
    check_equal(h[0],h[1],r,r.compared_bytes,false);
    bool playing[]={true,true};
    for(int t=0;t<T;t++){
        for(int j=0;j<2;j++)if(playing[j])playing[j]=step(h[j],r.arm[j],gene,f,t,j==1);
        if(!playing[0]&&!playing[1])break;
        if(!r.arm[0].game.seat[f].commanded_accel_ticks){
            assert(playing[0]&&playing[1]);
            check_equal(h[0],h[1],r,r.compared_bytes,false);
            ++r.prefix_equal_ticks;
        }
    }
    for(int j=0;j<2;j++){
        finish_arm(h[j],r.arm[j]);
        for(int i=0;i<n;i++){
            auto& a=r.arm[j];
            assert(a.tail[i].applied_accel_ticks==((j==1&&i==f)?0:a.game.seat[i].commanded_accel_ticks));
        }
    }
    if(!r.arm[0].game.seat[f].commanded_accel_ticks){
        assert(r.prefix_equal_ticks==r.arm[0].game.ticks);
        check_equal(h[0],h[1],r,r.compared_bytes,true);
        r.terminal_checked=1;
    }
}
int main(int argc,char** argv){
    assert(argc>=4 && argc%2==0);
    struct rlimit st{};
    assert(!getrlimit(RLIMIT_STACK,&st) && st.rlim_cur>=64UL*1024*1024);
    assert(!std::strcmp(std::getenv("OMP_STACKSIZE"),"128M"));
    assert(!std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),""));
    int base=std::atoi(argv[1]),nworld=base==1630000000?16:256;
    assert(base==1630000000||base==1140000000||base==1240000000);
    DNA genes[4];FILE* fp=std::fopen("genes.bin","rb");
    assert(fp && std::fread(genes,80,4,fp)==4 && std::fgetc(fp)==EOF);
    std::fclose(fp);
    int size=4*nworld,blocks=(argc-2)/2;
    std::vector<Pair> records(blocks*size);
    #pragma omp parallel num_threads(16)
    {
        int priority=getpriority(PRIO_PROCESS,0);
        assert(priority==19 && omp_get_num_threads()==16 && !omp_get_dynamic());
        std::unique_ptr<MatchArena[]> h(new MatchArena[2]);
        #pragma omp single
        std::fprintf(stderr,"{\"threads\":16,\"nice\":%d,\"stack\":%lu,\"omp_stack\":134217728,\"arena\":%zu,\"pool\":%zu,\"cell\":%zu,\"pair_bytes\":%zu,\"lagoon\":%zu}\n",priority,(unsigned long)st.rlim_cur,sizeof(MatchArena),sizeof(Pool),sizeof(Cell),sizeof(Pair),sizeof(Lagoon));
        #pragma omp for schedule(dynamic,1)
        for(int x=0;x<blocks*size;x++){
            int block=x/size,island=(x%size)/nworld,w=x%nworld;
            int f=std::atoi(argv[2+2*block]),c=std::atoi(argv[3+2*block]);
            assert((f==0||f==1) && (c==16||c==64||c==256||c==1024));
            assert(nworld!=16 || c==16);
            run(genes[island],f,c,base,island,w,h.get(),records[x]);
        }
    }
    assert(std::fwrite(records.data(),sizeof(Pair),records.size(),stdout)==records.size());
}
