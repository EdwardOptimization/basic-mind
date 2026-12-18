// Phase25P-PLAN v1.1. No population update, independent copies at each fork.
#include "switches.hpp"
#include <omp.h>
#include <sys/resource.h>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>
#include <type_traits>
#ifdef NDEBUG
#error Ledger and snapshot assertions must be active
#endif
using namespace tide;
static_assert(sizeof(DNA)==80 && sizeof(Edge)==EDGE_WORDS*sizeof(I) && sizeof(I)==2 && FAN==16 && CAP==1024 && S==6);
static_assert(std::is_trivially_copyable_v<Pool> && std::is_trivially_copyable_v<Lagoon>);
struct Balance {
    L water0, water, net_water, initial_pool[S], initial_store[S], pool[S], store[S], vent_out[S], drain_out[S], draw[S];
};
struct Life {
    L steps, energy, income, loss, absorbed, motor, rent, hurt, hits, n, divisions, deaths, bonded, pruned, frac;
    Balance ledger;
};
struct Fork {L alive,n_fork; Life exposure;};
struct Branch {L executed,flags,ticks,freeze_checked,cells_checked,edges_checked,F; Life result;};
struct Effect {
    L D_plus,D_minus,D_chem_plus,D_chem_minus,F_plus,F_minus;
    L two_u_pair,two_u_all,two_chem_pair,two_chem_all,two_f_pair,two_f_all;
};
struct Row {
    L pkg,island,cap,t_exp,w,seed_a,test_seed,salt,birth_key,initial_photons,test_photons,photons_after48,x0,y0;
    L body[6],eps_ref[S];
    Balance preflow;
    L snapshot_matches,both_alive,two_N_fork;
    L both_alive_zero_abs,homomorphism_checked,pools_equal,branches_equal;
    Fork fork[2];
    Branch branches[2][2][3]; // history, hidden mute, Live +/- or Frozen
    Effect effect[2];
};
static_assert(sizeof(Row)==ROW_BYTES && sizeof(Balance)==360 && sizeof(Life)==480 && sizeof(Branch)==536);
static Balance totals(const Lagoon& s){
    Balance t{};
    t.water0=s.water0; t.net_water=s.boundaryV;
    for(int j=0;j<s.nodes;j++){
        const auto& b=s.b[j]; t.water+=b.water;
        if(b.kind==1)t.store[b.band]+=b.store;
        for(int k=0;k<S;k++)t.pool[k]+=b.m[k];
    }
    assert(t.water==t.water0+t.net_water);
    for(int k=0;k<S;k++){
        t.initial_pool[k]=s.pool0[k];t.initial_store[k]=s.stock0[k];
        t.vent_out[k]=s.ventOut[k];t.drain_out[k]=s.drainOut[k];t.draw[k]=s.extracted[k];
        assert(t.initial_pool[k]+t.initial_store[k]==t.pool[k]+t.store[k]+t.vent_out[k]+t.drain_out[k]+t.draw[k]);
    }
    return t;
}
static Life record(const Pool& p,const Lagoon& s){
    const Animal& a=s.a[0];
    assert(p.n==1+p.divisions-p.deaths);
    assert(a.e==pos(BIRTH+a.income-a.loss-a.motor-a.hurt-a.rent-BASE*a.aliveTicks));
    int sum=0;
    for(int x:s.extracted)sum+=x;
    assert(a.absorbed==sum);
    return Life{a.aliveTicks,a.e,a.income,a.loss,a.absorbed,a.motor,a.rent,a.hurt,a.hits,p.n,
        p.divisions,p.deaths,p.bonded,p.pruned,p.frac,totals(s)};
}
static void frozen(const Pool& snap,const Pool& p,Branch& out){
    assert(p.n==snap.n && p.divisions==snap.divisions && p.deaths==snap.deaths &&
           p.bonded==snap.bonded && p.pruned==snap.pruned && p.muscular==snap.muscular &&
           p.sensory==snap.sensory && p.created==snap.created && p.lost==snap.lost && p.recycled==snap.recycled);
    for(int i=0;i<p.n;i++){
        const Cell& c=p.z[i];const Cell& d=snap.z[i];
        assert(c.na==d.na && c.no==d.no && c.degree==d.degree && c.degree>=0 && c.degree<=FAN);
        assert(!std::memcmp(c.quad,d.quad,sizeof c.quad) && !c.synthesis);
        // Compare all bytes, including unused slots. Both Edge layouts are padding-free.
        assert(!std::memcmp(&c.aff,&d.aff,sizeof(Edge)));
        assert(!std::memcmp(&c.out,&d.out,sizeof(Edge)));
        assert(!std::memcmp(c.in,d.in,sizeof c.in));
        out.cells_checked++;out.edges_checked+=c.degree;
    }
    assert(out.edges_checked==p.bonded-p.pruned);
    out.freeze_checked=1;
}
// The unmodified entry points are used directly for natural exposure and intact Live-Twin.
template<bool mute,bool recall> static inline void step(Pool& p,Lagoon& s,Transit& pipe,const DNA& dna,int cap,int t){
    constexpr Flags opt{mute,recall,recall,recall};
    Patch scratch{}; Animal& a=s.a[0]; V u{}; int bill=0;
    const int before=a.e, absorbed=a.absorbed;
    int dead_draw[S];
    if(!before)std::memcpy(dead_draw,s.extracted,sizeof dead_draw);
    if(before){
        Sense f; see(s,0,scratch,f);
        const Sense& input=afferent(pipe,f,a,t);
        Motor m;
        if constexpr(!mute && !recall)m=tick(p,dna,input,a.flow,a.e,cap,Intact,bill);
        else {
            const int expected=recall?upkeep(p):0;
            m=probe_tick(opt,p,dna,input,a.flow,a.e,cap,Intact,bill);
            if constexpr(recall){
                assert(bill==expected/2048 && p.frac==expected%2048);
                for(int i=0;i<p.n;i++)assert(!p.z[i].synthesis);
            }
        }
        assert(p.n>0 && p.n<=cap);
        u=efferent(pipe,thrust(m),a,t);
    }
    if constexpr(recall)probe_advance(opt,s,&u,&bill);
    else advance(s,&u,&bill);
    if(!before)assert(a.e==0 && a.absorbed==absorbed && !std::memcmp(dead_draw,s.extracted,sizeof dead_draw));
    if constexpr(recall)assert(a.income==0 && a.loss==0);
    // The unmodified advance paths each call ledger13 after uptake.
    L extracted=0;
    for(int v:s.extracted)extracted+=v;
    assert(extracted==a.absorbed);
    if constexpr(!recall)assert(a.income+a.loss==a.absorbed);
    assert(a.flow==a.e-before);
}
// Never put a Pool or a copy of a Pool on a worker stack. Preserve the
// positive history at all requested stops, even after exposure continues.
struct Buffers{Pool birth,exposure,snap_plus[3],snap_minus,run;};
template<bool mute,bool recall> static void branch(const Pool& snap,Pool& run,const Lagoon& base,
            const Lagoon& native,const DNA& dna,int cap,int test,Branch& dest){
    std::memcpy(&run,&snap,sizeof(Pool));
    Lagoon scene=base;
    Transit pipe{};
    for(int k=0;k<S;k++)scene.eps[k]=test*native.eps[k];
    constexpr int duration=recall?128:192;
    for(int t=0;t<duration;t++)step<mute,recall>(run,scene,pipe,dna,cap,t);
    assert(scene.clock==48+duration);
    dest.executed=1;dest.flags=int(mute)+(recall?14:0);dest.ticks=duration;
    dest.result=record(run,scene);
    if constexpr(recall){
        frozen(snap,run,dest);
        for(int k=0;k<S;k++)dest.F+=L(native.eps[k])*scene.extracted[k];
    }
}
static void compute(Row& r,const Pool& snap_plus,const Pool& snap_minus){
    const auto& h=r.fork;
    r.both_alive=h[0].alive*h[1].alive;
    r.two_N_fork=h[0].n_fork+h[1].n_fork;
    r.both_alive_zero_abs=r.both_alive&&!h[0].exposure.absorbed&&!h[1].exposure.absorbed;
    if(!r.t_exp)assert(r.cap==16 && r.both_alive_zero_abs && r.two_N_fork==2);
    if(!r.t_exp || r.both_alive_zero_abs){
        r.homomorphism_checked=1;
        r.pools_equal=std::memcmp(&snap_plus,&snap_minus,sizeof(Pool))==0;
        r.branches_equal=std::memcmp(r.branches[0],r.branches[1],sizeof r.branches[0])==0;
        assert(r.pools_equal && r.branches_equal);
    }
    for(int m=0;m<2;m++){
        auto& z=r.effect[m];
        const Branch *a=r.branches[0][m], *b=r.branches[1][m];
        auto d=[](const Branch *s){return s[0].result.energy-s[1].result.energy;};
        auto chem=[](const Branch *s){return s[0].result.income-s[0].result.loss-s[1].result.income+s[1].result.loss;};
        z.D_plus=d(a);z.D_minus=d(b);z.D_chem_plus=chem(a);z.D_chem_minus=chem(b);
        z.F_plus=a[2].F;z.F_minus=b[2].F;
        z.two_u_all=z.D_plus-z.D_minus;z.two_u_pair=z.two_u_all*r.both_alive;
        z.two_chem_all=z.D_chem_plus-z.D_chem_minus;z.two_chem_pair=z.two_chem_all*r.both_alive;
        z.two_f_all=z.F_plus-z.F_minus;z.two_f_pair=z.two_f_all*r.both_alive;
        if(r.homomorphism_checked){
            assert(!z.two_u_all && !z.two_u_pair && !z.two_chem_all && !z.two_chem_pair &&
                   !z.two_f_all && !z.two_f_pair);
        }
    }
}
static Lagoon preflow(int seed,int salt,int cap,const Animal& parent){
    Lagoon s{};flood(s,{seed,4,salt,cap,1},1);
    s.a[0].e=0;s.photons=mix(U(seed)^0x51a7c3d9u);
    for(int t=0;t<48;t++){
        tide_step(s,true);ledger13(s,false);
        assert(!s.a[0].e && !s.a[0].absorbed);
        for(int v:s.extracted)assert(v==0);
        for(int j=0;j<s.nodes;j++)assert(!s.b[j].ox && !s.b[j].oy);
    }
    for(int n:s.extracted)assert(n==0);
    Animal& a=s.a[0];a={};a.p=centre(s,24);a.e=BIRTH;
    a.mass=parent.mass;a.drag=parent.drag;a.ds=parent.ds;a.da=parent.da;
    a.eye=parent.eye;a.limb=parent.limb;
    assert(a.mass==parent.mass && a.drag==parent.drag && a.ds==parent.ds &&
           a.da==parent.da && a.eye==parent.eye && a.limb==parent.limb && a.e==41000);
    assert(s.clock==48 && !a.flow && !a.contacts && !a.income && !a.loss && !a.rent &&
           !a.motor && !a.hits && !a.hurt && !a.absorbed && !a.aliveTicks && !norm2(a.v) && !norm2(a.force));
    return s;
}
struct Case {int cap,t;};
static void group(Buffers& buf,const DNA& dna,int island,int w,int ca,int cb,int cap,
                  const std::vector<Case>& cases,Row *rows){
    int aseed=ca+w,test=cb+w,salt=aseed^0x54dbdc4;
    Lagoon native{};flood(native,{aseed,4,salt,cap,1},1);
    assert(native.photons==mix(U(aseed)^0x720bf80c) && native.a[0].e==41000);
    assert((CROSS_MAP && test!=aseed)||(!CROSS_MAP && test==aseed));
    const Lagoon base=preflow(test,salt,cap,native.a[0]);
    const Animal& origin=base.a[0];
    std::memset(&buf.birth,0,sizeof(Pool));
    germ(buf.birth,birthkey(salt,0));
    assert(buf.birth.n==1 && buf.birth.z[0].degree==0);
    for(int hist=0;hist<2;hist++){
        Pool& p=buf.exposure;
        std::memcpy(&p,&buf.birth,sizeof p);
        Lagoon s=native;Transit delay{};
        for(int k=0;k<S;k++)s.eps[k]=(hist?-1:1)*native.eps[k];
        int elapsed=0;
        for(size_t i=0;i<cases.size();i++){
            if(cases[i].cap!=cap)continue;
            int stop=cases[i].t;
            assert(elapsed<=stop);
            for(;elapsed<stop;elapsed++)step<false,false>(p,s,delay,dna,cap,elapsed);
            assert(s.clock==elapsed);
            Row& r=rows[(i*4+island)*256+w];
            if(!hist){
                r.pkg=PACKAGE_ID;r.island=island+1;r.cap=cap;r.t_exp=stop;r.w=w;r.seed_a=aseed;r.test_seed=test;r.salt=salt;
                r.birth_key=birthkey(salt,0);r.initial_photons=native.photons;
                r.test_photons=mix(U(test)^0x51a7c3d9u);r.photons_after48=base.photons;
                r.x0=origin.p.x;r.y0=origin.p.y;
                int traits[]={origin.mass,origin.drag,origin.ds,origin.da,origin.eye,origin.limb};
                for(int k=0;k<6;k++){r.body[k]=traits[k];r.eps_ref[k]=native.eps[k];}
                r.preflow=totals(base);
            }
            const int checkpoint=stop/192;
            Pool& dest=hist?buf.snap_minus:buf.snap_plus[checkpoint];
            std::memcpy(&dest,&p,sizeof(Pool));
            const Pool& snap=dest;
            if(!stop)assert(!std::memcmp(&snap,&buf.birth,sizeof(Pool)));
            Fork& f=r.fork[hist];f.alive=s.a[0].e>0;f.n_fork=f.alive?p.n:0;f.exposure=record(p,s);
            if(f.alive){
                auto& a=r.branches[hist];
                branch<false,false>(snap,buf.run,base,native,dna,cap, 1,a[0][0]);
                branch<false,false>(snap,buf.run,base,native,dna,cap,-1,a[0][1]);
                branch<false,true> (snap,buf.run,base,native,dna,cap, 1,a[0][2]);
                branch<true,false> (snap,buf.run,base,native,dna,cap, 1,a[1][0]);
                branch<true,false> (snap,buf.run,base,native,dna,cap,-1,a[1][1]);
                branch<true,true>  (snap,buf.run,base,native,dna,cap, 1,a[1][2]);
            }
            assert(!std::memcmp(&snap,&p,sizeof(Pool)));
            ++r.snapshot_matches;
            if(hist)compute(r,buf.snap_plus[checkpoint],buf.snap_minus);
        }
    }
}
int main(int argc,char**argv){
    assert(argc>=5 && getpriority(PRIO_PROCESS,0)==19);
    struct rlimit st{};
    assert(!getrlimit(RLIMIT_STACK,&st) && st.rlim_cur>=64UL*1024*1024);
    assert(!std::strcmp(std::getenv("OMP_STACKSIZE"),"128M"));
    assert(!std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),""));
    DNA genes[4];FILE *fp=std::fopen("genes.bin","rb");
    assert(fp && std::fread(genes,80,4,fp)==4 && std::fgetc(fp)==EOF);std::fclose(fp);
    int a=std::atoi(argv[1]),b=std::atoi(argv[2]);
    bool dev=a==1160000000;
    assert(dev||a==1268000000);
    assert(b==(CROSS_MAP?(dev?1192000000:1296000000):a));
    std::vector<Case> cases; std::vector<int> caps;
    assert((argc-3)%2==0);
    for(int i=3;i<argc;i+=2){
        int cap=std::atoi(argv[i]),t=std::atoi(argv[i+1]);
        assert((cap==16||cap==64||cap==256||cap==1024) && (t==192||t==384||(t==0&&cap==16)));
        assert(dev || t!=0);
        if(!CANDIDATE && dev)assert(cap==16);
        if(cases.empty()||cap!=cases.back().cap){
            assert(cases.empty()||cap>cases.back().cap);
            caps.push_back(cap);
        }else assert(t>cases.back().t);
        cases.push_back({cap,t});
    }
    std::vector<Row> rows(4*256*cases.size());
    const int jobs=int(caps.size())*4*256;
    #pragma omp parallel num_threads(16)
    {
        assert(omp_get_num_threads()==16 && !omp_get_dynamic() && getpriority(PRIO_PROCESS,0)==19);
        #pragma omp single
        std::fprintf(stderr,R"json({"threads":16,"nice":19,"stack":%lu,"omp_stack":134217728,"buffers":%zu,"pool":%zu,"edge":%zu,"row_bytes":%zu,"branch":%zu,"assertions":true})json",
                     (unsigned long)st.rlim_cur,sizeof(Buffers),sizeof(Pool),sizeof(Edge),sizeof(Row),sizeof(Branch));
        std::unique_ptr<Buffers> buf(new Buffers);
        #pragma omp for schedule(dynamic,1)
        for(int job=0;job<jobs;job++){
            int c=caps[caps.size()-1-job/1024],idx=job%1024;
            group(*buf,genes[idx/256],idx/256,idx%256,a,b,c,cases,rows.data());
        }
    }
    assert(std::fwrite(rows.data(),sizeof(Row),rows.size(),stdout)==rows.size());
    return 0;
}
