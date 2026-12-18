// Phase33P-PLAN v1.1. No population update, independent copies at each fork.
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
struct Entry {
    L alive_entry,n_entry,gap_executed,drift_eligible,drift_l1,drift_elements;
    Life gap;
};
struct WiringSnapshot {
    L status,n_cells,n_sensory,n_pure_internal,n_motor,n_edges_total,n_full_fan_all,n_full_fan_internal;
    L motor_coattached,motor_deg,motor_full_fan,motor_in_internal,motor_cond_internal,motor_cond_total;
    L relay_2hop_other,relay_2hop_self_only,relay_anypath_other,relay_anypath_self_only;
};
static_assert(sizeof(WiringSnapshot)==18*sizeof(L) && sizeof(L)==8 && CROSS_MAP==0);
#include "wiring.hpp"
struct Row {
    L pkg,island,cap,t_exp,G,w,seed_a,gap_seed,test_seed,salt,birth_key,initial_photons;
    L test_photons,photons_after48,gap_photons,gap_after48,x0,y0;
    L body[6],eps_ref[S];
    Balance preflow,clean_preflow;
    L snapshot_matches,both_fork,both_entry,two_N_fork,two_N_entry;
    L fork_both_zero_abs,homomorphism_checked,fork_pools_equal,gap_records_equal,entry_pools_equal,branches_equal;
    Fork fork[2];
    Entry entry[2];
    Branch branches[2][2][3];
    Effect effect[2];
    WiringSnapshot wiring[2];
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
        // Compare all bytes, including unused slots. All 18 padding-free Edge slots are checked.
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
// All full-size tissue buffers are private heap objects, including unused cells.
struct Buffers{Pool birth,exposure[2],fork[2],gap[2],run; GraphScratch graph;};
template<bool mute,bool recall> static void branch(const Pool& snap,Pool& run,const Lagoon& base,
            const Lagoon& native,const DNA& dna,int cap,int test,Branch& dest){
    std::memcpy(&run,&snap,sizeof(Pool));
    Lagoon scene=base;
    assert(scene.clock==48 && scene.a[0].e==BIRTH && scene.a[0].flow==0);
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
static void compare(Row& r,const Buffers& buf){
    const auto& h=r.fork;
    r.both_fork=h[0].alive*h[1].alive;
    r.both_entry=r.entry[0].alive_entry*r.entry[1].alive_entry;
    r.two_N_fork=h[0].n_fork+h[1].n_fork;
    r.two_N_entry=r.entry[0].n_entry+r.entry[1].n_entry;
    r.fork_both_zero_abs=r.both_fork&&!h[0].exposure.absorbed&&!h[1].exposure.absorbed;
    if(!r.t_exp)assert(r.cap==16 && r.fork_both_zero_abs && r.two_N_fork==2);
    if(!r.G)assert(r.two_N_fork==r.two_N_entry && r.both_entry==r.both_fork);
    if(r.fork_both_zero_abs){
        assert(!std::memcmp(&r.wiring[0],&r.wiring[1],sizeof(WiringSnapshot)));
        r.homomorphism_checked=1;
        r.fork_pools_equal=!std::memcmp(&buf.fork[0],&buf.fork[1],sizeof(Pool));
        assert(r.fork_pools_equal);
        if(r.G){
            assert(r.entry[0].gap_executed && r.entry[1].gap_executed);
            r.gap_records_equal=!std::memcmp(&r.entry[0],&r.entry[1],sizeof(Entry));
            r.entry_pools_equal=!std::memcmp(&buf.gap[0],&buf.gap[1],sizeof(Pool));
            assert(r.gap_records_equal && r.entry_pools_equal);
        }else r.entry_pools_equal=r.fork_pools_equal;
        if(r.both_entry){
            r.branches_equal=!std::memcmp(r.branches[0],r.branches[1],sizeof r.branches[0]);
            assert(r.branches_equal);
        }else{
            assert(r.G && !r.entry[0].alive_entry && !r.entry[1].alive_entry);
            for(auto& hist:r.branches)for(auto& arm:hist)for(auto& b:arm)assert(!b.executed);
        }
    }
    for(int m=0;m<2;m++){
        auto& z=r.effect[m];
        const Branch *a=r.branches[0][m], *b=r.branches[1][m];
        auto d=[](const Branch *s){return s[0].result.energy-s[1].result.energy;};
        auto chem=[](const Branch *s){return s[0].result.income-s[0].result.loss-s[1].result.income+s[1].result.loss;};
        z.D_plus=d(a);z.D_minus=d(b);z.D_chem_plus=chem(a);z.D_chem_minus=chem(b);
        z.F_plus=a[2].F;z.F_minus=b[2].F;
        z.two_u_all=z.D_plus-z.D_minus;z.two_u_pair=z.two_u_all*r.both_entry;
        z.two_chem_all=z.D_chem_plus-z.D_chem_minus;z.two_chem_pair=z.two_chem_all*r.both_entry;
        z.two_f_all=z.F_plus-z.F_minus;z.two_f_pair=z.two_f_all*r.both_entry;
        if(r.homomorphism_checked){
            assert(!z.two_u_all && !z.two_u_pair && !z.two_chem_all && !z.two_chem_pair &&
                   !z.two_f_all && !z.two_f_pair);
        }
    }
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
static Lagoon preflow(int seed,int salt,int cap,const Animal& parent,bool clear){
    Lagoon s{};flood(s,{seed,4,salt,cap,1},1);
    if(clear){
        for(int j=0;j<s.nodes;++j){
            auto& b=s.b[j]; b.store=0;
            for(int k=0;k<S;++k)b.m[k]=b.c[k]=0;
        }
        for(int k=0;k<S;++k)s.ventOut[k]=s.drainOut[k]=s.boundaryM[k]=s.extracted[k]=s.eps[k]=0;
        ledger13(s,true);
        zero_clean(s);
    }
    s.a[0].e=0;s.photons=mix(U(seed)^0x51a7c3d9u);
    for(int t=0;t<48;t++){
        tide_step(s,true);ledger13(s,false);
        if(clear)zero_clean(s);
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
static void drift(const Pool& fork,const Pool& end,Entry& x){
    if(!x.alive_entry || fork.deaths!=end.deaths || fork.pruned!=end.pruned)return;
    x.drift_eligible=1;
    assert(end.n>=fork.n);
    for(int i=0;i<fork.n;++i){
        const Cell& a=fork.z[i]; const Cell& b=end.z[i];
        assert(b.degree>=a.degree);
        for(int l=0;l<a.degree;++l){
            assert(a.in[l].src==b.in[l].src);
            for(int v=0;v<16;++v)x.drift_l1+=ab(int(b.in[l].weight[v])-int(a.in[l].weight[v]));
            x.drift_elements+=16;
        }
    }
    assert(x.drift_elements==16LL*(fork.bonded-fork.pruned));
}

static void probe_history(Buffers& buf,Row& r,int h,const DNA& dna,const Lagoon& clean,
                          const Lagoon& base,const Lagoon& native){
    const Fork& f=r.fork[h];
    if(!f.alive)return; // No gap, pool comparison or test for a dead history.
    const Pool& fork=buf.fork[h];
    Entry& x=r.entry[h];
    if(r.G==64){
        auto& gap=buf.gap[h];
        std::memcpy(&gap,&fork,sizeof(Pool));
        Lagoon s=clean; Transit pipe{};
        assert(s.clock==48 && s.a[0].e==41000);
        for(int t=0;t<64;++t){
            step<false,false>(gap,s,pipe,dna,r.cap,t);
            zero_clean(s);
        }
        assert(s.clock==112);
        x.gap_executed=1;x.gap=record(gap,s);
        x.alive_entry=(s.a[0].e>0); x.n_entry=x.alive_entry?gap.n:0;
        drift(fork,gap,x);
    }else{
        assert(!r.G);
        x.alive_entry=f.alive; x.n_entry=f.n_fork;
    }
    if(x.alive_entry){
        const Pool& snap=r.G?buf.gap[h]:fork;
        snapshot_wiring(snap,r.cap,r.wiring[h],buf.graph);
        auto& a=r.branches[h];
        const int cap=r.cap;
        branch<false,false>(snap,buf.run,base,native,dna,cap, 1,a[0][0]);
        branch<false,false>(snap,buf.run,base,native,dna,cap,-1,a[0][1]);
        branch<false,true> (snap,buf.run,base,native,dna,cap, 1,a[0][2]);
        branch<true,false> (snap,buf.run,base,native,dna,cap, 1,a[1][0]);
        branch<true,false> (snap,buf.run,base,native,dna,cap,-1,a[1][1]);
        branch<true,true>  (snap,buf.run,base,native,dna,cap, 1,a[1][2]);
    }
    assert(!std::memcmp(&fork,&buf.exposure[h],sizeof(Pool)));
    ++r.snapshot_matches;
}

static void group(Buffers& buf,const DNA* genes,int w,int ca,int cg,int cb,int cap,
                  const std::vector<Case>& cases,Row *rows){
    const int aseed=ca+w,gseed=cg+w,test=cb+w,salt=aseed^0x54dbdc4;
    assert(test==aseed && salt==(aseed^0x54dbdc4));
    Lagoon native{};flood(native,{aseed,4,salt,cap,1},1);
    assert(native.photons==mix(U(aseed)^0x720bf80c) && native.a[0].e==41000);
    assert(!CROSS_MAP && test==aseed);
    const Lagoon base=preflow(test,salt,cap,native.a[0],false);
    const Lagoon clean=preflow(gseed,salt,cap,native.a[0],true);
    const Animal& origin=base.a[0];
    assert(clean.a[0].p.x==origin.p.x && clean.a[0].p.y==origin.p.y);
    const int traits[]={origin.mass,origin.drag,origin.ds,origin.da,origin.eye,origin.limb};
    for(int island=0;island<4;++island){
        const DNA& dna=genes[island];
        std::memset(&buf.birth,0,sizeof(Pool));
        germ(buf.birth,birthkey(salt,0));
        assert(buf.birth.n==1 && buf.birth.z[0].degree==0);
        Lagoon s[2]={native,native};
        Transit delay[2]{};
        for(int h=0;h<2;++h){
            std::memcpy(&buf.exposure[h],&buf.birth,sizeof(Pool));
            for(int k=0;k<S;++k)s[h].eps[k]=(h?-1:1)*native.eps[k];
        }
        int elapsed=0;
        for(size_t i=0;i<cases.size();++i){
            if(cases[i].cap!=cap)continue;
            int stop=cases[i].t;
            assert(elapsed<=stop);
            Fork history[2]{};
            for(int h=0;h<2;++h){
                auto& p=buf.exposure[h];
                for(int t=elapsed;t<stop;++t)step<false,false>(p,s[h],delay[h],dna,cap,t);
                assert(s[h].clock==stop);
                auto& hist=history[h];
                hist.alive=s[h].a[0].e>0;hist.n_fork=hist.alive?p.n:0;
                hist.exposure=record(p,s[h]);
                if(hist.alive){
                    std::memcpy(&buf.fork[h],&p,sizeof(Pool));
                    if(!stop)assert(!std::memcmp(&buf.fork[h],&buf.birth,sizeof(Pool)));
                }
            }
            elapsed=stop;
            for(int gg=0;gg<2;++gg){
                Row& r=rows[((i*2+gg)*4+island)*256+w];
                r.pkg=PACKAGE_ID;r.island=island+1;r.cap=cap;r.t_exp=stop;r.G=64*gg;
                r.w=w;r.seed_a=aseed;r.test_seed=test;r.gap_seed=gseed;r.salt=salt;
                r.birth_key=birthkey(salt,0);r.initial_photons=native.photons;
                r.test_photons=mix(U(test)^0x51a7c3d9u);r.photons_after48=base.photons;
                r.gap_photons=mix(U(gseed)^0x51a7c3d9u);r.gap_after48=clean.photons;
                r.x0=origin.p.x;r.y0=origin.p.y;
                for(int k=0;k<6;++k){r.body[k]=traits[k];r.eps_ref[k]=native.eps[k];}
                r.preflow=totals(base);r.clean_preflow=totals(clean);
                for(int h=0;h<2;++h){
                    r.fork[h]=history[h];
                    probe_history(buf,r,h,dna,clean,base,native);
                }
                compare(r,buf);
            }
        }
    }
}
int main(int argc,char**argv){
    assert(getpriority(PRIO_PROCESS,0)==19);
    if(argc==2 && !std::strcmp(argv[1],"--check-wiring")){
        wiring_checks();std::puts("PASS static graph checks");return 0;
    }
    assert(argc>=6);
    struct rlimit st{};
    assert(!getrlimit(RLIMIT_STACK,&st) && st.rlim_cur>=64UL*1024*1024);
    assert(!std::strcmp(std::getenv("OMP_STACKSIZE"),"128M"));
    assert(!std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),""));
    DNA genes[4];FILE *fp=std::fopen("genes.bin","rb");
    assert(fp && std::fread(genes,80,4,fp)==4 && std::fgetc(fp)==EOF);std::fclose(fp);
    int a=std::atoi(argv[1]),g=std::atoi(argv[2]),b=std::atoi(argv[3]);
    bool dev=a==808000000;
    assert(dev||a==920000000);
    struct stat meta{};
    assert(!stat("../../CPU_START.json",&meta) && (meta.st_mode&0777)==0444);
    if(!dev)assert(!stat("../../RECHECK_LOCK.json",&meta) && (meta.st_mode&0777)==0444);
    assert(b==a && g==(dev?812000000:988000000));
    assert(a%256==0 && g%256==0);
    std::vector<Case> cases; std::vector<int> caps;
    assert((argc-4)%2==0);
    for(int i=4;i<argc;i+=2){
        int cap=std::atoi(argv[i]),t=std::atoi(argv[i+1]);
        assert((cap==16||cap==64||cap==256||cap==1024) && (t==192||t==384||(t==0&&cap==16)));
        assert(dev || t!=0);

        if(cases.empty()||cap!=cases.back().cap){
            assert(cases.empty()||cap>cases.back().cap);
            caps.push_back(cap);
        }else assert(t>cases.back().t);
        cases.push_back({cap,t});
    }
    if(dev)assert(cases.size()==9 && caps.size()==4 && cases[0].t==0);
    std::vector<Row> rows(2*4*256*cases.size());
    const int jobs=int(caps.size())*256;
    #pragma omp parallel num_threads(16)
    {
        assert(omp_get_num_threads()==16 && !omp_get_dynamic() && getpriority(PRIO_PROCESS,0)==19);
        #pragma omp single
        std::fprintf(stderr,R"json({"threads":16,"nice":19,"stack":%lu,"omp_stack":134217728,"buffers":%zu,"graph":%zu,"pool":%zu,"edge":%zu,"row_bytes":%zu,"branch":%zu,"assertions":true,"unique_base_snapshots":%d,"unique_clean_snapshots":%d})json",
                     (unsigned long)st.rlim_cur,sizeof(Buffers),sizeof(GraphScratch),sizeof(Pool),sizeof(Edge),sizeof(Row),sizeof(Branch),jobs,jobs);
        std::unique_ptr<Buffers> buf(new Buffers);
        #pragma omp for schedule(dynamic,1)
        for(int job=0;job<jobs;job++){
            int c=caps[caps.size()-1-job/256],w=job%256;
            group(*buf,genes,w,a,g,b,c,cases,rows.data());
        }
    }
    assert(std::fwrite(rows.data(),sizeof(Row),rows.size(),stdout)==rows.size());
    return 0;
}
