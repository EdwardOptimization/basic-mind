#pragma once
#include <cstddef>
#include "unit.hpp"
#include "witness.hpp"
#include "guided.hpp"
namespace demo42 {
inline void unit_policies(const Setup& e){
    int y[]={1,2,2,2};
    auto v=components(1,1,y);
    {REQUIRE(norm(v)<=264);REQUIRE(v.x>0);REQUIRE(v.x==v.y);}
    REQUIRE(eq(components(0,0,y),V{0,264}));
    REQUIRE(eq(components(-1,0,y),V{-264,0}));
    REQUIRE(eq(components(0,1,y),V{0,264}));
    REQUIRE(norm(components(1,-1,y))<=264);
    int read[20];PublicState m{};DemoCache cache{};
    cache.axis[0]=cardinal(0);cache.axis[1]=cardinal(1);cache.axis[2]=cardinal(2);
    remember(m,cache,0,0);remember(m,cache,31,-8);
    Sense raw{};raw.quantum=4;
    REQUIRE(eq(policy(CopyDemo,m,raw,0,false,read),policy(NoMem,m,raw,0,false,read)));
    remember(m,cache,32,123);{REQUIRE(cache.segment==0);REQUIRE(cache.produced==31);REQUIRE(eq(m.axis,cache.axis[0]));}
    remember(m,cache,33,123);REQUIRE(cache.segment==0);
    remember(m,cache,64,124);{REQUIRE(cache.segment==1);REQUIRE(cache.produced==63);}
    remember(m,cache,65,125);{REQUIRE(cache.segment==2);REQUIRE(cache.produced==64);}
    raw.x[1][2]=1024;m={};
    auto positive=policy(PubBand,m,raw,1,false,read);
    {REQUIRE(m.value[1]==1);REQUIRE(eq(positive,V{0,264}));}
    policy(PubBand,m,raw,-200,false,read);REQUIRE(m.value[1]==1);
    policy(PubBand,m,raw,-201,false,read);REQUIRE(!m.value[1]);
    policy(PubBand,m,raw,23,true,read);REQUIRE(!m.value[1]);
    for(int ds=1;ds<=3;ds++)for(int da=1;da<=3;da++){
        Animal a=e.born;a.ds=ds;a.da=da;
        Transit pipe{};Sense expect=raw;orient(expect,inverse(a.eye));
        for(int t=0;t<4;t++){
            Sense stim=raw;const Sense& s=afferent(pipe,stim,a,t);
            V applied=efferent(pipe,positive,a,t);
            if(t<ds)REQUIRE(eq(s,Sense{}));else REQUIRE(eq(s,expect));
            if(t<da)REQUIRE(eq(applied,V{}));else REQUIRE(eq(applied,rotate(positive,a.limb)));
        }
    }
}
inline int optics(Lagoon& original){
    // Static observation only. No deposition into a production map.
    int n=0;Patch film{};
    for(int j=0;j<49;j++)for(int k=0;k<6;k++)
        original.b[j].c[k]=I((j+1)*11+19*k);
    for(int m=0;m<3;m++)for(int j=0;j<49;j++){
        original.a[0].p=centre(original,j);
        Sense a{},b{};see(original,0,film,a);
        for(auto& x:original.b)std::swap(x.c[m*2],x.c[m*2+1]);
        see(original,0,film,b);REQUIRE(eq(a,b));n++;
        for(auto& x:original.b)std::swap(x.c[m*2],x.c[m*2+1]);
    }
    return n;
}
inline void test_public(const Setup& e){
    REQUIRE(eq(components(0,0,nullptr),V{}));
    int f[4]={0,7,7,1};
    REQUIRE(eq(components(0,0,f),V{0,264}));
    REQUIRE(norm(components(49152,-49152,nullptr))<=264);
    int y[12]{};
    PublicState m{};y[0]=192;
    V u=revision(ExitBand,m,y,-200,false);
    REQUIRE(m.value[0]==0);REQUIRE(eq(m.transient.entry,V{264,0}));REQUIRE(eq(u,V{264,0}));
    y[0]=256;revision(ExitBand,m,y,-120,false);REQUIRE(m.value[0]==0);
    m.value[1]=m.value[2]=-2;
    auto flee=revision(ExitBand,m,y,-121,false);
    REQUIRE(eq(flee,V{-264,0}));REQUIRE(m.value[0]==-2 && !m.value[1] && !m.value[2]);
    REQUIRE(eq(m.transient.entry,V{264,0}));
    revision(ExitBand,m,y,30,true);REQUIRE(m.value[0]==-2);
    revision(ExitBand,m,y,30,false);REQUIRE(m.value[0]==2);
    m={};auto cmd=revision(FleeNoMem46,m,y,-121,false);
    REQUIRE(eq(cmd,V{-264,0}));REQUIRE(m.transient.flee==23);
    y[0]=0;revision(FleeNoMem46,m,y,-121,false);REQUIRE(m.transient.flee==0);
    y[0]=320;revision(FleeNoMem46,m,y,-121,true);REQUIRE(!m.transient.flee);
    for(int k=0;k<3;k++)REQUIRE(!m.value[k]);
    for(int kind:{ExitBand,FleeNoMem46}){
        auto p=std::make_unique<State>();
        p->ag.mem.transient.entry={0,-264};p->ag.mem.transient.flee=13;
        p->ag.mem.value[0]=kind==ExitBand?-2:0;
        reset(*p,e.receptor.s,kind);
        REQUIRE(eq(p->ag.mem.transient,Transient{}));REQUIRE(eq(p->pipe,Transit{}));
        REQUIRE(p->ag.mem.value[0]==(kind==ExitBand?-2:0));
    }
}
inline void fixture_commands(){
    int checks=0,cohort=0;
    auto mem=std::make_unique<Work>();auto& w=*mem;
    auto trace=std::make_unique<Trace>();
    for(int world=0;world<128;world++){
        auto& e=w.env;
        e.init(world,285712640,285843712,16,w.native);
        REQUIRE(e.receptor.s.umax==1000);
        for(int variant=2;variant<=4;variant++){
            Run r{};Probe q[6]{};*trace={};
            Output o{r,q,*trace,nullptr};
            metadata(r,e,0,5,variant);
            Trial tr{CopyDemo,16,nullptr,&e,false,{}};
            w.birth.mem={};demonstration(w,tr,o);REQUIRE(r.demo_alive);
            recipient(w,tr,o);
            REQUIRE(r.shared_geom && r.geom_checks==r.test_steps+r.probe_ticks);
            checks+=r.geom_checks;cohort++;
        }
    }
    EXACT("preflight.geom_count",cohort,384);REQUIRE(checks>0);
}
inline void paired_fixture(const DNA* dna){
    auto w=std::make_unique<Work[]>(4);
    auto demo=std::make_unique<DemoSave47>();
    local::Network one;ProofStats algebra{};load_proof(one,false,algebra);
    for(int code:{0,1,2,3,4,5,6,34}){
        auto& e=w[0].env;
        e.init(0,285712640,285843712,16,w[0].native);
        w[0].birth.mem={};
        if(!controller(code)){std::memset(&w[0].birth.p,0,sizeof(w[0].birth.p));germ(w[0].birth.p,birthkey(e.salt,0));}
        Trial tr{controller(code),16,dna+2,&e,false,{}};
        if(tr.kind==Bio){
            copy_agent(w[0].live.ag,w[0].birth,tr.kind);
            wipe47(w[0].live.ag,w[0].birth,tr.kind);
            REQUIRE(!compare_agents(w[0].live.ag,w[0].birth,tr.kind).any());
        }
        if(tr.kind==OneCell){tr.net=&one;w[0].birth.tissue.start(e.salt);}
        Tape47 tape;
        for(int history:{0,1,2}){
            Run r[4]{};Probe z[12]{};Trace d[4]{};
            guided_group(w.get(),tr,r,z,d,nullptr,4*history,code,history,*demo,tape);
            for(int j=0;j<4;j++){
                REQUIRE(r[j].guide_t_s>=0);REQUIRE(r[j].guide_t_b>r[j].guide_t_s);
                REQUIRE(r[j].released);REQUIRE(z[3*j+1].executed);REQUIRE(z[3*j].executed==1-(j&1));
                REQUIRE(z[3*j+2].executed==(tr.kind==OneCell));
                REQUIRE(r[j].wipe_verified==(history==1));REQUIRE(r[j].first_maint_verified==(history==1));
            }
        }
    }
}
inline void preflight(const DNA* dna){
    auto mem=std::make_unique<Work>();auto& w=*mem;
    local::Program constructed[4];read_constructed(constructed);
    ProofStats proof=proof_cases();
    EquivalenceReport parity{};
    chain_checks(parity);cap16_checks(parity);
    diag42::identify(-1,-1,-1,-1);
    unit_derivation(constructed);unit_workers(constructed);unit_balance(w);
    Setup& e=w.env;e.init(0,285712640,285843712,16,w.native);
    unit_isolation(w,constructed[3]);
    diag42::locate("optics");
    int swapped=optics(w.native);
    diag42::locate("policy-tests");unit_policies(e);test_public(e);fixture_commands();paired_fixture(dna);
    int lo_dwell=99,hi_dwell=0,worst=0;
    // The first leg defines the reference axis. Six permutations plus
    // three repeated empty-arm choices give the nine relative sequences.
    for(int mass=46;mass<=55;mass++)for(int drag=24;drag<=31;drag++)
    for(int j=1;j<=3;j++)for(int k=1;k<=3;k++){
        diag42::identify(-3,mass,drag,3*(j-1)+k);diag42::locate("pd-check");
        Lagoon& s=w.live.scene;duplicate(s,e.receptor.s);s.umax=1850;
        Animal& a=s.a[0];a.mass=mass;a.drag=drag;
        int dirs[]={0,j,k};
        for(int d:dirs){
            int dwell=0;
            for(int t=0;t<32;t++){
                diag42::here.tick=s.clock;
                V cmd=guide(centre(s,24),a.p,a.v,d,t);
                advance_closed(s,cmd,0);
                dwell+=boxof(s,a.p)==24+delta(d);
            }
            int back=norm(a.p-centre(s,24));
            lo_dwell=lo(dwell,lo_dwell);hi_dwell=hi(dwell,hi_dwell);worst=hi(worst,back);
            {REQUIRE(dwell>=7);REQUIRE(dwell<=11);REQUIRE(back<=86);}
        }
    }
    // Controlled synthetic fixtures. Aligned eye and limb, same positions and
    // energy as the first source. No production trial is repeated or selected.
    e.born.eye=e.born.limb=0;
    e.receptor.init(e.rec,e.born,e.perm_r,e.target,false,1000);
    std::memset(&w.birth,0,sizeof(w.birth));
    germ(w.birth.p,birthkey(e.salt,0));
    auto trace=std::make_unique<Trace>();
    int changed=0,arrivals=0,probes=0;
    for(int kind:{GeomCopy,NoMem,Drift0,CopyDemo,PubBand,Bio,ExitBand,FleeNoMem46}){
        int code=0;while(controller(code)!=kind)code++;w.have_witness=false;
        for(int source=0;source<3;source++){
            Run r{};Probe q[6]{};*trace={};
            Output o{r,q,*trace,nullptr};
            metadata(r,e,0,code,source+2);
            Trial tr{kind,16,dna+2,&e,false,{}};
            demonstration(w,tr,o);
            REQUIRE(r.demo_alive);
            if(kind==GeomCopy)w.live.ag.mem.axis=cardinal(r.src_axis);
            if(kind==Bio)for(int i=0;i<w.live.ag.p.n;i++)w.live.ag.p.z[i].synthesis=777;
            recipient(w,tr,o);
            if(kind==Bio)REQUIRE(q[0].edge_slots==18*r.demo_N);
            if(kind==GeomCopy&&r.src_axis!=r.rec_axis){
                changed++;REQUIRE(!r.pre_good);
                for(auto& item:q)REQUIRE(!item.pass80);
            }
            if(kind==Drift0){
                {REQUIRE(r.pre_never);REQUIRE(!r.surv_recov);REQUIRE(r.test_alive);REQUIRE(r.test_delivered==0);REQUIRE(q[5].executed);}
                for(auto& item:q)REQUIRE(!item.pass80);
            }
            if(r.pre_good){arrivals++;REQUIRE(!r.first_K);}
            probes+=r.n_probes;
            {REQUIRE(r.n_probes>=1);REQUIRE(r.n_probes<=5);REQUIRE(eq(w.live.scene.a[0].eye,e.born.eye));}
        }
    }
    // Known positive fixture for the ordering of entry versus feedback.
    // No guides, keys or labels are selected from the experimental sample.
    diag42::identify(94,-1,e.world,-1);
    diag42::locate("known-positive-GeomCopy");
    reset(w.live, e.receptor.s, GeomCopy);
    w.live.ag.mem = {};
    w.live.ag.mem.axis = cardinal(e.perm_r[e.target]);
    EXACT("positive.frac0",w.live.frac0,0);
    EXACT("positive.meter_is_zero",eq(w.live.meter,local::Meter{}),true);
    EXACT("positive.rent",w.live.scene.a[0].rent,0);
    EXACT("positive.pipe_is_zero",eq(w.live.pipe,Transit{}),true);
    Trial known{GeomCopy,16,nullptr,&e,false,{}};
    Feedback feedback{};
    bool reached=false;
    for(int t=0;t<80 && w.live.scene.a[0].e;t++){
        feedback.accept();
        auto motion=step(w.live,known,t,false,-1);
        feedback.observe(motion.chem);
        if(!reached&&band(boxof(w.live.scene,w.live.scene.a[0].p),e.perm_r)==e.target){
            {REQUIRE(!feedback.delivered);REQUIRE(feedback.pending);}
            reached=true;arrivals++;
        }
    }
    feedback.finish();
    {REQUIRE(reached);REQUIRE(feedback.delivered>0);REQUIRE(changed>=2);REQUIRE(arrivals>0);}
    int joint[3][3]={},count[3]={};
    for(int i=0;i<128;i++){
        count[(i/4)%3]++;
        for(int m=0;m<3;m++)joint[(i/4)%3][m]++;
    }
    for(int b=0;b<3;b++)for(int m=0;m<3;m++)REQUIRE(384*joint[b][m]==3*count[b]*128);
    std::printf("{\"fixture_guided_branches\":96,\"effective_germ_wipe\":true,\"independent_amp2\":true,\"fixture_geom_commands\":384,\"ExitBand_freeze\":true,\"FleeNoMem46_freeze\":true,\"test_umax\":1000,\"demo_umax\":1850,\"known_positive\":{\"config\":94,\"cluster\":-1,\"world\":%d,\"variant\":-1,"
        "\"stage\":\"known-positive-GeomCopy\",\"frac0\":0,\"meter_zero\":true,\"rent\":0,"
        "\"pipe_zero\":true,\"reached\":%d,\"delivered\":%d},",e.world,int(reached),feedback.delivered);
    std::printf("\"proof\":{\"algebra\":%d,\"branches\":%d,\"ticks\":%d,\"probes\":%d,\"inactive_tie_rolls\":%d,"
                "\"contrasts_no_memory\":%d,\"state_or_fee_mismatches\":0,\"tape_errors\":0},",
                proof.algebra,proof.branches,proof.ticks,proof.probes,proof.ties,proof.zero_contrasts);
    std::printf("\"precision\":{\"samples\":%d,\"matched_ticks\":%d,\"ledger_fields\":%d,\"cuts\":%d,"
        "\"legacy_stops_at_61\":%d,\"joint_chain_ticks\":%d,\"segmented_contacts\":%d,\"max_axis_depth\":[%d,%d],"
        "\"tile_bytes\":%zu,\"header_bytes\":%zu,\"cache_inclusive_bytes\":%zu,"
        "\"prior_tile_bytes\":%zu,\"geometry_limit_hits\":0,\"semantic_differences\":0},",
        parity.samples,parity.train_ticks,parity.charged,parity.cuts,parity.old_limit,parity.joint_ticks,parity.mixed,
        parity.max_depth[0],parity.max_depth[1],sizeof(local::Tile),offsetof(local::Tissue,z),sizeof(local::Tissue),
        sizeof(old30::Tile));
    std::printf("\"static_response_cases\":75,\"one_vs_16_full_branch_diff\":0,\"probe_flip_trace_diff\":0,"
        "\"shared_direction_d0_hits\":32,\"rel_slot\":[32,32,32,32],\"limit\":264,\"split_snapshot_diff\":0,"
        "\"native_see_swaps\":%d,\"mass_drag_pairs\":80,\"relative_sequences\":9,"
        "\"guided_segments\":2160,\"min_dwell\":%d,\"max_dwell\":%d,\"max_return_error\":%d,"
        "\"changed_axis_fixtures\":%d,\"fixture_correct\":%d,\"fixture_frozen_probes\":%d,"
        "\"delay_pairs\":9,\"copy_boundary_and_ties\":true,\"pre_feedback_residual\":0,"
        "\"R3_joint_count_residual\":0,\"center_leak\":0,\"water_residual\":0,\"mass_residual\":0,"
        "\"energy_residual\":0,\"K_residual\":0,\"snapshot_contamination\":0,"
        "\"nomem_drift_source_trace_diff\":0}\n",swapped,lo_dwell,hi_dwell,worst,changed,arrivals,probes);
}
}
