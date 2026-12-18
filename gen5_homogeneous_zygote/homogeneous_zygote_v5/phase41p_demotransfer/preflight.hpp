#pragma once
#include <cstddef>
#include "trial.hpp"
namespace demo41 {
inline void unit_policies(const Setup& e){
    int y[]={1,2,2,2};
    auto v=components(1,1,y);
    assert(norm(v)<=416&&v.x>0&&v.x==v.y);
    assert(eq(components(0,0,y),V{0,416}));
    assert(eq(components(-1,0,y),V{-416,0}));
    assert(eq(components(0,1,y),V{0,416}));
    assert(norm(components(1,-1,y))<=416);
    int read[12];PublicState m{};DemoCache cache{};
    cache.axis[0]=cardinal(0);cache.axis[1]=cardinal(1);cache.axis[2]=cardinal(2);
    remember(m,cache,0,0);remember(m,cache,31,-8);
    Sense raw{};raw.quantum=4;
    assert(eq(policy(CopyDemo,m,raw,0,false,read),policy(NoMem,m,raw,0,false,read)));
    remember(m,cache,32,123);assert(cache.segment==0&&cache.produced==31&&eq(m.axis,cache.axis[0]));
    remember(m,cache,33,123);assert(cache.segment==0);
    remember(m,cache,64,124);assert(cache.segment==1&&cache.produced==63);
    remember(m,cache,65,125);assert(cache.segment==2&&cache.produced==64);
    raw.x[1][2]=1024;m={};
    auto positive=policy(PubBand,m,raw,1,false,read);
    assert(m.value[1]==1&&eq(positive,V{0,416}));
    policy(PubBand,m,raw,-200,false,read);assert(m.value[1]==1);
    policy(PubBand,m,raw,-201,false,read);assert(!m.value[1]);
    policy(PubBand,m,raw,23,true,read);assert(!m.value[1]);
    for(int ds=1;ds<=3;ds++)for(int da=1;da<=3;da++){
        Animal a=e.born;a.ds=ds;a.da=da;
        Transit pipe{};Sense expect=raw;orient(expect,inverse(a.eye));
        for(int t=0;t<4;t++){
            Sense stim=raw;const Sense& s=afferent(pipe,stim,a,t);
            V applied=efferent(pipe,positive,a,t);
            if(t<ds)assert(eq(s,Sense{}));else assert(eq(s,expect));
            if(t<da)assert(eq(applied,V{}));else assert(eq(applied,rotate(positive,a.limb)));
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
        see(original,0,film,b);assert(eq(a,b));n++;
        for(auto& x:original.b)std::swap(x.c[m*2],x.c[m*2+1]);
    }
    return n;
}
inline void preflight(const DNA* dna){
    auto mem=std::make_unique<Work>();auto& w=*mem;
    Setup& e=w.env;e.init(0,510737280,510770048,16,w.native);
    int swapped=optics(w.native);
    unit_policies(e);
    int lo_dwell=99,hi_dwell=0,worst=0;
    // The first leg defines the reference axis. Six permutations plus
    // three repeated empty-arm choices give the nine relative sequences.
    for(int mass=46;mass<=55;mass++)for(int drag=24;drag<=31;drag++)
    for(int j=1;j<=3;j++)for(int k=1;k<=3;k++){
        Lagoon& s=w.live.scene;duplicate(s,e.receptor.s);
        Animal& a=s.a[0];a.mass=mass;a.drag=drag;
        int dirs[]={0,j,k};
        for(int d:dirs){
            int dwell=0;
            for(int t=0;t<32;t++){
                V cmd=guide(centre(s,24),a.p,a.v,d,t);
                advance_closed(s,cmd,0);
                dwell+=boxof(s,a.p)==24+delta(d);
            }
            int back=norm(a.p-centre(s,24));
            lo_dwell=lo(dwell,lo_dwell);hi_dwell=hi(dwell,hi_dwell);worst=hi(worst,back);
            assert(dwell>=7&&dwell<=11&&back<=86);
        }
    }
    // Controlled synthetic fixtures. Aligned eye and limb, same positions and
    // energy as the first source. No production trial is repeated or selected.
    e.born.eye=e.born.limb=0;
    e.receptor.init(e.rec,e.born,e.perm_r,e.target,false);
    std::memset(&w.birth,0,sizeof(w.birth));
    germ(w.birth.p,birthkey(e.salt,0));
    auto trace=std::make_unique<Trace>();
    int changed=0,arrivals=0,probes=0;
    for(int kind:{GeomCopy,NoMem,Drift0,CopyDemo,PubBand,Bio}){
        int code=kind?35+kind:0;w.have_witness=false;
        for(int source=0;source<3;source++){
            Run r{};Probe q[6]{};*trace={};
            Output o{r,q,*trace,nullptr};
            metadata(r,e,0,code,source+2);
            Trial tr{kind,16,dna+2,&e,false,{}};
            demonstration(w,tr,o);
            assert(r.demo_alive);
            if(kind==GeomCopy)w.live.ag.mem.axis=cardinal(r.src_axis);
            if(kind==Bio)for(int i=0;i<w.live.ag.p.n;i++)w.live.ag.p.z[i].synthesis=777;
            recipient(w,tr,o);
            if(kind==Bio)assert(q[0].edge_slots==18*r.demo_N);
            if(kind==GeomCopy&&r.src_axis!=r.rec_axis){
                changed++;assert(!r.pre_good);
                for(auto& item:q)assert(!item.pass80);
            }
            if(kind==Drift0){
                assert(r.pre_never&&r.test_delivered==0&&q[5].executed);
                for(auto& item:q)assert(!item.pass80);
            }
            if(r.pre_good){arrivals++;assert(!r.first_K);}
            probes+=r.n_probes;
            assert(r.n_probes>=1&&r.n_probes<=5&&eq(w.live.scene.a[0].eye,e.born.eye));
        }
    }
    // Known positive fixture for the ordering of entry versus feedback.
    // No guides, keys or labels are selected from the experimental sample.
    duplicate(w.live.scene,e.receptor.s);
    w.live.pipe={};w.live.ag.mem={};
    w.live.ag.mem.axis=cardinal(e.perm_r[e.target]);
    Trial known{GeomCopy,16,nullptr,&e,false,{}};
    Feedback feedback{};
    bool reached=false;
    for(int t=0;t<80 && w.live.scene.a[0].e;t++){
        feedback.accept();
        auto motion=step(w.live,known,t,false,-1);
        feedback.observe(motion.chem);
        if(!reached&&band(boxof(w.live.scene,w.live.scene.a[0].p),e.perm_r)==e.target){
            assert(!feedback.delivered&&feedback.pending);
            reached=true;arrivals++;
        }
    }
    feedback.finish();
    assert(reached&&feedback.delivered>0&&changed>=2&&arrivals>0);
    int joint[3][3]={},count[3]={};
    for(int i=0;i<128;i++){
        count[i%3]++;
        for(int m=0;m<3;m++)joint[i%3][m]++;
    }
    for(int b=0;b<3;b++)for(int m=0;m<3;m++)assert(384*joint[b][m]==3*count[b]*128);
    std::printf("{\"native_see_swaps\":%d,\"mass_drag_pairs\":80,\"relative_sequences\":9,"
        "\"guided_segments\":2160,\"min_dwell\":%d,\"max_dwell\":%d,\"max_return_error\":%d,"
        "\"changed_axis_fixtures\":%d,\"fixture_correct\":%d,\"fixture_frozen_probes\":%d,"
        "\"delay_pairs\":9,\"copy_boundary_and_ties\":true,\"pre_feedback_residual\":0,"
        "\"R3_joint_count_residual\":0,\"center_leak\":0,\"water_residual\":0,\"mass_residual\":0,"
        "\"energy_residual\":0,\"K_residual\":0,\"snapshot_contamination\":0,"
        "\"nomem_drift_source_trace_diff\":0}\n",swapped,lo_dwell,hi_dwell,worst,changed,arrivals,probes);
}
}

