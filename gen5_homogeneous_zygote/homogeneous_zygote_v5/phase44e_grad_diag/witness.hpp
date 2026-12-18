#pragma once
#include "trial.hpp"
namespace demo42 {
struct ProofStats { int frozen_ticks=0,algebra=0,branches=0,ticks=0,ties=0,probes=0,zero_contrasts=0; };
inline void load_proof(local::Network& n,bool grow,ProofStats& z){
    FILE* file=std::fopen(grow?"../build/Constructed-Grow.bin":"../build/Constructed-1Cell.bin","rb");
    REQUIRE(file);
    local::Program p{};
    EXACT("witness.bytes",std::fread(&p,1,sizeof(p),file),size_t(266));
    REQUIRE(std::fgetc(file)==EOF);std::fclose(file);
    int count=0;
    for(auto q:p.q)count+=q!=0;
    EXACT("witness.nonzero",count,28);
    EXACT("witness.growth_weight",p.q[265],grow?16:-16);
    n.load(p);
    for(int side=0;side<4;side++)for(bool out:{false,true})for(int a=0;a<=16;a++)for(int j=-8;j<=8;j++){
        local::Vec x{},y{};
        for(int m=0;m<3;m++){
            x.v[3+m]=float((a+5*m)%17)/16;
            y.v[m]=out?float((a*173+11*m)%1025)/4096:0;
            y.v[3+m]=float(a%7)/8;
        }
        const float f=float(j)/8;
        auto resp=n.eval(n.self(x),y,side,out,0.375f,f);
        float read=0;
        for(int m=0;m<3;m++){
            float h=std::max(0.f,7*y.v[m]+2*f+(out?2:0)-3.125f);
            if(!out)EXACT("witness.no_internal_write",h,0);
            EXACT("witness.write",resp.v[3+m],7.9375f*h);
            read+=16*std::max(0.f,x.v[3+m]+y.v[m]-1);
        }
        for(int k:{0,1,2,6,7})EXACT("witness.zeros",resp.v[k],0);
        EXACT("witness.read",resp.v[8],read);
        EXACT("witness.g",resp.v[9],grow?1:-1);
        z.algebra++;
    }
}
// The only differences permitted by the two programs are the unused split
// requests and their random tie draws. Audit each against its own exact tape.
inline void twin_step(State& a,State& b,Trial& x,Trial& y,int t,int d,bool fixed,
                      U birth_rng,U& expected,ProofStats& z){
    L left[8]{},right[8]{};
    auto m=step(a,x,t,fixed,d,nullptr,0,left);
    auto n=step(b,y,t,fixed,d,nullptr,0,right);
    REQUIRE(eq(left,right));REQUIRE(eq(m,n));REQUIRE(eq(a.scene,b.scene));REQUIRE(eq(a.pipe,b.pipe));
    const auto& r=a.ag.tissue;const auto& s=b.ag.tissue;
    EXACT("one.n",r.n,1);EXACT("grow.n",s.n,1);
    REQUIRE(r.z[0].rect.same(s.z[0].rect));REQUIRE(eq(r.z[0].x,s.z[0].x));
    REQUIRE(r.outer==4);REQUIRE(s.outer==4);REQUIRE(!r.inner);REQUIRE(!s.inner);
    REQUIRE(!std::memcmp(r.first,s.first,2*sizeof(int)));
    REQUIRE(!std::memcmp(r.edges,s.edges,4*sizeof(local::Contact)));
    EXACT("one.rng",r.rng,birth_rng);
    if(!fixed){roll(expected);z.ties++;}else z.frozen_ticks++;
    EXACT("grow.rng",s.rng,expected);
    EXACT("eq.frac",r.frac,s.frac);EXACT("eq.frac0",a.frac0,b.frac0);
    auto& l=a.meter;auto& k=b.meter;
    EXACT("one.requests",l.requests,0);EXACT("grow.requests",k.requests,fixed?0:t+1);
    EXACT("eq.cells",l.cells,k.cells);EXACT("eq.exterior",l.exterior,k.exterior);
    EXACT("eq.interior",l.interior,k.interior);EXACT("eq.bytes",l.active_bytes,k.active_bytes);
    EXACT("eq.maint",l.maint,k.maint);EXACT("eq.split",l.split,k.split);
    EXACT("eq.axon",l.axon,k.axon);EXACT("eq.term",l.terminal,k.terminal);
    EXACT("eq.geom",l.geom,k.geom);z.ticks++;
}
inline ProofStats proof_cases(){
    ProofStats z{};
    local::Network one,grow;load_proof(one,false,z);load_proof(grow,true,z);
    auto mem=std::make_unique<Work>();auto& w=*mem;
    auto pair=std::make_unique<State[]>(4);
    auto& a=pair[0];auto& b=pair[1];auto& f=pair[2];auto& g=pair[3];
    for(int j=0;j<12;j++){
        auto& e=w.env;e.init(j,285712640,285843712,16,w.native);
        for(int v=0;v<8;v++){
            Run r{};metadata(r,e,0,82,v);
            diag42::locate("witness-demo");
            Trial x{OneCell,16,nullptr,&e,false,{},&one},y{Grow,1,nullptr,&e,false,{},&grow};
            a.ag.tissue.start(e.salt);b.ag.tissue.start(e.salt);
            const U seed=a.ag.tissue.rng;U expected=seed;
            if(v>0){
                w.source.init(e.src,e.born,e.perm_s,v==1?0:int(r.src_rule),v==1);
                reset(a,w.source.s,OneCell);reset(b,w.source.s,Grow);
                for(int t=0;t<96&&a.scene.a[0].e;t++)
                    twin_step(a,b,x,y,t,int(r.visit[t/32]),false,seed,expected,z);
                if(!a.scene.a[0].e){z.branches++;continue;}
            }
            diag42::locate("witness-rec");
            reset(a,e.receptor.s,OneCell);reset(b,e.receptor.s,Grow);
            auto probe=[&](){
                auto save=diag42::here;diag42::locate("witness-probe");
                f.ag.tissue.copy(a.ag.tissue);g.ag.tissue.copy(b.ag.tissue);
                reset(f,e.receptor.s,OneCell);reset(g,e.receptor.s,Grow);
                for(int m=0;m<6;m++)f.scene.eps[m]=g.scene.eps[m]=0;
                for(int t=0;t<80&&f.scene.a[0].e;t++)twin_step(f,g,x,y,t,-1,true,seed,expected,z);
                z.probes++;diag42::here=save;
            };
            probe();int next=1,delivered=0;bool pending=false;
            for(int t=0;t<192&&a.scene.a[0].e;t++){
                auto& animal=a.scene.a[0];int net=animal.income-animal.loss;
                delivered+=pending;twin_step(a,b,x,y,t,-1,false,seed,expected,z);
                pending=animal.income-animal.loss!=net;
                if(animal.e&&next<5&&milestones[next]==delivered){probe();next++;}
            }
            if(a.scene.a[0].e&&delivered<64)probe();
            z.branches++;
        }
        for(int kind:{NoMem,Drift0}){
            w.birth.mem={};w.have_witness=false;L reward[3]{},shortR[3]{};
            for(int src=0;src<3;src++){
                Run r{};Probe p[6]{};Trace trace{};Output out{r,p,trace,nullptr};
                metadata(r,e,0,35+kind,5+src);Trial tr{kind,16,nullptr,&e,false,{}};
                demonstration(w,tr,out);REQUIRE(r.demo_alive);
                recipient(w,tr,out); // Full scene, pipe and motion equality per recipient tick.
                reward[src]=std::max<L>(0,r.test_energy-BIRTH);
                EXACT("control.same_R192",reward[src],reward[0]);
                shortR[src]=std::max<L>(0,trace.energy[96+127]-BIRTH);
                EXACT("control.same_R128",shortR[src],shortR[0]);
            }
            EXACT("control.contrast",3*reward[e.target]-reward[0]-reward[1]-reward[2],0);
            EXACT("control.contrast128",3*shortR[e.target]-shortR[0]-shortR[1]-shortR[2],0);
            z.zero_contrasts++;
        }
    }
    EXACT("proof.branches",z.branches,96);
    EXACT("proof.tape",z.ticks,z.ties+z.frozen_ticks);
    return z;
}
} // namespace demo42
