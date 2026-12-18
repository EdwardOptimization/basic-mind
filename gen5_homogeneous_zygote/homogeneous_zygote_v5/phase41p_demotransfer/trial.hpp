#pragma once
#include "closed.hpp"
namespace demo41 {
constexpr int milestones[]={0,8,16,32,64};
struct Feedback {
    int delivered,undelivered,nonzero;
    bool pending;
    void accept(){
        delivered+=pending;pending=false;
    }
    void observe(int chem){
        assert(!pending);
        pending=chem!=0;nonzero+=pending;
        assert(nonzero==delivered+int(pending));
    }
    void finish(){
        undelivered+=pending;pending=false;
        assert(delivered+undelivered==nonzero);
    }
};
struct Trial {
    int kind,cap;
    const DNA* gene;
    const Setup* env;
    // Only join geometric replay when the two command vectors are identical.
    bool shared;
    V geom_axis;
};
struct Motion {V cmd,applied;int chem;};
struct Witness {Lagoon s;Transit pipe;Motion motion;};
struct Work {
    Setup env;
    Closed4Arm source;
    State live,probe,guard;
    Agent birth;
    Lagoon native;
    Witness witness[192];
    bool have_witness;
};
struct Output {Run& r;Probe* p;Trace& trace;Sensory* channels;};
inline void same_state(const State& a,const State& b,int kind){
    assert(eq(a.scene,b.scene)&&eq(a.pipe,b.pipe));
    if(!kind)assert(eq(a.ag.p,b.ag.p));
    else assert(eq(a.ag.mem,b.ag.mem));
}
inline void snapshot(State& dst,const State& src,int kind){
    duplicate(dst.scene,src.scene);duplicate(dst.pipe,src.pipe);
    copy_agent(dst.ag,src.ag,kind);
}
inline Motion step(State& state,const Trial& tr,int t,bool freeze,int guide_dir,
                   Sensory* sensory=nullptr,int record_at=0){
    Lagoon& s=state.scene;Animal& a=s.a[0];
    assert(t==s.clock&&a.e>0&&t==a.aliveTicks);
    Sense f{};Patch film{};
    see(s,0,film,f);
    const Sense& raw=afferent(state.pipe,f,a,t);
    if(t<a.ds)assert(eq(raw,Sense{}));
    int bill=0;
    V cmd{};
    if(!tr.kind){
        Pool& p=state.ag.p;
        assert(p.n>0&&p.n<=tr.cap);
        Motor mot{};
        if(freeze){
            int cost=upkeep(p);
            mot=probe_tick(Frozen,p,*tr.gene,raw,a.flow,a.e,tr.cap,Fixed,bill);
            assert(bill==cost/2048&&p.frac==cost%2048);
        }else mot=tick(p,*tr.gene,raw,a.flow,a.e,tr.cap,Intact,bill);
        cmd=thrust(mot);
    }else{
        int y[12]={};
        PublicState& mem=state.ag.mem;
        cmd=policy(tr.kind,mem,raw,a.flow,freeze,y);
        if(tr.shared&&guide_dir<0){
            assert(tr.kind==CopyDemo);
            V geo=replay(tr.geom_axis);
            assert(eq(geo,cmd));
            cmd=geo;
        }
        if(sensory){
            for(int k=0;k<12;k++)sensory->y[record_at*12+k]=y[k];
            for(int k=0;k<3;k++)sensory->v[record_at*3+k]=mem.value[k];
            sensory->cmd_x[record_at]=cmd.x;sensory->cmd_y[record_at]=cmd.y;
        }
    }
    V own=efferent(state.pipe,cmd,a,t);
    if(t<a.da)assert(!norm2(own));
    V applied=guide_dir>=0?guide(centre(s,24),a.p,a.v,guide_dir,t):own;
    int bef=a.income-a.loss;
    advance_closed(s,applied,bill);
    return {cmd,applied,a.income-a.loss-bef};
}
inline void trace_tick(Trace& tr,const Animal& a,Motion motion,int ix,int n){
    tr.energy[ix]=a.e;tr.chem[ix]=motion.chem;tr.n[ix]=n;
    tr.ux[ix]=motion.applied.x;tr.uy[ix]=motion.applied.y;
    tr.x[ix]=a.p.x;tr.y[ix]=a.p.y;
}
inline void account(Run& r,const State& s,const Feedback& k,int kind,bool demo){
    const Animal& a=s.scene.a[0];
    const L z=L(a.income)-a.loss-BASE*a.aliveTicks-a.motor-a.rent-a.hurt;
    const L y=a.e-BIRTH,clip=std::max<L>(0,-BIRTH-z);
    assert(y==z+clip && k.nonzero==k.delivered+k.undelivered);
    if(demo){
        r.demo_steps=a.aliveTicks;r.demo_alive=a.e>0;r.demo_energy=a.e;r.demo_income=a.income;
        r.demo_loss=a.loss;r.demo_absorbed=a.absorbed;r.demo_motor=a.motor;r.demo_hurt=a.hurt;
        r.demo_rent=a.rent;r.demo_hits=a.hits;r.demo_Z=z;r.demo_Y=y;r.demo_clip=clip;
        r.demo_nonzero=k.nonzero;r.demo_delivered=k.delivered;r.demo_undelivered=k.undelivered;
        for(int j=0;j<6;j++)r.demo_draw[j]=s.scene.extracted[j];
        r.demo_N=a.e?cells(s,kind):0;
        for(int j=0;j<3;j++)r.demo_bands[j]=kind?s.ag.mem.value[j]:0;
    }else{
        r.test_steps=a.aliveTicks;r.test_alive=a.e>0;r.test_energy=a.e;r.test_income=a.income;
        r.test_loss=a.loss;r.test_absorbed=a.absorbed;r.test_motor=a.motor;r.test_hurt=a.hurt;
        r.test_rent=a.rent;r.test_hits=a.hits;r.test_Z=z;r.test_Y=y;r.test_clip=clip;
        r.test_nonzero=k.nonzero;r.test_delivered=k.delivered;r.test_undelivered=k.undelivered;
        for(int j=0;j<6;j++)r.test_draw[j]=s.scene.extracted[j];
        r.test_N=a.e?cells(s,kind):0;
        for(int j=0;j<3;j++)r.test_bands[j]=kind?s.ag.mem.value[j]:0;
    }
}
inline void inspect(Work& w,const Trial& tr,Output o,int slot,int delivered){
    auto& r=o.r;auto& z=o.p[slot];
    State& q=w.probe;const State& main=w.live;
    assert(slot>=0&&slot<6&&!z.executed&&main.scene.a[0].e>0);
    snapshot(w.guard,main,tr.kind);
    copy_agent(q.ag,main.ag,tr.kind);
    reset(q,tr.env->receptor.s,tr.kind);
    auto& s=q.scene;auto& a=s.a[0];
    for(int& e:s.eps)e=0;
    z.executed=1;z.after_steps=main.scene.clock;z.delivered=delivered;
    z.snap_n=cells(q,tr.kind);z.first_t=z.first_basin=z.first_band=-1;
    for(int t=0;t<80&&a.e;t++){
        step(q,tr,t,true,-1);
        int basin=boxof(s,a.p),b=band(basin,tr.env->perm_r);
        if(a.e&&b>=0&&z.first_t<0){z.first_t=t;z.first_band=b;z.first_basin=basin;}
        assert(!a.loss&&!a.income);
    }
    if(!tr.kind){
        frozen_check(main.ag.p,q.ag.p);
        z.edge_slots=18L*z.snap_n;
    }else assert(eq(main.ag.mem,q.ag.mem));
    same_state(w.guard,main,tr.kind);
    z.final_basin=boxof(s,a.p);z.steps=a.aliveTicks;z.alive=a.e>0;z.energy=a.e;
    z.income=a.income;z.loss=a.loss;z.absorbed=a.absorbed;z.motor=a.motor;
    z.hurt=a.hurt;z.rent=a.rent;z.hits=a.hits;
    z.Z=-BASE*z.steps-z.motor-z.hurt-z.rent;z.Y=z.energy-BIRTH;
    z.clip=std::max<L>(0,-BIRTH-z.Z);
    assert(z.Y==z.Z+z.clip);
    for(int i=0;i<6;i++){
        z.draw[i]=s.extracted[i];z.total+=z.draw[i];
        if(i/2==r.rec_rule)z.positive+=z.draw[i];
    }
    z.signed_net=2*z.positive-z.total;
    z.pass80=z.alive && z.signed_net>=1600 && z.positive*5>=4*z.total;
    z.harm80=z.alive && z.signed_net<=-1600 && z.positive*5<=z.total;
    r.n_probes++;r.probe_ticks+=z.steps;r.frozen_slots+=z.edge_slots;
    assert(r.n_probes<=5&&z.absorbed==z.total);
}


inline void metadata(Run& r,const Setup& s,int id,int code,int variant){
    const Animal& a=s.born;
    r.id=id;r.code=code;r.controller=code>=36?code-35:0;
    r.cluster=r.controller?-1:code%12;r.cap=r.controller?0:(16<<(2*(code/12)));
    r.gene_index=r.controller?-1:r.cluster*3+2;
    r.world=s.world;r.variant=variant;r.dose=variant==0?-1:variant==1?0:variant<=4?1:3;
    r.src_rule=variant>=2?(variant-2)%3:-1;r.rec_rule=s.target;
    r.seed_src=s.src;r.seed_rec=s.rec;r.salt_src=s.salt;
    for(int j=0;j<4;j++){r.perm_src[j]=s.perm_s[j];r.perm_rec[j]=s.perm_r[j];}
    for(int j=0;j<3;j++){
        r.order3[j]=s.order[j];
        r.visit[j]=r.dose<0?-1:r.dose==0?s.perm_s[j]:
                   r.dose==1?s.perm_s[j?3:r.src_rule]:s.perm_s[s.order[j]];
    }
    r.mass=a.mass;r.drag=a.drag;r.ds=a.ds;r.da=a.da;r.eye=a.eye;r.limb=a.limb;
    r.birthkey=birthkey(s.salt,0);
    r.src_axis=r.dose>0?s.perm_s[r.src_rule]:-1;r.rec_axis=s.perm_r[s.target];
    r.cache_segment=r.producing_t=-1;
}
inline void demonstration(Work& w,Trial& tr,Output o){
    Run& r=o.r;State& state=w.live;const Setup& e=*tr.env;
    copy_agent(state.ag,w.birth,tr.kind);
    Feedback k{};
    if(r.dose<0){
        reset(state,e.receptor.s,tr.kind);
        account(r,state,k,tr.kind,true);
        return;
    }
    w.source.init(e.src,e.born,e.perm_s,r.src_rule<0?0:r.src_rule,r.dose==0);
    reset(state,w.source.s,tr.kind);
    DemoCache cache{};cache.produced=cache.segment=-1;
    auto& s=state.scene;auto& a=s.a[0];
    for(int t=0;t<96&&a.e;t++){
        int j=t/32,dir=r.visit[j],n=cells(state,tr.kind);
        if(tr.kind==CopyDemo){
            if(t%32==0)cache.axis[j]=rotate(cardinal(dir),inverse(a.limb));
            if(r.dose>0)remember(state.ag.mem,cache,t,a.flow);
        }
        k.accept();int before=a.absorbed;
        Motion m=step(state,tr,t,false,dir,o.channels,t);
        k.observe(m.chem);trace_tick(o.trace,a,m,t,n);r.demo_cell_ticks+=n;
        o.trace.uptake[t]=a.absorbed-before;
        r.dwell[j]+=boxof(s,a.p)==24+delta(dir);
        r.tastes[j]+=a.absorbed>before;
        if(t%32==31){r.return_error[j]=norm(a.p-centre(s,24));r.completed[j]=1;}
    }
    k.finish();
    if(tr.kind==CopyDemo){
        r.max_flow=cache.maxflow;r.producing_t=cache.produced;r.cache_segment=cache.segment;
        r.cache_x=state.ag.mem.axis.x;r.cache_y=state.ag.mem.axis.y;
        if(r.dose>0){
            tr.geom_axis=rotate(cardinal(r.src_axis),inverse(a.limb));
            tr.shared=eq(state.ag.mem.axis,tr.geom_axis);
            r.shared_geom=tr.shared;
        }
    }
    account(r,state,k,tr.kind,true);
}
inline void recipient(Work& w,const Trial& tr,Output o){
    Run& r=o.r;
    for(int b=0;b<6;b++){
        o.p[b].slot=b;o.p[b].run_id=r.id;o.p[b].k=b==5?-1:milestones[b];
    }
    r.first_t=r.first_band=r.first_basin=r.first_K=-1;
    if(!r.demo_alive){r.pre_dead=1;return;}
    State& state=w.live;
    reset(state,tr.env->receptor.s,tr.kind);
    const bool replay_check=tr.kind==NoMem||tr.kind==Drift0;
    auto& s=state.scene;auto& a=s.a[0];
    Feedback k{};
    inspect(w,tr,o,0,0);
    int next=1;
    for(int t=0;t<192&&a.e;t++){
        int n=cells(state,tr.kind),before=a.absorbed;
        k.accept();
        Motion m=step(state,tr,t,false,-1,o.channels,t+96);
        k.observe(m.chem);
        trace_tick(o.trace,a,m,96+t,n);
        o.trace.uptake[96+t]=a.absorbed-before;
        if(replay_check){
            auto& v=w.witness[t];
            if(!w.have_witness){duplicate(v.s,s);duplicate(v.pipe,state.pipe);v.motion=m;}
            else assert(eq(v.s,s)&&eq(v.pipe,state.pipe)&&eq(v.motion,m));
        }
        r.test_cell_ticks+=n;
        if(t>=128)r.test_late_ticks+=n;
        if(r.first_t==-1){
            r.pre_ticks++;r.pre_cells+=n;
            int j=boxof(s,a.p),b=band(j,tr.env->perm_r);
            if(a.e&&b>=0){
                r.first_t=t;r.first_band=b;r.first_K=k.delivered;r.first_basin=j;r.first_n=n;
                if(r.first_K)r.pre_feedback=1;
                else if(b==r.rec_rule)r.pre_good=1;
                else r.pre_bad=1;
            }
        }
        if(a.e&&next<5&&k.delivered==milestones[next]){
            inspect(w,tr,o,next,k.delivered);next++;
        }
    }
    if(a.e&&k.delivered<64)inspect(w,tr,o,5,k.delivered);
    k.finish();
    if(r.first_t<0){
        if(!a.e)r.pre_dead=1;
        else if(k.delivered)r.pre_feedback=1;
        else r.pre_never=1;
    }
    assert(r.pre_good+r.pre_bad+r.pre_dead+r.pre_feedback+r.pre_never==1);
    assert(!r.pre_good||r.first_K==0);
    if(replay_check)w.have_witness=true;
    account(r,state,k,tr.kind,false);
}
// GeomCopy shares a guide-only physical demonstration with CopyDemo. Axis
// equality is tested before taking a common trajectory; divergent controllers
// are fully integrated separately from the restored recipient field.
inline void geometry(Work& w,const Trial& tr,Output copy,Output geo,int gid){
    auto& g=geo.r;auto& a=copy.r;
    if(tr.shared){
        g=a;geo.trace=copy.trace;
        for(int j=0;j<6;j++){geo.p[j]=copy.p[j];geo.p[j].run_id=gid;}
    }else{
        // Copy only source telemetry. The test ledger starts completely empty.
        std::memcpy(&g,&a,offsetof(Run,test_steps));
        for(int i=0;i<96;i++){
            geo.trace.energy[i]=copy.trace.energy[i];geo.trace.chem[i]=copy.trace.chem[i];geo.trace.uptake[i]=copy.trace.uptake[i];
            geo.trace.x[i]=copy.trace.x[i];geo.trace.y[i]=copy.trace.y[i];
            geo.trace.ux[i]=copy.trace.ux[i];geo.trace.uy[i]=copy.trace.uy[i];
        }
        g.id=gid;
        Trial actual{GeomCopy,0,nullptr,tr.env,false,tr.geom_axis};
        w.live.ag.mem={};w.live.ag.mem.axis=tr.geom_axis;
        recipient(w,actual,geo);
    }
    g.id=gid;g.code=40;g.controller=GeomCopy;
    g.cache_x=tr.geom_axis.x;g.cache_y=tr.geom_axis.y;
    g.cache_segment=g.producing_t=-1;g.max_flow=0;
}
} // namespace demo41

