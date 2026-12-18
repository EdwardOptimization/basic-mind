#pragma once
#include "closed.hpp"
namespace demo42 {
constexpr int milestones[]={0,8,16,32,64};
struct Feedback {
    int delivered,undelivered,nonzero;
    bool pending;
    void accept(){
        delivered+=pending;pending=false;
    }
    void observe(int chem){
        REQUIRE(!pending);
        pending=chem!=0;nonzero+=pending;
        REQUIRE(nonzero==delivered+int(pending));
    }
    void finish(){
        undelivered+=pending;pending=false;
        REQUIRE(delivered+undelivered==nonzero);
    }
};
struct Trial {
    int kind,cap;
    const DNA* gene;
    const Setup* env;
    // Only join geometric replay when the two command vectors are identical.
    bool shared;
    V geom_axis;
    const local::Network* net=nullptr;
};
struct Motion {V cmd,applied;int chem;};
struct Witness {Lagoon s;Transit pipe;Motion motion;};
struct Work {
    Setup env;
    Closed4Arm source;
    State live,probe,guard;
    Agent birth;
    Lagoon native;
    Witness witness[320];
    bool have_witness;
};
struct Output {Run& r;Probe* p;Trace& trace;Sensory* channels;};
inline void same_state(const State& a,const State& b,int kind){
    {REQUIRE(eq(a.scene,b.scene));REQUIRE(eq(a.pipe,b.pipe));}
    if(!kind)REQUIRE(eq(a.ag.p,b.ag.p));
    else if(kind>=Trained)REQUIRE(a.ag.tissue.same(b.ag.tissue));
    else REQUIRE(eq(a.ag.mem,b.ag.mem));
    {REQUIRE(eq(a.meter,b.meter));REQUIRE(a.frac0==b.frac0);}
}
inline void snapshot(State& dst,const State& src,int kind){
    duplicate(dst.scene,src.scene);duplicate(dst.pipe,src.pipe);
    copy_agent(dst.ag,src.ag,kind);dst.meter=src.meter;dst.frac0=src.frac0;
}
// Read-only duplicate evaluations at the same inputs. channel with no RNG
// argument is a pure function of the delivered frame and channel index.
constexpr L SIDE_UNITS=65536;
inline L wall_units(double len){
    L u=L(len*SIDE_UNITS);
    EXACT("witness.dyadic_units",double(u),len*SIDE_UNITS);
    REQUIRE(u>0);
    return u;
}
inline void wall_response(const State& st,const Trial& tr,const Sense& raw,int t,L* totals){
    const auto& a=st.scene.a[0];
    const auto& tissue=st.ag.tissue;
    local::Vec y[4];
    for(int q=0;q<4;q++)for(int j=0;j<8;j++)
        y[q].v[j]=channel(raw,(j+2*(j>=6))*64+16*q,nullptr)/4096.0f;
    const float E=local::clip(a.e/41000.0f-1.0f),f=local::clip(a.flow/2048.0f);
    L units=0;
    for(int i=0;i<tissue.n;i++){
        auto& tile=tissue.z[i];
        for(int j=tissue.first[i];j<tissue.first[i+1];j++){
            auto edge=tissue.edges[j];if(edge.other>=0)continue;
            const L u=wall_units(edge.len);units+=u;
            auto d=tr.net->eval(tr.net->self(tile.x),y[edge.side],edge.side,true,E,f);
            float a0=d.v[8];REQUIRE(std::isfinite(a0));REQUIRE(a0>=0);
            for(int n=0;n<=(t<16?4:0);n+=4){
                totals[n]+=u;totals[n+1]+=u*(a0>0);totals[n+2]+=u*(a0>=1);totals[n+3]+=u*(a0>1);
            }
        }
    }
    EXACT("witness.read_perimeter",units,4*SIDE_UNITS);
}
inline void wall_snapshot(const local::Tissue& tissue,Run& r){
    L* d=r.wall_end;
    for(int i=0;i<tissue.n;i++){
        const auto& v=tissue.z[i].x.v;
        for(int m=0;m<3;m++)EXACT("witness.source_invariant",v[m],0.0f);
        for(int j=tissue.first[i];j<tissue.first[i+1];j++){
            auto edge=tissue.edges[j];if(edge.other>=0)continue;
            const L u=wall_units(edge.len);d[0]+=u;
            bool wrong=false,any=false;
            for(int m=0;m<3;m++){
                bool nz=v[3+m]>0;
                d[1+m]+=u*nz;d[4+m]+=u*(v[3+m]==1.0f);
                wrong|=nz&&m!=r.src_rule;any|=nz;
            }
            d[7]+=u*wrong;d[8]+=u*any;
        }
    }
    EXACT("witness.end_perimeter",d[0],4*SIDE_UNITS);
}
struct Frame {Sense light,raw;};
inline Motion step(State& state,const Trial& tr,int t,bool freeze,int guide_dir,
                   Sensory* sensory=nullptr,int record_at=0,L* wall=nullptr,Frame* frame=nullptr){
    diag42::here.tick=t;
    Lagoon& s=state.scene;Animal& a=s.a[0];
    {REQUIRE(t==s.clock);REQUIRE(a.e>0);REQUIRE(t==a.aliveTicks);}
    Sense f{};Patch film{};
    see(s,0,film,f);if(frame)duplicate(frame->light,f);
    const Sense& raw=afferent(state.pipe,f,a,t);if(frame)duplicate(frame->raw,raw);
    if(t<a.ds)REQUIRE(eq(raw,Sense{}));
    int bill=0;
    V cmd{};
    if(!tr.kind){
        Pool& p=state.ag.p;
        {REQUIRE(p.n>0);REQUIRE(p.n<=tr.cap);}
        Motor mot{};
        local::Meter& x=state.meter;
        x.exterior+=peripheral(p)/4;x.interior+=p.bonded-p.pruned;x.maint+=upkeep(p)/2048;
        x.cells+=p.n;x.active_bytes+=sizeof(Pool)-(CAP-p.n)*sizeof(Cell);
        int d=p.divisions,l=p.deaths,b=p.bonded,a0=p.created;
        if(freeze){
            int cost=upkeep(p);
            mot=probe_tick(Frozen,p,*tr.gene,raw,a.flow,a.e,tr.cap,Fixed,bill);
            {REQUIRE(bill==cost/2048);REQUIRE(p.frac==cost%2048);}
        }else mot=tick(p,*tr.gene,raw,a.flow,a.e,tr.cap,Intact,bill);
        x.split+=10*(p.divisions-d)-5*(p.deaths-l);
        x.axon+=p.bonded-b;x.terminal+=2*(p.created-a0);
        cmd=thrust(mot);
    }else if(tr.kind>=Trained){
        REQUIRE(tr.net);
        if(wall && (tr.kind==OneCell||tr.kind==Grow))wall_response(state,tr,raw,t,wall);
        cmd=thrust(state.ag.tissue.decide(*tr.net,raw,a.e,a.flow,tr.cap,freeze,bill,state.meter));
    
    }else{
        int y[12]={};
        PublicState& mem=state.ag.mem;
        state.meter.active_bytes+=tr.kind==ExitBand?sizeof(Transient)+3*sizeof(int):tr.kind==FleeNoMem46?sizeof(Transient):tr.kind==PubBand?3*sizeof(int):tr.kind==CopyDemo?sizeof(V):0;
        cmd=policy(tr.kind,mem,raw,a.flow,freeze,y);
        if(tr.shared&&guide_dir<0){
            REQUIRE(tr.kind==CopyDemo);
            V geo=replay(tr.geom_axis);
            REQUIRE(eq(geo,cmd));
            cmd=geo;
        }
        if(sensory){
            for(int k=0;k<12;k++)sensory->y[record_at*12+k]=y[k];
            for(int k=0;k<3;k++)sensory->v[record_at*3+k]=mem.value[k];
            sensory->cmd_x[record_at]=cmd.x;sensory->cmd_y[record_at]=cmd.y;
        }
    }
    V own=efferent(state.pipe,cmd,a,t);
    if(t<a.da)REQUIRE(!norm2(own));
    V applied=guide_dir>=0?guide(centre(s,24),a.p,a.v,guide_dir,t):own;
    int bef=a.income-a.loss;
    advance_closed(s,applied,bill);
    const auto& meter=state.meter;
    const L frac=tr.kind>=Trained?state.ag.tissue.frac:tr.kind==Bio?state.ag.p.frac:0;
    EXACT("tick.geom_limit_hits",meter.geom,0);
    EXACT("tick.rent_components",a.rent,meter.maint+meter.split+meter.axon+meter.terminal);
    EXACT("tick.maintenance",2048*meter.maint+frac,state.frac0+meter.cells+(tr.kind>=Trained?9:4)*meter.exterior+4*meter.interior);
    return {cmd,applied,a.income-a.loss-bef};
}
inline void trace_tick(Trace& tr,const Animal& a,Motion motion,int ix,int n){
    tr.energy[ix]=a.e;tr.chem[ix]=motion.chem;tr.n[ix]=n;
    tr.ux[ix]=motion.applied.x;tr.uy[ix]=motion.applied.y;
    tr.x[ix]=a.p.x;tr.y[ix]=a.p.y;tr.vx[ix]=a.v.x;tr.vy[ix]=a.v.y;
    tr.motor[ix]=a.motor;tr.hurt[ix]=a.hurt;tr.rent[ix]=a.rent;
}
inline void resources(L* data,const State& s,int kind){
    const auto& m=s.meter;
    L end=kind>=Trained?s.ag.tissue.frac:kind==Bio?s.ag.p.frac:0;
    EXACT("geom_limit_hits",m.geom,0);
    EXACT("four_component_rent",s.scene.a[0].rent,m.maint+m.split+m.axon+m.terminal);
    EXACT("maintenance_remainder",2048*m.maint+end,s.frac0+m.cells+(kind>=Trained?9:4)*m.exterior+4*m.interior);
    L values[]={m.exterior,m.interior,m.maint,m.split,m.axon,m.terminal,m.geom,m.requests,
                m.active_bytes,m.cells,s.frac0,end};
    std::copy(values,values+12,data);
}
inline void account(Run& r,const State& s,const Feedback& k,int kind,bool demo){
    const Animal& a=s.scene.a[0];
    const L z=L(a.income)-a.loss-BASE*a.aliveTicks-a.motor-a.rent-a.hurt;
    const L y=a.e-BIRTH,clip=std::max<L>(0,-BIRTH-z);
    EXACT("net_energy",y,z+clip);
    EXACT("nonzero_feedback",k.nonzero,k.delivered+k.undelivered);
    if(kind>=Trained){
        auto& tissue=s.ag.tissue;
        auto depth=demo?r.demo_depth:r.test_depth;
        for(int i=0;i<tissue.n;i++)for(int j=0;j<2;j++)
            depth[j]=std::max<L>(depth[j],tissue.z[i].rect.depth[j]);
    }
    resources(demo?r.demo_resources:r.test_resources,s,kind);
    if(demo){
        if((kind==OneCell||kind==Grow)&&a.e)wall_snapshot(s.ag.tissue,r);
        r.demo_steps=a.aliveTicks;r.demo_alive=a.e>0;r.demo_energy=a.e;r.demo_income=a.income;
        r.demo_loss=a.loss;r.demo_absorbed=a.absorbed;r.demo_motor=a.motor;r.demo_hurt=a.hurt;
        r.demo_rent=a.rent;r.demo_hits=a.hits;r.demo_Z=z;r.demo_Y=y;r.demo_clip=clip;
        r.demo_nonzero=k.nonzero;r.demo_delivered=k.delivered;r.demo_undelivered=k.undelivered;
        for(int j=0;j<6;j++)r.demo_draw[j]=s.scene.extracted[j];
        r.demo_N=a.e?cells(s,kind):0;
        for(int j=0;j<3;j++)r.demo_bands[j]=(kind==PubBand||kind==ExitBand)?s.ag.mem.value[j]:0;
    }else{
        r.test_steps=a.aliveTicks;r.test_alive=a.e>0;r.test_energy=a.e;r.test_income=a.income;
        r.test_loss=a.loss;r.test_absorbed=a.absorbed;r.test_motor=a.motor;r.test_hurt=a.hurt;
        r.test_rent=a.rent;r.test_hits=a.hits;r.test_Z=z;r.test_Y=y;r.test_clip=clip;
        r.test_nonzero=k.nonzero;r.test_delivered=k.delivered;r.test_undelivered=k.undelivered;
        for(int j=0;j<6;j++)r.test_draw[j]=s.scene.extracted[j];
        r.test_N=a.e?cells(s,kind):0;
        for(int j=0;j<3;j++)r.test_bands[j]=(kind==PubBand||kind==ExitBand)?s.ag.mem.value[j]:0;
    }
}
inline void inspect(Work& w,const Trial& tr,Output o,int slot,int delivered){
    auto saved=diag42::here;
    diag42::locate("frozen",-1,slot);
    auto& r=o.r;auto& z=o.p[slot];
    State& q=w.probe;const State& main=w.live;
    {REQUIRE(slot>=0);REQUIRE(slot<6);REQUIRE(!z.executed);REQUIRE(main.scene.a[0].e>0);}
    snapshot(w.guard,main,tr.kind);
    copy_agent(q.ag,main.ag,tr.kind);
    if(r.trackA_enabled && slot==2){
        REQUIRE(tr.kind>=Trained);REQUIRE(main.scene.clock==64);
        auto &snap=q.ag.tissue;
        for(int i=0;i<snap.n;i++)for(float& x:snap.z[i].x.v)
            x=std::clamp(2.f*x,-1.f,1.f);
    }
    reset(q,tr.env->receptor.s,tr.kind);
    auto& s=q.scene;auto& a=s.a[0];
    for(int& e:s.eps)e=0;
    EXACT("probe.umax",s.umax,1000);
    for(int b=0;b<3;b++)z.snap_band_draw[b]=main.scene.extracted[2*b]+main.scene.extracted[2*b+1];
    if(tr.kind==ExitBand||tr.kind==FleeNoMem46){
        REQUIRE(eq(q.ag.mem.transient,Transient{}));
        REQUIRE(eq(main.ag.mem.value,q.ag.mem.value));
    }
    z.executed=1;z.after_steps=main.scene.clock;z.delivered=delivered;
    z.snap_n=cells(q,tr.kind);z.first_t=z.first_basin=z.first_band=-1;
    for(int t=0;t<80&&a.e;t++){
        step(q,tr,t,true,-1,o.channels,416+slot*80+t,z.read_wall);
        if(tr.shared)r.geom_checks++;
        if(tr.kind==ExitBand||tr.kind==FleeNoMem46)REQUIRE(eq(main.ag.mem.value,q.ag.mem.value));
        if(t==15){z.dx16=a.p.x-6233;z.dy16=a.p.y-6233;z.center16=boxof(s,a.p)==24;}
        int basin=boxof(s,a.p),b=band(basin,tr.env->perm_r);
        if(a.e&&b>=0&&z.first_t<0){z.first_t=t;z.first_band=b;z.first_basin=basin;}
        {REQUIRE(!a.loss);REQUIRE(!a.income);}
    }
    if(!tr.kind){
        frozen_check(main.ag.p,q.ag.p);
        z.edge_slots=18L*z.snap_n;
    }else if(tr.kind>=Trained)REQUIRE(main.ag.tissue.same(q.ag.tissue,true));
    else if(tr.kind==ExitBand||tr.kind==FleeNoMem46){
        REQUIRE(eq(main.ag.mem.value,q.ag.mem.value));REQUIRE(eq(main.ag.mem.axis,q.ag.mem.axis));
    }else REQUIRE(eq(main.ag.mem,q.ag.mem));
    resources(z.resources,q,tr.kind);
    same_state(w.guard,main,tr.kind);
    z.final_basin=boxof(s,a.p);z.steps=a.aliveTicks;z.alive=a.e>0;z.energy=a.e;
    z.income=a.income;z.loss=a.loss;z.absorbed=a.absorbed;z.motor=a.motor;
    z.hurt=a.hurt;z.rent=a.rent;z.hits=a.hits;
    z.Z=-BASE*z.steps-z.motor-z.hurt-z.rent;z.Y=z.energy-BIRTH;
    z.clip=std::max<L>(0,-BIRTH-z.Z);
    REQUIRE(z.Y==z.Z+z.clip);
    for(int i=0;i<6;i++){
        z.draw[i]=s.extracted[i];z.total+=z.draw[i];
        if(i/2==(r.trackA_enabled?r.trackA_target:r.rec_rule))z.positive+=z.draw[i];
    }
    z.signed_net=2*z.positive-z.total;
    z.pass80=z.alive && z.signed_net>=1600 && z.positive*5>=4*z.total;
    z.harm80=z.alive && z.signed_net<=-1600 && z.positive*5<=z.total;
    r.n_probes++;r.probe_ticks+=z.steps;r.frozen_slots+=z.edge_slots;
    {REQUIRE(r.n_probes<=5);REQUIRE(z.absorbed==z.total);}
    diag42::here=saved;
}


inline void metadata(Run& r,const Setup& s,int id,int code,int variant){
    const Animal& a=s.born;
    diag42::identify(code,cluster_index(code),s.world,variant);
    r.id=id;r.code=code;r.controller=controller(code);
    r.cluster=cluster_index(code);r.cap=capacity(code);
    r.gene_index=r.controller==Bio?r.cluster*3+2:r.cluster;
    r.tissue_key=r.controller>=Trained?mix(U(s.salt)^0x44e30000u):0;
    r.world=s.world;r.variant=variant;r.dose=variant==0?-1:variant==1?0:3;
    r.src_rule=variant>=2?variant-2:-1;r.rec_rule=s.target;
    r.seed_src=s.src;r.seed_rec=s.rec;r.salt_src=s.salt;
    for(int j=0;j<4;j++){r.perm_src[j]=s.perm_s[j];r.perm_rec[j]=s.perm_r[j];}
    for(int j=0;j<3;j++){
        r.order3[j]=s.order[j];
        r.visit[j]=r.dose<0?-1:r.dose==0?s.perm_s[j]:
                   s.perm_s[s.order[j]];
    }
    r.mass=a.mass;r.drag=a.drag;r.ds=a.ds;r.da=a.da;r.eye=a.eye;r.limb=a.limb;
    r.birthkey=birthkey(s.salt,0);
    r.src_axis=r.dose>0?s.perm_s[r.src_rule]:-1;r.rec_axis=s.perm_r[s.target];
    r.cache_segment=r.producing_t=-1;
}
inline void demonstration(Work& w,Trial& tr,Output o){
    diag42::locate("demonstration");
    Run& r=o.r;State& state=w.live;const Setup& e=*tr.env;
    copy_agent(state.ag,w.birth,tr.kind);
    Feedback k{};
    if(r.dose<0){
        reset(state,e.receptor.s,tr.kind);
        account(r,state,k,tr.kind,true);
        return;
    }
    w.source.init(e.src,e.born,e.perm_s,r.src_rule<0?0:r.src_rule,r.dose==0);
    EXACT("demo.umax",w.source.s.umax,1850);reset(state,w.source.s,tr.kind);
    DemoCache cache{};cache.produced=cache.segment=-1;
    auto& s=state.scene;auto& a=s.a[0];
    for(int t=0;t<96&&a.e;t++){
        int j=t/32,dir=r.visit[j],n=cells(state,tr.kind);
        if(tr.kind==CopyDemo){
            if(t%32==0)cache.axis[j]=rotate(cardinal(dir),inverse(a.limb));
            if(r.dose>0)remember(state.ag.mem,cache,t,a.flow);
        }
        k.accept();int before=a.absorbed;
        int pre[6];std::copy(s.extracted,s.extracted+6,pre);
        Motion m=step(state,tr,t,false,dir,o.channels,t,r.demo_wall);
        k.observe(m.chem);trace_tick(o.trace,a,m,t,n);r.demo_cell_ticks+=n;
        o.trace.uptake[t]=a.absorbed-before;
        for(int l=0;l<6;l++)o.trace.demo_take[t*6+l]=s.extracted[l]-pre[l];
        r.dwell[j]+=boxof(s,a.p)==24+delta(dir);
        r.tastes[j]+=a.absorbed>before;
        if(t%32==31){r.return_error[j]=norm(a.p-centre(s,24));r.completed[j]=1;}
    }
    k.finish();
    if(tr.kind==CopyDemo){
        if(!r.dose && !cache.maxflow)state.ag.mem.axis=cache.axis[0];
        r.max_flow=cache.maxflow;r.producing_t=cache.produced;r.cache_segment=cache.segment;
        r.cache_x=state.ag.mem.axis.x;r.cache_y=state.ag.mem.axis.y;
        if(r.dose>0&&!r.trackA_enabled){
            tr.geom_axis=rotate(cardinal(r.src_axis),inverse(a.limb));
            tr.shared=eq(state.ag.mem.axis,tr.geom_axis);
            r.shared_geom=tr.shared;
            {REQUIRE(r.max_flow>0);REQUIRE(tr.shared);}
        }
    }
    account(r,state,k,tr.kind,true);
}
inline void recipient(Work& w,const Trial& tr,Output o){
    diag42::locate("recipient");
    Run& r=o.r;
    for(int b=0;b<6;b++){
        o.p[b].slot=b;o.p[b].run_id=r.id;o.p[b].k=b==5?-1:milestones[b];
    }
    r.first_t=r.first_band=r.first_basin=r.first_K=-1;
    r.t_first_recov=r.K_neg_to_first=r.K_all_to_first=r.t_target=r.t_bad=r.t_exit_bad=r.t_old=r.t_old_exit=-1;
    r.t_ret=r.t_corner=r.t_bypass=r.t_after_exit=r.final_box=r.final_band=-1;
    r.t_other_after_exit=r.K_neg_to_after_exit=r.K_all_to_after_exit=-1;
    r.eff_neg=320;
    if(!r.demo_alive){r.pre_dead=1;return;}
    State& state=w.live;
    reset(state,tr.env->receptor.s,tr.kind);
    EXACT("test.umax",state.scene.umax,1000);
    if(tr.kind==ExitBand||tr.kind==FleeNoMem46){
        REQUIRE(eq(state.ag.mem.transient,Transient{}));
        for(int j=0;j<3;j++)EXACT("rev.val.keep",state.ag.mem.value[j],r.demo_bands[j]);
    }
    const bool replay_check=tr.kind==NoMem||tr.kind==Drift0;
    auto& s=state.scene;auto& a=s.a[0];
    Feedback k{};
    inspect(w,tr,o,0,0);
    int next=1;
    for(int t=0;t<320&&a.e;t++){
        int n=cells(state,tr.kind),before=a.absorbed;
        int drawn[6];std::copy(s.extracted,s.extracted+6,drawn);
        if(t){
            const bool neg=o.trace.chem[96+t-1]<0;
            r.K_neg+=neg;
            r.neg_bouts+=neg && (t==1 || o.trace.chem[96+t-2]>=0);
        }
        k.accept();
        Motion m=step(state,tr,t,false,-1,o.channels,t+96,r.test_wall);
        k.observe(m.chem);
        trace_tick(o.trace,a,m,96+t,n);
        o.trace.uptake[96+t]=a.absorbed-before;
        int posmass=0,negmass=0;
        for(int j=0;j<6;j++){
            int d=s.extracted[j]-drawn[j];REQUIRE(d>=0);
            o.trace.take[6*t+j]=d;r.band_draw[j/2]+=d;
            if(j/2==r.rec_rule)posmass+=d;else negmass+=d;
            if(t>=256)r.late_draw[j]+=d;
        }
        EXACT("uptake_net",posmass-negmass,m.chem);
        EXACT("uptake_mass",posmass+negmass,a.absorbed-before);
        r.test_pos_draw+=posmass;r.test_neg_draw+=negmass;
        if(t>=256){r.late_pos_draw+=posmass;r.late_neg_draw+=negmass;}
        if(r.t_first_recov<0 && r.test_pos_draw>=3200){
            r.t_first_recov=t;r.K_neg_to_first=r.K_neg;r.K_all_to_first=k.delivered;
        }
        if(tr.shared)r.geom_checks++;
        if(replay_check){
            auto& v=w.witness[t];
            if(!w.have_witness){duplicate(v.s,s);duplicate(v.pipe,state.pipe);v.motion=m;}
            else {REQUIRE(eq(v.s,s));REQUIRE(eq(v.pipe,state.pipe));REQUIRE(eq(v.motion,m));}
        }
        r.test_cell_ticks+=n;
        if(t>=256)r.test_late_ticks+=n;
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
        const int box=boxof(s,a.p),ext=band_ext(box,tr.env->perm_r);
        if(a.e){
            if(ext>=0 && ext!=r.rec_rule && r.t_bad<0)r.t_bad=t;
            if(box==24 && r.t_bad>=0 && t>r.t_bad && r.t_exit_bad<0)r.t_exit_bad=t;
            if(ext>=0 && ext==r.src_rule && r.t_old<0)r.t_old=t;
            if(box==24 && r.t_old>=0 && t>r.t_old && r.t_old_exit<0)r.t_old_exit=t;
            if(ext==r.rec_rule && r.t_target<0)r.t_target=t;
            if(r.first_t>=0 && t>r.first_t && r.t_ret<0){
                if(box==24)r.t_ret=t;
                else{
                    if(box%7!=3 && box/7!=3 && r.t_corner<0)r.t_corner=t;
                    if(r.t_corner>=0 && ext==r.rec_rule && r.t_bypass<0)r.t_bypass=t;
                }
            }
        }
        if(r.t_ret>=0 && t>r.t_ret){
            r.pos_after_exit+=posmass;
            if(r.t_other_after_exit<0)
                for(int j=0;j<6;j++)if(j/2!=r.first_band && o.trace.take[t*6+j])r.t_other_after_exit=t;
            if(r.t_after_exit<0 && r.pos_after_exit>=3200){
                r.t_after_exit=t;r.K_neg_to_after_exit=r.K_neg;r.K_all_to_after_exit=k.delivered;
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
    REQUIRE(r.pre_good+r.pre_bad+r.pre_dead+r.pre_feedback+r.pre_never==1);
    REQUIRE(!r.pre_good||r.first_K==0);
    if(replay_check)w.have_witness=true;
    account(r,state,k,tr.kind,false);
    r.K_all=k.delivered;
    r.final_box=boxof(s,a.p);r.final_band=band_ext(r.final_box,tr.env->perm_r);
    r.final_step=r.final_band<0?0:(band(r.final_box,tr.env->perm_r)>=0?1:2);
    r.surv_recov=a.e && r.test_pos_draw>=3200 && !r.late_neg_draw && r.final_band==r.rec_rule;
    r.exited_bad=r.t_exit_bad>=0;
    const bool stale=r.src_rule>=0&&r.src_rule!=r.rec_rule&&r.first_band==r.src_rule;
    r.stale_exit_recov=stale&&r.t_ret>r.first_t&&r.pos_after_exit>=3200&&r.surv_recov;
    if(r.stale_exit_recov)REQUIRE(r.t_other_after_exit>r.t_ret && r.t_other_after_exit<=r.t_after_exit);
    r.bypass=stale&&r.t_bypass>=0;
    r.eff_neg=r.surv_recov?r.K_neg:320;
    EXACT("K_all",r.K_all,r.test_delivered);
    EXACT("positive",r.test_pos_draw,r.test_income);
    EXACT("negative",r.test_neg_draw,r.test_loss);
    if(r.surv_recov){REQUIRE(r.t_first_recov>=0);REQUIRE(r.K_neg_to_first<=r.K_neg);}
    if(tr.shared)EXACT("geom_commands",r.geom_checks,r.test_steps+r.probe_ticks);
}
// A paired geometry record is a view of the very same physical steps.
inline void geometry(Work&,const Trial& tr,Output copy,Output geo,int gid){
    diag42::locate("geometry-sharing");
    auto& g=geo.r;REQUIRE(tr.shared);g=copy.r;geo.trace=copy.trace;
    for(int j=0;j<6;j++){geo.p[j]=copy.p[j];geo.p[j].run_id=gid;}
    g.id=gid;g.code=94;g.controller=GeomCopy;
    g.cache_x=tr.geom_axis.x;g.cache_y=tr.geom_axis.y;
    g.cache_segment=g.producing_t=-1;g.max_flow=0;
}
} // namespace demo42
