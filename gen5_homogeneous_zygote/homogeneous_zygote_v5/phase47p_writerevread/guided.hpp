#pragma once
#include "registers.hpp"
namespace demo42 {
inline int32_t sense_tag(const Sense& x){
    const auto* p=reinterpret_cast<const unsigned char*>(&x);U h=2166136261u;
    for(size_t i=0;i<sizeof(x);i++)h=(h^p[i])*16777619u;
    return int32_t(h);
}
inline void labels(Lagoon& s,int target,bool neutral){
    for(int k=0;k<6;k++)s.eps[k]=neutral?0:k/2==target?1:-1;
}
inline void identical_prefix(Work& a,const Work& b,int kind){
    // The two external sign tables are not part of observable physical state.
    snapshot(a.guard,a.live,kind);
    duplicate(a.guard.scene.eps,b.live.scene.eps);
    same_state(a.guard,b.live,kind);
}
inline bool rescore(const Probe& z,int food){
    L posmass=z.draw[2*food]+z.draw[2*food+1];
    return z.executed&&z.alive&&2*posmass-z.total>=1600&&5*posmass>=4*z.total;
}
// Four distinct continuations per history. Each worker owns the four states.
// Order within the group: real-b, real-c, neutral-b, neutral-c.
inline void guided_group(Work* work,Trial base,Run* runs,Probe* probes,Trace* trace,
                         Sensory* sensor,int first,int code,int history,DemoSave47& save,Tape47& tape){
    const Setup& e=*base.env;
    int b=e.target,s=(b+1+((e.world/4)&1))%3,c=3-s-b;
    REQUIRE(s!=b&&b!=c&&c!=s);
    Feedback k[4]{};Trial tr[4]={base,base,base,base};
    auto out=[&](int i){return Output{runs[i],probes+i*3,trace[i],sensor?sensor+i:nullptr};};
    for(int i=0;i<4;i++){
        auto& w=work[i];auto o=out(i);auto& r=o.r;
        if(i)copy_agent(w.birth,work[0].birth,base.kind);
        metadata(r,e,first+i,code,history==2?1:2+s);
        r.variant=4*history+i;r.trackA_enabled=1;r.trackA_history=history;
        r.trackA_old=s;r.trackA_second=b;r.trackA_seq=i%2;r.trackA_sham=i/2;
        r.trackA_target=i%2?c:b;
        r.guide_t_s=r.guide_t_b=r.final_box=r.final_band=-1;
        diag42::identify(code,r.cluster,e.world,r.variant);
        std::fill(r.first_change,r.first_change+6,-1);
        for(int j=0;j<3;j++){
            auto& z=o.p[j];z.slot=j;z.k=j?64:32;z.run_id=r.id;
        }
        if(history==1){
            r=save.r[i];r.id=first+i;r.variant=4+i;r.trackA_history=1;r.demo_cloned=1;
            o.trace=save.tr[i];if(sensor)sensor[i]=save.obs[i];
            if(r.demo_alive)copy_agent(w.live.ag,save.after[i],base.kind);
        }else{
            demonstration(w,tr[i],o);
            if(history==0){
                save.r[i]=r;save.tr[i]=o.trace;if(sensor)save.obs[i]=sensor[i];
                if(r.demo_alive)copy_agent(save.after[i],w.live.ag,base.kind);
            }
        }
        REQUIRE(!tr[i].shared);
        tape.take(r.variant,0,w.live.ag,base.kind,r.demo_alive,r.id);
        if(!r.demo_alive){
            tape.take(r.variant,1,w.live.ag,base.kind,false,r.id);
            continue;
        }
        if(history==1){
            wipe47(w.live.ag,save.after[i],base.kind);
            r.wipe_verified=1;
        }
        reset(w.live,e.receptor.s,base.kind);
        tape.take(r.variant,1,w.live.ag,base.kind,true,r.id);
        EXACT("A.umax",w.live.scene.umax,1000);
        labels(w.live.scene,r.trackA_target,i>=2);
        if(base.kind==ExitBand||base.kind==FleeNoMem46){
            for(int j=0;j<3;j++)EXACT("A.value",w.live.ag.mem.value[j],(history==1?0:r.demo_bands[j]));
        }
    }
    for(int i=1;i<4;i++){
        EXACT("paired.demo_alive",runs[i].demo_alive,runs[0].demo_alive);
        if(runs[0].demo_alive)identical_prefix(work[0],work[i],base.kind);
    }
    for(int t=0;t<320;t++){
        const bool guided=t<64;
        bool active[4]{},alive[4]{};Frame frame[4]{};Motion motion[4]{};
        for(int i=0;i<4;i++)active[i]=runs[i].demo_alive&&work[i].live.scene.a[0].e>0;
        bool before_second=runs[0].guide_t_b<0;
        if(guided){
            for(int j:{0,2})if(j||before_second){
                REQUIRE(active[j]==active[j+1]);
                if(active[j]){
                    identical_prefix(work[j],work[j+1],base.kind);
                    runs[j].state_checks++;runs[j+1].state_checks++;
                }
            }
        }
        for(int i=0;i<4;i++)if(active[i]){
            auto& w=work[i];auto o=out(i);auto& r=o.r;auto& st=w.live;
            auto& sc=st.scene;auto& a=sc.a[0];
            diag42::identify(code,r.cluster,e.world,r.variant);
            diag42::locate(guided?"guided":"post64",t);
            if(t==64){
                REQUIRE(r.released);EXACT("flow.continuous",a.flow,r.flow_at_64);
                labels(sc,r.trackA_target,false);
            }
            int n=cells(st,base.kind),absorbed=a.absorbed;
            int pre[6];std::copy(sc.extracted,sc.extracted+6,pre);
            if(t>0 && o.trace.chem[95+t]<0){
                r.K_neg++;r.neg_bouts+=t==1||o.trace.chem[94+t]>=0;
            }
            k[i].accept();
            int dir=guided?e.perm_r[t<32?s:b]:-1;
            const bool validate=history==1&&t==0;
            int price=validate?first_price47(st,base.kind):0;
            Motion m=step(st,tr[i],t,false,dir,o.channels,96+t,r.test_wall,guided?&frame[i]:nullptr);
            if(validate){first_bill47(st,base.kind,price);r.first_maint_verified=1;}
            motion[i]=m;alive[i]=a.e>0;
            k[i].observe(m.chem);
            trace_tick(o.trace,a,m,96+t,n);
            o.trace.uptake[96+t]=a.absorbed-absorbed;
            r.test_cell_ticks+=n;if(t>=256)r.test_late_ticks+=n;
            L good=0,bad=0;
            for(int j=0;j<6;j++){
                int d=sc.extracted[j]-pre[j];REQUIRE(d>=0);
                o.trace.take[t*6+j]=d;r.band_draw[j/2]+=d;
                if(j/2==r.trackA_target)good+=d;else bad+=d;
                if(guided){
                    r.guide_draw[j]+=d;
                    if(j/2==s&&d&&r.guide_t_s<0)r.guide_t_s=t;
                    if(j/2==b&&d&&r.guide_t_b<0)r.guide_t_b=t;
                    if(j/2==c)EXACT("draw_c_64",d,0);
                }
                if(t>=256)r.late_draw[j]+=d;
            }
            EXACT("guided.mass",good+bad,a.absorbed-absorbed);
            EXACT("guided.chem",m.chem,(i>=2&&guided)?0:good-bad);
            r.test_pos_draw+=good;r.test_neg_draw+=bad;
            if(t>=256){r.late_pos_draw+=good;r.late_neg_draw+=bad;}
            if(!guided){r.post64_pos_draw+=good;r.post64_neg_draw+=bad;}
            else{
                o.trace.see_hash[t]=sense_tag(frame[i].light);o.trace.delayed_hash[t]=sense_tag(frame[i].raw);
                for(int j=t/32;j<2;j++){
                    r.guide_K_all[j]=k[i].delivered;r.guide_K_neg[j]=r.K_neg;
                }
                r.guide_motor=a.motor;r.guide_hurt=a.hurt;r.guide_rent=a.rent;
                if(t==63&&a.e){
                    r.released=1;r.e_at_64=a.e;r.N_at_64=cells(st,base.kind);r.flow_at_64=a.flow;
                    r.pos_at_64[0]=a.p.x;r.pos_at_64[1]=a.p.y;
                    r.vel_at_64[0]=a.v.x;r.vel_at_64[1]=a.v.y;
                    r.return_error_64=norm(a.p-centre(sc,24));
                }
            }
        }
        if(!guided)continue;
        for(int j:{0,2})if((j||before_second)&&active[j]){
            REQUIRE(eq(frame[j],frame[j+1]));REQUIRE(eq(motion[j].cmd,motion[j+1].cmd));
            runs[j].input_checks++;runs[j+1].input_checks++;
            if(j||runs[0].guide_t_b<0)identical_prefix(work[j],work[j+1],base.kind);
        }
        for(int i=0;i<2;i++)if(active[i]&&active[i+2]){
            REQUIRE(eq(frame[i],frame[i+2]));
            runs[i].light_checks++;runs[i+2].light_checks++;
            if(alive[i]&&alive[i+2]){
                const auto& x=work[i].live.scene;const auto& y=work[i+2].live.scene;
                REQUIRE(eq(motion[i].applied,motion[i+2].applied));
                REQUIRE(eq(x.a[0].p,y.a[0].p));REQUIRE(eq(x.a[0].v,y.a[0].v));REQUIRE(eq(x.a[0].force,y.a[0].force));
                REQUIRE(eq(x.extracted,y.extracted));REQUIRE(eq(x.b,y.b));REQUIRE(x.photons==y.photons);
                runs[i].motion_checks++;runs[i+2].motion_checks++;
            }
        }
        for(int j:{0,2})if(alive[j]&&alive[j+1])
            first_change47(runs[j],runs[j+1],work[j].live.ag,work[j+1].live.ag,base.kind,t+1);
        if(t==31||t==63){
            int slot=t/32;
            for(int i=0;i<4;i++)tape.take(runs[i].variant,2+slot,work[i].live.ag,base.kind,alive[i],runs[i].id);
            for(int i=0;i<4;i++)if(alive[i]&&(slot||!(i&1))){
                diag42::identify(code,runs[i].cluster,e.world,runs[i].variant);
                inspect(work[i],tr[i],out(i),slot,k[i].delivered);
                if(slot==1&&base.kind>=Trained)inspect(work[i],tr[i],out(i),2,k[i].delivered);
                const auto& z=out(i).p[slot];
                if(!slot)REQUIRE(!(rescore(z,b)&&rescore(z,c)));
            }
            if(slot){
                const auto& a=out(2).p[1];const auto& d=out(3).p[1];
                REQUIRE(eq(a.draw,d.draw));REQUIRE(a.alive==d.alive);REQUIRE(!(a.pass80&&d.pass80));
                if(base.kind>=Trained){
                    const auto& u=out(2).p[2];const auto& v=out(3).p[2];
                    REQUIRE(eq(u.draw,v.draw));REQUIRE(u.alive==v.alive);REQUIRE(!(u.pass80&&v.pass80));
                }
                if(alive[2])identical_prefix(work[2],work[3],base.kind);
            }
        }
    }
    for(int i=0;i<4;i++){
        auto& r=runs[i];if(!r.demo_alive)continue;
        diag42::identify(code,r.cluster,e.world,r.variant);diag42::locate("A-ledger",319);
        auto& st=work[i].live;const auto& sc=st.scene;const auto& a=sc.a[0];
        k[i].finish();account(r,st,k[i],base.kind,false);
        r.K_all=k[i].delivered;
        r.final_box=boxof(sc,a.p);r.final_band=band_ext(r.final_box,e.perm_r);
        r.final_step=r.final_band<0?0:band(r.final_box,e.perm_r)>=0?1:2;
        r.SurvRecov_post64=a.e>0 && r.post64_pos_draw>=3200 && !r.late_neg_draw && r.final_band==r.trackA_target;
        r.chem63_negative=trace[i].chem[159]<0;
        r.post64_K_neg_delivered=r.K_neg-r.guide_K_neg[1];
        r.post64_K_neg_source=r.post64_K_neg_delivered-(r.released&&r.chem63_negative);
        REQUIRE(r.post64_K_neg_source>=0);
        r.SurvRecov_post64_neg0=r.SurvRecov_post64&&!r.post64_K_neg_delivered;
        r.Profit_post64=a.e>r.e_at_64;r.Profit_total=a.e>BIRTH;r.Y_final=a.e-BIRTH;
        r.Z_post64=r.post64_pos_draw-r.post64_neg_draw-BASE*pos(a.aliveTicks-64)
            -(a.rent-r.guide_rent)-(a.hurt-r.guide_hurt)-(a.motor-r.guide_motor);
        EXACT("post.energy",a.e,std::max<L>(0,r.e_at_64+r.Z_post64));
        EXACT("post.feedback",r.test_delivered,r.K_all);
        EXACT("old.before.second",r.guide_t_s<0||r.guide_t_b<0||r.guide_t_s<r.guide_t_b,true);
        EXACT("A.positive",r.test_income,r.trackA_sham?r.post64_pos_draw:r.test_pos_draw);
        EXACT("A.negative",r.test_loss,r.trackA_sham?r.post64_neg_draw:r.test_neg_draw);
    }
}
} // namespace demo42
