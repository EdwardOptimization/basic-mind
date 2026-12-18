#pragma once
#include "engine.hpp"
#include <unistd.h>
namespace line40 {
struct Evidence {
    L test,arm,cluster,w,clock,peak_live_pop,paid,dead,reused,gen_max,first_extinct,shuffle_checks,
      checkpoint_bytes,collision_pairs,retired_checked,impulse_clamp,oob,zero_thrust_steps,silent_trajectory,
      ever_steps,equivalence_checks,original_dead_confine;
};
inline void shuffle_slots(Simulation& x) {
    auto& d=x.d; auto& s=d.world;
    // Deterministic Fisher-Yates derangement of the live prefix. No ecology keys consumed.
    U state=U(s.clock)*0x963bb391u;
    for(int i=s.n-1;i>=1;--i){
        int j=roll(state)%U(i);
        std::swap(s.a[i],s.a[j]); std::swap(s.stable[i],s.stable[j]); std::swap(d.owner[i],d.owner[j]);
        d.where[d.owner[i]]=i; d.where[d.owner[j]]=j;
    }
}
inline void compare_canonical(const Simulation& x,const Simulation& y,bool treatment=false) {
    const auto &a=x.d,&b=y.d;
    Run ar=a.run,br=b.run; if(treatment)br.arm=ar.arm;
    assert(equal(ar,br) && equal(static_cast<const Core&>(a.world),static_cast<const Core&>(b.world)));
    assert(a.frames_written==b.frames_written && equal(a.next_ordinal,b.next_ordinal));
    for(int j=0;j<a.frames_written;++j){
        Snapshot snap=b.frames[j]; if(treatment)snap.arm=a.frames[j].arm;
        assert(equal(a.frames[j],snap));
    }
    for(int id=0;id<a.run.total_born;++id){
        auto life=b.life[id];
        if(treatment){life.arm=a.life[id].arm;life.drift=a.life[id].drift;}
        assert(equal(a.life[id],life) && equal(a.aux[id],b.aux[id]));
        int p=a.where[id],q=b.where[id];
        assert((p<0)==(q<0) && bool(x.pools[id])==bool(y.pools[id]));
        if(p>=0){
            assert(a.owner[p]==id && b.owner[q]==id && a.world.stable[p]==b.world.stable[q]);
            assert(equal(a.world.a[p],b.world.a[q]) && equal(*x.pools[id],*y.pools[id]));
        }
    }
}
inline void compare_retired(const Simulation& x,const Simulation& y){
    assert(x.retired.size()==y.retired.size());
    for(const auto& a:x.retired){
        auto it=std::find_if(y.retired.begin(),y.retired.end(),[&](auto& b){return a.i==b.i;});
        assert(it!=y.retired.end() && equal(a.bits,it->bits));
    }
}
inline L disk_restart(Sim& x,const DNA* dna,const std::string& name) {
    auto fp=std::fopen(name.c_str(),"wbx"); assert(fp);
    assert(std::fwrite(&x->d,sizeof(State),1,fp)==1);
    for(const auto& p:x->pools)if(p)assert(std::fwrite(p.get(),sizeof(Pool),1,fp)==1);
    L size=std::ftell(fp); assert(size==L(sizeof(State))+L(x->d.world.n)*L(sizeof(Pool)));
    assert(!std::fflush(fp) && !::fsync(fileno(fp)) && !std::fclose(fp));
    x.reset(); assert(!x);
    x=std::make_unique<Simulation>(dna); x->compare_retired=true;
    fp=std::fopen(name.c_str(),"rb"); assert(fp);
    assert(std::fread(&x->d,sizeof(State),1,fp)==1);
    for(int id=0;id<x->d.run.total_born;id++)if(x->d.where[id]>=0){
        x->pools[id]=std::make_unique<Pool>();
        assert(std::fread(x->pools[id].get(),sizeof(Pool),1,fp)==1);
    }
    assert(std::fgetc(fp)==EOF && !std::ferror(fp) && !std::fclose(fp));
    assert(!std::remove(name.c_str()));
    return size;
}
inline Evidence multi(Context c,int arm,int cluster,int w,const std::string& dir) {
    auto ref=make(c,arm,cluster,w),shuf=make(c,arm,cluster,w),disk=make(c,arm,cluster,w);
    for(auto p:{ref.get(),shuf.get(),disk.get()})p->compare_retired=true;
    Evidence v{1,arm,cluster,w};
    std::string file=dir+"/resume-"+std::to_string(arm)+"-"+std::to_string(cluster)+"-"+std::to_string(w)+".dat";
    bool stopped=false;
    for(int t=1;t<=H;t++){
        ref->step(); disk->step();
        if(!stopped){
            shuf->step();
            compare_retired(*ref,*shuf);
        }
        compare_retired(*ref,*disk);
        v.retired_checked+=ref->retired.size();
        ref->retired.clear(); disk->retired.clear(); shuf->retired.clear();
        if(t==1024){
            v.checkpoint_bytes=disk_restart(disk,c.dna,file);
            assert(equal(ref->d,disk->d)); compare_canonical(*ref,*disk);
        }
        if(t%32==0 || !ref->d.world.n){
            compare_canonical(*ref,*disk);
            if(!stopped){
                if(t%32==0){shuffle_slots(*shuf); ++v.shuffle_checks;}
                compare_canonical(*ref,*shuf);
                ++v.equivalence_checks;
                if(!shuf->d.world.n){v.first_extinct=t; stopped=true;}
            }
        }
    }
    for(auto p:{ref.get(),shuf.get(),disk.get()}){
        p->finish_run();
        assert(!p->d.run.impulse_clamp_events && !p->d.run.oob_clamp_events);
    }
    compare_canonical(*ref,*disk);
    if(!stopped) compare_canonical(*ref,*shuf);
    else {
        // Water continues in an empty habitat. Biological fields and all residuals must agree.
        const State &a=ref->d,&b=shuf->d;
        assert(a.run.total_born==b.run.total_born && a.run.active_alive==0 && b.run.active_alive==0);
        assert(equal(a.life,b.life) && equal(a.aux,b.aux) && equal(a.frames,b.frames));
        assert(a.run.energy_residual==b.run.energy_residual && a.run.water_residual==b.run.water_residual);
        assert(equal(a.run.mass_residual,b.run.mass_residual) && equal(a.run.boundary_residual,b.run.boundary_residual)
             &&equal(a.run.supply_residual,b.run.supply_residual) && equal(a.run.extracted,b.run.extracted));
    }
    auto& r=ref->d.run;
    v.clock=r.final_clock; v.peak_live_pop=r.peak_live_pop; v.paid=r.total_born-r.founders;
    v.dead=r.total_born-r.active_alive; v.reused=ref->d.slot_reuse;
    for(int i=0;i<r.total_born;++i)v.gen_max=std::max(v.gen_max,ref->d.life[i].gen);
    v.collision_pairs=r.collision_pairs; v.ever_steps=r.total_aliveTicks;
    assert(v.retired_checked==v.dead);
    return v;
}
inline Evidence native(Context c,int n,int cluster,int w) {
    auto x=make(c,2,cluster,w,n);
    auto& s=x->d.world; const auto& r=x->d.run;
    x->compare_retired=true;
    auto truth=std::make_unique<Lagoon>(); std::memset(truth.get(),0,sizeof(Lagoon));
    auto arenas=std::make_unique<Pool[]>(n);
    Transit pipes[2]{};
    flood(*truth,{int(r.seed),4,int(r.salt),16,1},n);
    Evidence v{2,n,cluster,w};
    for(int i=0;i<n;i++)germ(arenas[i],birthkey(r.salt,i));
    for(int t=0;t<768;++t){
        int bill[2]{}; V u[2]{}; bool live[2]{};
        for(int i=0;i<n;++i){
            auto& a=truth->a[i]; live[i]=a.e>0;
            if(!live[i])continue;
            Sense f{}; Patch patch{};
            see(*truth,i,patch,f);
            const DNA& gene=c.dna[4*(cluster/4)+(cluster+i)%4];
            auto m=tick(arenas[i],gene,afferent(pipes[i],f,a,t),a.flow,a.e,16,Intact,bill[i]);
            u[i]=efferent(pipes[i],thrust(m),a,t);
            ++v.ever_steps;
        }
        x->decide();
        for(int i=0;i<n;++i)if(live[i]){
            assert(bill[i]==x->buf.rent[i] && equal(u[i],x->buf.applied[i]));
            assert(equal(arenas[i],*x->pools[i]) && equal(pipes[i],x->d.aux[i].delay));
        }
        advance(*truth,u,bill); x->advance_cont(true);
        Core expected{}; std::memset(&expected,0,sizeof(expected)); import_water(expected,*truth,0);
        assert(equal(expected,static_cast<const Core&>(s)));
        for(int i=0;i<n;i++){
            // Legacy calls confine even for a body killed by the pair impulse.
            // If that occurs, account only for the non-living terminal correction.
            auto actual=s.a[i];
            if(!equal(actual,truth->a[i])){
                assert(live[i] && !actual.e && !truth->a[i].e && x->buf.imp[i].touches);
                int j=boxof(s,actual.p-V{int(x->buf.imp[i].x),int(x->buf.imp[i].y)});
                confine_cont(s,actual,j);
                assert(equal(actual,truth->a[i]));
                ++v.original_dead_confine;
                s.a[i]=actual;
            }
            assert(equal(s.a[i],truth->a[i]));
            ++v.equivalence_checks;
        }
        x->retired.clear();
    }
    v.clock=s.clock; v.collision_pairs=r.collision_pairs;
    assert(v.clock==768 && !r.impulse_clamp_events && !r.oob_clamp_events);
    return v;
}
inline Evidence zero(Context c,int w,bool dark) {
    // First fixture uses native W34 and low gain. Second is a static dark,
    // level, closed-water unit fixture with an all-zero 80 B DNA.
    DNA genes[12]{};
    if(!dark)for(auto& g:genes)
        for(int j:{3,6,8,10,15,16,30,48,49,77})g.x[j]=-128;
    c.dna=genes;
    auto a=make(c,0,0,w),b=make(c,1,0,w);
    if(dark)for(auto x:{a.get(),b.get()}){
        auto& s=x->d.world;
        for(auto& box:s.b){box.kind=0;box.store=0;}
        s.recharge=0; ledger13_cont(s,true);
        s.a[0].p=centre(s,24);
        x->d.life[0].birth_x=s.a[0].p.x; x->d.life[0].birth_y=s.a[0].p.y; x->d.aux[0].last=s.a[0];
    }
    Evidence v{dark?4:3,0,0,w}; v.silent_trajectory=1;
    a->compare_retired=b->compare_retired=true;
    while(a->d.world.clock<H && a->d.world.n){
        a->step(); b->step();
        for(int id=0;id<a->d.run.total_born;++id)if(a->d.life[id].thrust_ticks)v.silent_trajectory=0;
        if(!v.silent_trajectory)break;
        compare_retired(*a,*b); compare_canonical(*a,*b,true); ++v.equivalence_checks;
        a->retired.clear(); b->retired.clear();
    }
    v.clock=a->d.world.clock; v.zero_thrust_steps=v.equivalence_checks;
    v.peak_live_pop=a->d.run.peak_live_pop;
    assert(!a->d.run.impulse_clamp_events && !a->d.run.oob_clamp_events);
    if(dark)assert(v.silent_trajectory && v.clock>0 && !a->d.world.n);
    else if(v.silent_trajectory){a->finish_run();b->finish_run();compare_canonical(*a,*b,true);}
    return v;
}


inline void grant(Simulation& x,int slot,int e) {
    auto& a=x.d.world.a[slot]; auto& y=x.d.life[x.d.owner[slot]];
    a.e=e; a.income=a.absorbed=e-BIRTH; a.flow=97;
    y.e=e; y.Z_own=y.income=y.absorbed=e-BIRTH; y.flow=97;
    x.d.aux[x.d.owner[slot]].last=a;
}
inline void boundary(Context c) {
    {
        auto x=make(c,0,0,0); auto& s=x->d.world; auto& r=x->d.run;
        grant(*x,0,82000); s.a[0].p=centre(s,24); s.n=5;
        for(int j=0;j<4;j++){s.a[1+j].p=s.a[0].p+offset(256*j);s.a[1+j].e=1;}
        for(int a=0;a<1024;++a)assert(!x->legal(0,s.a[0].p+offset(a)));
        x->birth_pass();
        assert(r.spatial_birth_blocked==1&&r.total_born==1&&s.a[0].e==82000&&!x->d.life[0].birth_spend);
        s.n=1; s.a[0].p=centre(s,24)+V{890,890};
        assert(!x->legal(0,centre(s,24)+V{804,710}));
        int valid=0;
        for(int a=0;a<1024;++a){
            auto p=s.a[0].p+offset(a); auto loc=p-centre(s,24);
            bool ok=ab(loc.x)<=803&&ab(loc.y)<=803&&norm2(p-s.a[0].p)>=sq(172);
            assert(ok==x->legal(0,p)); valid+=ok;
        }
        assert(valid>0 && valid<1024);
        int angle=angle_for(r,x->d.life[0]),first=0;
        while(first<4&&!x->legal(0,s.a[0].p+offset(angle+256*first)))++first;
        x->birth_pass();
        if(first<4)assert(r.total_born==2&&x->d.life[1].born_q==first&&s.a[0].e==BIRTH);
        else assert(r.total_born==1 && r.spatial_birth_blocked==2 && s.a[0].e==82000);
    }
    {
        auto x=make(c,2,0,0); auto& s=x->d.world; auto& r=x->d.run;
        grant(*x,0,82000); grant(*x,1,82000);
        s.a[2].p=centre(s,9);s.a[3].p=centre(s,39);
        V a=offset(angle_for(r,x->d.life[0])),b{};
        int q=0;
        for(;q<128;q++){
            x->d.life[1].birth_attempts=q;
            b=offset(angle_for(r,x->d.life[1]));
            if(norm2(a-b)>=sq(344))break;
        }
        assert(q<128);
        s.a[0].p=centre(s,24)-a;s.a[1].p=centre(s,24)-b;
        assert(x->legal(0,centre(s,24))&&x->legal(1,centre(s,24)));
        x->birth_pass();
        assert(r.concurrent_birth_deferred==2 && r.total_born==4);
        for(int i=0;i<2;++i)assert(s.a[i].e==82000 && !x->d.life[i].birth_spend);
        s.a[0].p=centre(s,16);s.a[1].p=centre(s,32); ++s.clock;
        x->birth_pass();
        assert(r.total_born==6 && s.a[0].e==BIRTH && s.a[1].e==BIRTH);
        for(int i=0;i<2;++i)assert(x->d.life[i].children_born==1 && x->d.life[i].birth_spend==BIRTH);
    }
    {
        auto x=make(c,0,0,0); auto& s=x->d.world; auto& r=x->d.run;
        s.clock=1;s.a[0].p=centre(s,24);
        grant(*x,0,81999); x->birth_pass();
        assert(r.total_born==1&&s.a[0].e==81999 && !x->d.life[0].birth_attempts);
        grant(*x,0,82000); x->birth_pass();
        assert(r.total_born==2&&s.a[0].e==BIRTH&&s.a[0].flow==97&&x->d.life[0].birth_spend==BIRTH);
        assert(!s.a[1].flow&&!s.a[1].aliveTicks&&x->pools[1]->n==1);
        assert(x->d.life[1].stable_id==4&&x->d.life[1].birth_tick==1);
        // Reverse the parent and child slots before simultaneous commits within lineage 0.
        s.a[0].p=centre(s,16);s.a[1].p=centre(s,32);
        grant(*x,0,82000); grant(*x,1,82000);
        s.a[0].income+=BIRTH; s.a[0].absorbed+=BIRTH;
        x->d.life[0].income+=BIRTH;x->d.life[0].absorbed+=BIRTH;x->d.life[0].Z_own+=BIRTH;
        ++s.clock; shuffle_slots(*x); x->birth_pass();
        assert(r.total_born==4 && x->d.life[2].parent_index==0 && x->d.life[3].parent_index==1);
        for(int id=0;id<4;++id){
            const auto& y=x->d.life[id];
            assert(y.e==BIRTH+y.Z_own-y.birth_spend+y.floor_deficit);
            assert(y.K_nonzero_chem==y.K_delivered+y.K_undelivered_chem);
        }
    }
    {
        // All die on the first step. Compare with continuation through the empty H.
        auto x=make(c,0,0,0),y=make(c,0,0,0);
        for(auto f:{x.get(),y.get()}){
            auto& a=f->d.world.a[0]; a.e=1; a.hurt=BIRTH-1;
            f->step(); assert(!f->d.world.n && !f->pools[0]);
        }
        while(y->d.world.clock<H)y->step();
        x->finish_run(); y->finish_run();
        assert(equal(x->d.life,y->d.life)&&equal(x->d.frames,y->d.frames)&&equal(x->d.aux,y->d.aux));
    }
}
inline void preflight(Context c,const std::string& dir) {
    assert(c.keys.stage==0);
    boundary(c);
    constexpr int both=2*12*16;
    std::vector<Evidence> rows(2*both+17);
#pragma omp parallel for schedule(dynamic,1)
    for(int j=0;j<int(rows.size());j++){
        int k=j%both,w=k%16,cluster=k/16%12,which=k/(16*12);
        if(j<both)rows[j]=multi(c,which?4:2,cluster,w,dir);
        else if(j<2*both)rows[j]=native(c,which+1,cluster,w);
        else rows[j]=zero(c,w,j==2*both+16);
    }
    auto fp=std::fopen((dir+"/tests.csv").c_str(),"wx");assert(fp);
    std::fprintf(fp,"test,arm_or_native_n,cluster,w,clock,peak_live_pop,paid,dead,reused,gen_max,first_extinct,shuffle_checks,checkpoint_bytes,collision_pairs,retired_checked,impulse_clamp,oob,zero_thrust_steps,silent_trajectory,ever_steps,equivalence_checks,original_dead_confine\n");
    for(const auto& e:rows){
        static_assert(sizeof(e)==22*sizeof(L)); L a[22];std::memcpy(a,&e,sizeof(e));
        for(int i=0;i<22;i++)std::fprintf(fp,"%lld%c",(long long)a[i],i==21?'\n':',');
    }
    assert(!std::fclose(fp));
}
}

