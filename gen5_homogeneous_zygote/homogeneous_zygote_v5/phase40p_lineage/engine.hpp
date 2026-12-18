#pragma once
#ifdef NDEBUG
#error Assertions are mandatory
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <omp.h>
#include "continuous.hpp"
#include "schema.hpp"

namespace line40 {
constexpr int H=2048, A0[3]={64,128,256};
constexpr L ENERGY_LIMIT=3LL*(2100000+1536*H);
static_assert(ENERGY_LIMIT==15737184 && ENERGY_LIMIT/BIRTH==383);
static_assert(CAP==64 && sizeof(DNA)==80 && sizeof(L)==8 && sizeof(U)==4);
static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
struct Treatment { int n,drift,cap; };
constexpr Treatment TREAT[]={{1,0,16},{1,1,16},{4,0,16},{4,1,16},{4,0,64},{1,0,64}};
struct Keys { int stage,base,nb; };
struct Context { Keys keys; const DNA* dna; };
inline U raw_key(const Run& r,int type,int lineage,int idx) {
    assert(0<=type&&type<3&&0<=lineage&&lineage<4&&0<=idx&&idx<512&&0<=r.w&&r.w<128);
    L x=r.nb_base+(((type*4+lineage)*512+idx)*128+r.w);
    assert(x>=r.nb_base && x<r.nb_base+786432 && x<1900000000);
    return U(x);
}
inline int angle_for(const Run& r,const Individual& x) {
    return mix(mix(raw_key(r,2,x.lineage,x.par_seq))+U(x.birth_attempts)*0x9e3779b9u)&1023u;
}
inline V offset(int angle) {return {period(angle,180),period(angle+256,180)};}
inline L own(const Animal& a) {
    return L(a.income)-a.loss-L(BASE)*a.aliveTicks-a.motor-a.rent-a.hurt;
}
template<class T> inline bool equal(const T& a,const T& b) {
    static_assert(std::is_trivially_copyable_v<T>);
    return std::memcmp(&a,&b,sizeof(T))==0;
}
inline L clamp64(L x,L m) {return std::clamp(x,-m,m);}
template<class T> void stamp_id(T& x,const Run& r) {
    x.stage=r.stage; x.arm=r.arm; x.cluster=r.cluster; x.w=r.w; x.seed=r.seed; x.salt=r.salt;
}
struct Meta {
    int pending,prev_abs,prev_net;
    Transit delay;
    Animal last;
};
struct State {
    World world;
    Run run;
    Individual life[MAX_SLOTS];
    Meta aux[MAX_SLOTS];
    int owner[MAX_SLOTS],where[MAX_SLOTS],next_ordinal[4];
    Snapshot frames[16];
    int frames_written,slot_reuse,slot_highwater;
};
static_assert(std::is_trivially_copyable_v<State>);
struct Change {L x,y,vx,vy,fx,fy,hits,damage,touches;};
struct Proposal {int parent,angle,q; V p; bool blocked;};
struct Scratch {
    int pre[MAX_SLOTS],income[MAX_SLOTS],loss[MAX_SLOTS],mass[MAX_SLOTS],rent[MAX_SLOTS],order[MAX_SLOTS];
    V applied[MAX_SLOTS];
    L floor[MAX_SLOTS];
    Change imp[MAX_SLOTS];
    int died_count,died[MAX_SLOTS];
    Proposal proposals[MAX_SLOTS];
};
struct Simulation {
    State d{};
    Scratch buf{};
    std::unique_ptr<Pool> pools[MAX_SLOTS];
    const DNA* dna;
    // Only in preflight. An image is checked immediately and then discarded.
    struct Released {int i; std::array<unsigned char,sizeof(Pool)> bits;};
    std::vector<Released> retired;
    bool compare_retired=false;
    explicit Simulation(const DNA* code):dna(code){std::memset(&d,0,sizeof(d));}
    void attach_new(Animal a,int lineage,int parent,int ordinal,U germ_key,int angle=-1,int q=-1,int attempt=-1) {
        World& s=d.world; Run& r=d.run;
        assert(r.total_born<MAX_SLOTS-1 && s.n<MAX_SLOTS-1 && d.next_ordinal[lineage]<512);
        int id=r.total_born++,slot=s.n++;
        Individual& x=d.life[id]; stamp_id(x,r);
        x.index=id; x.lineage=lineage; x.parent_index=parent; x.ordinal=ordinal;
        x.gen=parent<0?0:d.life[parent].gen+1;
        x.stable_id=parent<0?lineage:4+512*lineage+ordinal;
        x.par_seq=ordinal+1; x.parent_stable_id=parent<0?-1:d.life[parent].stable_id;
        x.dna_cluster=4*(r.cluster/4)+(r.cluster+lineage)%4;
        x.cap=lineage?16:TREAT[r.arm].cap; x.drift=!lineage&&TREAT[r.arm].drift;
        x.birth_tick=s.clock; x.death_tick=x.first_pos_Z_own=x.first_pos_age=x.first_child_tick=-1;
        assert(a.e==BIRTH && a.aliveTicks==0 && !a.flow && !norm2(a.v));
        x.birth_x=a.p.x; x.birth_y=a.p.y; x.birth_mass=a.mass; x.birth_drag=a.drag;
        x.birth_ds=a.ds; x.birth_da=a.da; x.eye=a.eye; x.limb=a.limb;
        x.germ_key=germ_key; x.born_angle=angle; x.born_q=q; x.born_attempt=attempt;
        s.a[slot]=a; s.stable[slot]=x.stable_id; d.owner[slot]=id; d.where[id]=slot;
        d.slot_reuse+=slot<d.slot_highwater;
        d.slot_highwater=hi(d.slot_highwater,s.n);
        pools[id]=std::make_unique<Pool>(); germ(*pools[id],germ_key);
        assert(pools[id]->n==1 && equal(d.aux[id].delay,Transit{}));
        x.n_peak=x.n_final=1; x.e=BIRTH; x.x=a.p.x; x.y=a.p.y;
        d.aux[id].last=a;
        r.peak_live_pop=std::max<L>(r.peak_live_pop,s.n);
        assert(s.n<MAX_SLOTS && r.total_born<=387);
    }
    void initialize(Keys k,int arm,int cluster,int w,int native_n=0) {
        Run& r=d.run; World& s=d.world;
        r.stage=k.stage; r.arm=arm; r.cluster=cluster; r.w=w; r.seed=k.base+w;
        r.nb_base=k.nb; r.salt=U(r.seed)^0x54dbdc4u;
        int n=native_n?native_n:4;
        Lagoon original{}; std::memset(&original,0,sizeof(original));
        flood(original,{int(r.seed),4,int(r.salt),16,1},n);
        import_water(s,original,native_n?0:1536);
        s.n=0;
        r.founders=native_n?native_n:TREAT[arm].n;
        r.energy_start=BIRTH*r.founders; r.pos_budget_max=ENERGY_LIMIT;
        std::fill_n(d.where,MAX_SLOTS,-1);
        for(int i=0;i<n;i++){
            if(i>=r.founders){original.a[i].e=0; s.a[i]=original.a[i]; continue;}
            attach_new(original.a[i],i,-1,-1,birthkey(r.salt,i));
        }
        ledger13_cont(s,false);
    }
    void charge_bounds(Animal& a,int j,int slot) {
        int before=a.e,hurt=a.hurt;
        confine_cont(d.world,a,j);
        buf.floor[slot]+=pos(a.hurt-hurt-before);
    }
    void decide() {
        World& s=d.world;
        for(int i=0;i<s.n;i++){
            Animal& a=s.a[i]; int id=d.owner[i]; Individual& x=d.life[id]; Meta& m=d.aux[id];
            buf.pre[i]=a.e; buf.floor[i]=0; buf.imp[i]={}; buf.order[i]=i;
            if(!a.e) continue;
            assert(x.stable_id==s.stable[i] && d.where[id]==i && a.aliveTicks==s.clock-x.birth_tick);
            Pool& p=*pools[id]; assert(p.n>=1&&p.n<=x.cap);
            x.cell_ticks+=p.n;
            if(x.parent_index>=0 && d.where[x.parent_index]>=0)++x.parent_overlap_ticks;
            if(m.pending){++x.K_delivered; m.pending=0;}
            buf.income[i]=a.income; buf.loss[i]=a.loss; buf.mass[i]=a.absorbed;
            Patch patch{}; Sense field{}; see_cont(s,i,patch,field);
            int bill=0;
            Motor out=tick(p,dna[x.dna_cluster],afferent(m.delay,field,a,a.aliveTicks),a.flow,a.e,x.cap,Intact,bill);
            V v=thrust(out),raw=efferent(m.delay,v,a,a.aliveTicks);
            buf.applied[i]=x.drift?V{}:raw;
            buf.rent[i]=bill;
            x.thrust_ticks+=norm2(v)>0;
            x.accel_ticks+=norm2(scale(raw,1,a.mass))>0;
            x.applied_accel_ticks+=norm2(scale(buf.applied[i],1,a.mass))>0;
            x.n_peak=std::max<L>(x.n_peak,p.n);
        }
    }
    void move() {
        World& s=d.world;
        tide_step_cont(s);
        for(int i=0;i<s.n;i++){
            Animal& a=s.a[i]; if(!a.e)continue;
            ++a.aliveTicks; int j=boxof(s,a.p);
            V w=velocity(s.b[j]),drift=w+scale(a.v-w,256-a.drag,256);
            V v=limit(drift+scale(buf.applied[i],1,a.mass),114);
            int mx=pos(norm2(v-w)-norm2(drift-w))*a.mass/15500+norm2(v-drift)/110;
            a.rent+=buf.rent[i]; a.motor+=mx;
            int fee=BASE+mx+buf.rent[i];
            buf.floor[i]+=pos(fee-a.e); spend(a,fee);
            if(!a.e)continue;
            a.force={}; a.v=v; a.p=a.p+v; charge_bounds(a,j,i);
        }
    }
    static void add_impulse(Change& c,V kick,V dv,int impulse) {
        c.x+=kick.x; c.y+=kick.y;
        c.vx+=dv.x; c.vy+=dv.y; c.fx+=dv.x; c.fy+=dv.y;
        ++c.touches; c.hits+=impulse>0;
        c.damage+=2LL*sq(pos(impulse-72));
    }
    void collide() {
        World& s=d.world;
        // All positions and velocities stay immutable throughout pair enumeration.
        for(int i=0;i<s.n;i++){
            const auto& a=s.a[i]; if(!a.e)continue;
            int id=d.owner[i]; Individual& x=d.life[id];
            int j=x.parent_index<0?-1:d.where[x.parent_index];
            if(j>=0 && s.a[j].e){
                x.parent_same_basin_ticks+=boxof(s,a.p)==boxof(s,s.a[j].p);
                x.parent_collision_ticks+=norm2(a.p-s.a[j].p)<sq(2*RAD);
            }
            for(int l=0;l<i;l++){
                const auto& b=s.a[l]; if(!b.e)continue;
                V sep=a.p-b.p; int rr=norm2(sep); if(rr>=sq(2*RAD))continue;
                ++d.run.collision_pairs;
                int r=hi(1,root(rr)); V n=rr?scale(sep,1024,r):V{};
                int z=pos(-dot(a.v-b.v,n)/1024)*5*a.mass*b.mass/(4*(a.mass+b.mass));
                V kick=scale(n,RAD-r/2+1,1024);
                add_impulse(buf.imp[i],kick,scale(n,z/a.mass,1024),z/a.mass);
                add_impulse(buf.imp[l],V{}-kick,V{}-scale(n,z/b.mass,1024),z/b.mass);
            }
        }
        for(int i=0;i<s.n;i++){
            auto& a=s.a[i]; if(!a.e)continue;
            auto& x=d.life[d.owner[i]]; const auto& c=buf.imp[i];
            if(c.touches){
                ++x.collision_ticks;
                int ia=boxof(s,a.p);
                V dp=limit({int(clamp64(c.x,800)),int(clamp64(c.y,800))},800);
                V dv={int(clamp64(c.vx,4096)),int(clamp64(c.vy,4096))};
                V df={int(clamp64(c.fx,4096)),int(clamp64(c.fy,4096))};
                if(dp.x!=c.x||dp.y!=c.y||dv.x!=c.vx||dv.y!=c.vy||df.x!=c.fx||df.y!=c.fy){
                    ++d.run.impulse_clamp_events; ++x.impulse_clamp_events;
                }
                a.p=a.p+dp; a.v=a.v+dv; a.force=a.force+df;
                assert(L(a.hurt)+c.damage<=INT_MAX);
                a.hits+=int(c.hits); a.hurt+=int(c.damage);
                buf.floor[i]+=std::max<L>(0,c.damage-a.e); spend(a,int(c.damage));
                if(a.e) charge_bounds(a,ia,i);
            }
            int top=NX*s.pitch-1-RAD;
            if(a.p.x<RAD||a.p.x>top||a.p.y<RAD||a.p.y>top){
                ++d.run.oob_clamp_events; ++x.oob_clamp_events;
                a.p.x=std::clamp(a.p.x,RAD,top); a.p.y=std::clamp(a.p.y,RAD,top);
            }
        }
    }
    void commit_life(int slot) {
        World& s=d.world; int id=d.owner[slot]; Animal& a=s.a[slot];
        Meta& m=d.aux[id]; Individual& x=d.life[id];
        int gained=a.income-buf.income[slot],lost=a.loss-buf.loss[slot];
        int mass=a.absorbed-buf.mass[slot];
        assert(gained>=0 && lost>=0 && gained+lost==mass);
        x.K_absorbed+=mass>0; x.K_pos_ticks+=gained>lost;
        x.K_bouts+=mass>0&&!m.prev_abs; m.prev_abs=mass>0;
        x.K_nonzero_chem+=gained!=lost;
        x.K_net_bouts+=(gained!=lost)&&!m.prev_net; m.prev_net=gained!=lost;
        m.pending=gained!=lost;
        a.flow=a.e-buf.pre[slot];
        x.floor_deficit+=buf.floor[slot];
        x.aliveTicks=a.aliveTicks; x.income=a.income; x.loss=a.loss; x.absorbed=a.absorbed;
        x.hits=a.hits; x.hurt=a.hurt; x.motor=a.motor; x.rent=a.rent; x.Z_own=own(a);
        x.e=a.e; x.x=a.p.x; x.y=a.p.y; x.vx=a.v.x; x.vy=a.v.y; x.fx=a.force.x; x.fy=a.force.y;
        x.flow=a.flow; m.last=a;
        assert(a.e==BIRTH+x.Z_own-x.birth_spend+x.floor_deficit);
        const Pool& p=*pools[id];
        x.n_final=p.n; x.divisions=p.divisions; x.cell_deaths=p.deaths; x.edges_final=p.bonded-p.pruned;
        if(!a.e){
            buf.died[buf.died_count++]=id;
            x.death_tick=s.clock; x.K_undelivered_chem+=m.pending; m.pending=0;
            d.where[id]=-1;
            if(compare_retired){
                retired.emplace_back(); auto& v=retired.back();
                v.i=id; std::memcpy(v.bits.data(),&p,sizeof(Pool));
            }
            pools[id].reset();
        }
        if(x.first_pos_Z_own<0 && x.Z_own>0){
            x.first_pos_Z_own=s.clock; x.first_pos_age=a.aliveTicks;
            x.first_pos_K_delivered=x.K_delivered; x.first_pos_K_absorbed=x.K_absorbed;
            x.first_pos_K_undelivered=x.K_undelivered_chem; x.first_pos_K_pending=m.pending;
            x.first_pos_K_bouts=x.K_bouts; x.first_pos_K_pos_ticks=x.K_pos_ticks;
        }
        assert(x.K_delivered+x.K_undelivered_chem+m.pending==x.K_nonzero_chem);
    }
    void advance_cont(bool keep_native_slots=false) {
        World& s=d.world;
        buf.died_count=0;
        move(); collide();
        for(int i=0;i<s.n;++i)s.a[i].contacts=0;
        std::sort(buf.order,buf.order+s.n,[&](int a,int b){return s.stable[a]<s.stable[b];});
        uptake_cont(s,buf.order,buf.floor);
        ledger13_cont(s,false);
        for(int i=0;i<s.n;i++){
            if(buf.pre[i]) commit_life(i);
            else s.a[i].flow=0;
        }
        if(keep_native_slots)return;
        int j=0;
        for(int i=0;i<s.n;i++)if(s.a[i].e){
            if(i!=j){s.a[j]=s.a[i];s.stable[j]=s.stable[i];d.owner[j]=d.owner[i];}
            d.where[d.owner[j]]=j;
            j++;
        }
        s.n=j;
    }

    bool legal(int slot,V pos0) const {
        const auto& s=d.world;
        V c=centre(s,boxof(s,s.a[slot].p));
        if(ab(pos0.x-c.x)>803||ab(pos0.y-c.y)>803)return false;
        for(int j=0;j<s.n;j++)if(s.a[j].e>0&&norm2(pos0-s.a[j].p)<sq(2*RAD))return false;
        return true;
    }
    void birth_pass() {
        auto& s=d.world; auto& r=d.run;
        int count=0;
        for(int i=0;i<s.n;i++)if(s.a[i].e>=2*BIRTH){
            int id=d.owner[i]; Individual& x=d.life[id]; int angle=angle_for(r,x);
            int q=0; V p{};
            for(;q<4;++q){
                p=s.a[i].p+offset(angle+256*q);
                if(legal(i,p))break;
            }
            if(q==4){
                ++x.birth_attempts; ++x.spatial_birth_blocked; ++r.spatial_birth_blocked;
            }else buf.proposals[count++]={id,angle,q,p,false};
        }
        if(!count)return;
        for(int i=0;i<count;i++)for(int j=0;j<i;j++){
            Proposal& a=buf.proposals[i]; Proposal& b=buf.proposals[j];
            if(norm2(a.p-b.p)<sq(2*RAD))a.blocked=b.blocked=true;
        }
        std::sort(buf.proposals,buf.proposals+count,[&](const Proposal& a,const Proposal& b){
            const auto &x=d.life[a.parent],&y=d.life[b.parent];
            return x.lineage==y.lineage?x.par_seq<y.par_seq:x.lineage<y.lineage;
        });
        for(int i=0;i<count;i++){
            auto& p=buf.proposals[i]; auto& x=d.life[p.parent];
            int attempt=x.birth_attempts++;
            if(p.blocked){
                ++r.concurrent_birth_deferred; ++x.concurrent_birth_deferred;
                continue;
            }
            int l=x.lineage;
            int ord=d.next_ordinal[l]++;
            auto& par=s.a[d.where[p.parent]];
            assert(par.e>=2*BIRTH && par.e==x.e);
            int prev_e=par.e,prev_flow=par.flow;
            par.e-=BIRTH; x.birth_spend+=BIRTH; x.e=par.e;
            d.aux[p.parent].last=par;
            if(!x.children_born++){
                x.first_child_tick=s.clock;
                x.first_child_K_delivered=x.K_delivered; x.first_child_K_absorbed=x.K_absorbed;
                x.first_child_K_undelivered=x.K_undelivered_chem; x.first_child_K_pending=d.aux[p.parent].pending;
                x.first_child_K_bouts=x.K_bouts; x.first_child_K_pos_ticks=x.K_pos_ticks;
            }
            assert(x.e==BIRTH+x.Z_own-x.birth_spend+x.floor_deficit && x.flow==par.flow);
            Animal a{}; a.e=BIRTH; a.p=p.p;
            U key=mix(raw_key(r,0,l,ord));
            a.mass=46+roll(key)%10; a.drag=24+roll(key)%8;
            a.ds=1+roll(key)%3; a.da=1+roll(key)%3;
            a.eye=roll(key)&131071; a.limb=a.eye;
            attach_new(a,l,p.parent,ord,mix(raw_key(r,1,l,ord)),p.angle,p.q,attempt);
            auto& y=d.life[r.total_born-1];
            y.par_x=par.p.x; y.par_y=par.p.y; y.par_e_pre=prev_e; y.par_e_post=par.e;
            y.par_flow_pre=prev_flow; y.par_flow_post=par.flow;
        }
    }
    void ages() {
        auto& s=d.world;
        for(int i=0;i<buf.died_count;++i){
            int id=buf.died[i]; const auto& x=d.life[id];
            for(int k=0;k<3;++k)if(x.aliveTicks==A0[k])age_row(id,k);
        }
        for(int i=0;i<s.n;i++){
            int id=d.owner[i]; auto& x=d.life[id]; auto& m=d.aux[id];
            if(s.clock==H){ x.K_undelivered_chem+=m.pending; m.pending=0; }
            int k=x.aliveTicks==64?0:x.aliveTicks==128?1:x.aliveTicks==256?2:-1;
            if(k>=0) age_row(id,k);
        }
    }
    void age_row(int id,int k) {
        auto& x=d.life[id];
        assert(!x.age_observed[k] && x.aliveTicks==A0[k]);
        x.age_observed[k]=1; x.age_alive[k]=x.e>0;
        x.age_parent_alive[k]=x.parent_index>=0&&d.where[x.parent_index]>=0;
        x.age_K_pending[k]=d.aux[id].pending;
#define AT(F) x.age_##F[k]=x.F
        AT(Z_own);AT(e);AT(birth_spend);AT(income);AT(loss);AT(hurt);AT(motor);AT(rent);AT(floor_deficit);
        AT(cell_ticks);AT(K_delivered);AT(K_absorbed);AT(K_undelivered_chem);AT(K_nonzero_chem);AT(K_bouts);
        AT(K_pos_ticks);AT(parent_overlap_ticks);AT(parent_same_basin_ticks);AT(parent_collision_ticks);
#undef AT
    }
    void snapshot(int clock) {
        auto& r=d.run;
        int start=d.frames_written;
        assert(start<16&&clock==(start/4+1)*512);
        for(int i=0;i<4;i++){
            Snapshot& a=d.frames[d.frames_written++];
            stamp_id(a,r); a.clock=clock; a.lineage=i; a.present=i<r.founders; a.max_gen=-1;
        }
        for(int i=0;i<r.total_born;++i){
            const Individual& x=d.life[i];
            Snapshot& a=d.frames[start+x.lineage];
            ++a.total_born; a.born_F1+=x.gen==1; a.born_F2plus+=x.gen>=2;
            a.max_gen=std::max(a.max_gen,x.gen);
            if(x.e){
                ++a.alive; a.alive_desc+=x.gen>=1; a.alive_F2plus+=x.gen>=2;
                a.founder_alive+=x.gen==0; a.n_live+=x.n_final;
            }
#define SUM(F) a.F+=x.F
            SUM(e);SUM(Z_own);SUM(birth_spend);SUM(floor_deficit);SUM(income);SUM(loss);SUM(motor);SUM(rent);
            SUM(hurt);SUM(absorbed);SUM(aliveTicks);SUM(cell_ticks);SUM(K_absorbed);SUM(K_nonzero_chem);
            SUM(K_delivered);SUM(K_undelivered_chem);SUM(spatial_birth_blocked);SUM(concurrent_birth_deferred);
#undef SUM
            a.K_pending+=d.aux[i].pending;
        }
    }
    void step() {
        assert(d.world.clock<H);
        decide(); advance_cont(); birth_pass(); ages();
        if(d.world.clock%512==0)snapshot(d.world.clock);
    }
    void finish_run() {
        auto& s=d.world; auto& r=d.run;
        assert(s.clock==H || s.n==0);
        ledger13_cont(s,false);
        while(d.frames_written<16)snapshot(512*(d.frames_written/4+1));
        r.active_alive=s.n; r.final_clock=s.clock;
        for(int i=0;i<r.total_born;i++){
            auto& x=d.life[i];
            assert(!d.aux[i].pending && x.K_delivered+x.K_undelivered_chem==x.K_nonzero_chem);
            x.energy_residual=x.e-BIRTH-x.Z_own+x.birth_spend-x.floor_deficit;
            assert(!x.energy_residual && (x.death_tick<0)==(x.e>0) && bool(pools[i])==(x.e>0));
            assert(x.aliveTicks==(x.e?H:x.death_tick)-x.birth_tick);
            assert(x.birth_attempts==x.spatial_birth_blocked+x.concurrent_birth_deferred+x.children_born);
            r.total_e+=x.e; r.total_Z+=x.Z_own; r.total_birth_spend+=x.birth_spend;
            r.total_floor_deficit+=x.floor_deficit; r.total_absorbed+=x.absorbed;
            r.total_income+=x.income; r.total_loss+=x.loss; r.total_cell_ticks+=x.cell_ticks;
            r.total_aliveTicks+=x.aliveTicks; r.total_K_nonzero_chem+=x.K_nonzero_chem;
            r.total_K_delivered+=x.K_delivered; r.total_K_undelivered_chem+=x.K_undelivered_chem;
        }
        r.energy_residual=r.total_e-r.energy_start-r.total_Z-r.total_floor_deficit;
        assert(r.total_birth_spend==(r.total_born-r.founders)*BIRTH&&!r.energy_residual);
        assert(r.total_income<=ENERGY_LIMIT && r.total_born-r.founders<=383 && !r.pop_cap_blocked_births);
        r.water0=s.water0; r.boundaryV=s.boundaryV;
        for(int j=0;j<s.nodes;j++){
            const auto& b=s.b[j];
            r.water+=b.water;
            if(b.kind==1)r.reserve[b.band]+=b.store;
            for(int k=0;k<S;k++)r.pool[k]+=b.m[k];
        }
        r.water_residual=r.water-r.water0-r.boundaryV; assert(!r.water_residual);
        L all=0,pos_mass=0;
        for(int k=0;k<S;k++){
#define W(F) r.F[k]=s.F[k]
            W(eps);W(pool0);W(stock0);W(ventOut);W(drainOut);W(extracted);W(boundaryM);W(recharged);W(recharge_overflow);
#undef W
            L out=r.ventOut[k]+r.drainOut[k];
            r.mass_residual[k]=r.pool[k]+r.reserve[k]+out+r.extracted[k]-r.pool0[k]-r.stock0[k]-r.recharged[k];
            r.boundary_residual[k]=r.stock0[k]+r.recharged[k]-r.reserve[k]-out-r.boundaryM[k];
            r.supply_residual[k]=r.recharged[k]+r.recharge_overflow[k]-1536LL*s.clock;
            assert(!r.mass_residual[k]&&!r.boundary_residual[k]&&!r.supply_residual[k]);
            all+=r.extracted[k]; if(s.eps[k]>0)pos_mass+=r.extracted[k];
        }
        assert(all==r.total_absorbed && pos_mass==r.total_income && all-pos_mass==r.total_loss);
    }
};
using Sim=std::unique_ptr<Simulation>;
inline Sim make(Context c,int a,int b,int w,int n=0){
    auto x=std::make_unique<Simulation>(c.dna); x->initialize(c.keys,a,b,w,n); return x;
}
}

