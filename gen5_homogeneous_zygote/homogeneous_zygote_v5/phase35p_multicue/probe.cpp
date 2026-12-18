// Phase35P-PLAN v1.1. No selection. Inputs to all branches are copied from read-only states.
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
#include <cstddef>
#include <algorithm>
#ifdef NDEBUG
#error Assertions are mandatory
#endif
using namespace tide;
static_assert(sizeof(DNA)==80 && sizeof(Edge)==65*sizeof(I) && sizeof(I)==2 && FAN==16 && CAP==1024 && S==6);
static_assert(std::is_trivially_copyable_v<Pool> && std::is_trivially_copyable_v<Lagoon> && sizeof(L)==8);
struct Account {
    L executed,e0,e1,steps,income,loss,motor,rent,hurt,absorbed,Y,Z,clip,x,y,basin,n,divisions,deaths,bonded,pruned,frac,water,net_water;
    L draw[S],pool[S],store[S],vent[S],drain[S];
};
struct World {
    L water_id,w,seed,salt,birth_key,x0,y0,mass,drag,ds,da,eye,limb,photons_native,photons_pre,photons_base,water0,water_base,boundary_base;
    L eps[S],vent_order[S],stock0[S],pool_base[S],store_base[S],vent_base[S],drain_base[S];
    L spatial[8],temporal[8],raw_equal,delayed_zero,delivered;
};
struct Value {
    L eight_drift,eight_geom,eight_m[3],twentyfour_1cue,eight_max1,eight_bit,eight_3cue,eight_taste1,tied,flip_any;
    L argmax[8],disjoint[3];
};
struct Oracle {World world;Account a[5][8];L first_take[S],x1,y1,taste[8];Value value[2];};
struct Exposure {Account life;L alive,n256,flow,synthesis_sum,first_unequal[3];};
struct Recall {Account life;L dx32,dy32,accel32,cells_checked,edge_slots_checked;};
struct Pair {L plus,minus,both,eq256,eq255,pool_equal,recall_equal,plus_equal,minus_equal,u,z,clip,dx32,dy32,accel32,f[3];};
struct Row {
    L pkg,cap,island,w,seed,salt,t_exp,birth_key,x0,y0,sum8_n_256,n_alive,immutable_checks,eps[S];
    Exposure exposure[8];Account unreset[2][2];Recall recall[8];Account live[8][5];
    Pair pair[3][4];
    L eight_U_single[3],eight_U_Z_single[3],eight_U_single_all[3],eight_F[3][3];
    L twentyfour_U_1pair,twentyfour_F_1pair,both_global;
    L two_U_unreset[3],two_U_reset_global[3],two_U_unreset_all[3],two_U_reset_global_all[3];
    uint16_t exp_take[8][256][6];
};
static_assert(sizeof(Row)==ROW_BYTES && sizeof(Oracle)==ORACLE_BYTES && sizeof(Account)==54*8);
struct Entry {Lagoon native,base;};
template<class T> inline bool equal_bytes(const T& a,const T& b){return std::memcmp(&a,&b,sizeof(T))==0;}
template<class T> inline void copy_to(T& a,const T& b){std::memcpy(&a,&b,sizeof(T));}
static void signs(Lagoon& s,const Lagoon& native,int idx){
    for(int k=0;k<6;++k)s.eps[k]=native.eps[k]*((idx>>(k/2)&1)?-1:1);
}
static void account(Account& z,const Lagoon& init,const Lagoon& last,const Pool* p=nullptr,bool neutral=false){
    const Animal &a=init.a[0],&b=last.a[0];
    assert(a.e>0 && !z.executed);
    z.executed=1;z.e0=a.e;z.e1=b.e;z.steps=b.aliveTicks-a.aliveTicks;
    z.income=b.income-a.income;z.loss=b.loss-a.loss;z.motor=b.motor-a.motor;
    z.rent=b.rent-a.rent;z.hurt=b.hurt-a.hurt;z.absorbed=b.absorbed-a.absorbed;
    z.Y=z.e1-z.e0;z.Z=z.income-z.loss-BASE*z.steps-z.motor-z.rent-z.hurt;
    z.clip=std::max<L>(0,-z.e0-z.Z);assert(z.Y==z.Z+z.clip);
    z.x=b.p.x;z.y=b.p.y;z.basin=boxof(last,b.p);
    if(p){
        z.n=p->n;z.divisions=p->divisions;z.deaths=p->deaths;z.bonded=p->bonded;z.pruned=p->pruned;z.frac=p->frac;
        assert(p->n==1+p->divisions-p->deaths);
    }
    L draw=0,in=0,out=0;
    for(int j=0;j<last.nodes;j++){
        const Basin& cell=last.b[j];z.water+=cell.water;
        if(cell.kind==1)z.store[cell.band]+=cell.store;
        for(int k=0;k<S;k++)z.pool[k]+=cell.m[k];
    }
    z.net_water=last.boundaryV;assert(z.water==last.water0+z.net_water);
    for(int k=0;k<S;k++){
        z.vent[k]=last.ventOut[k];z.drain[k]=last.drainOut[k];
        z.draw[k]=last.extracted[k]-init.extracted[k];assert(z.draw[k]>=0);
        draw+=z.draw[k];(last.eps[k]>0?in:out)+=z.draw[k];
        assert(z.pool[k]+z.store[k]+z.vent[k]+z.drain[k]+last.extracted[k]==L(last.pool0[k])+last.stock0[k]);
    }
    assert(draw==z.absorbed && z.income==(neutral?0:in) && z.loss==(neutral?0:out));
}
static void prepare(Entry& init,World& meta,int seed,int w,Lagoon& scratch){
    Lagoon& native=init.native;Lagoon& base=init.base;
    int salt=seed^0x54dbdc4;
    flood(native,{seed,4,salt,16,1},1);
    const Animal born=native.a[0];const V birth_p=born.p;
    assert(born.e==BIRTH && born.ds>=1 && born.ds<=3 && born.da>=1 && born.da<=3);
    meta.water_id=WORLD_ID;meta.w=w;meta.seed=seed;meta.salt=salt;meta.birth_key=birthkey(salt,0);
    meta.x0=birth_p.x;meta.y0=birth_p.y;meta.mass=born.mass;meta.drag=born.drag;
    meta.ds=born.ds;meta.da=born.da;meta.eye=born.eye;meta.limb=born.limb;
    meta.photons_native=native.photons;assert(native.photons==mix(U(seed)^0x720bf80cu));
    flood(base,{seed,4,salt,16,1},1);
    assert(equal_bytes(native,base));base.a[0].e=0;
    base.photons=mix(U(seed)^0x51a7c3d9u);meta.photons_pre=base.photons;
    for(int t=0;t<256;t++){
        tide_step(base,true);ledger13(base,false);
        assert(!base.a[0].e && !base.a[0].absorbed);
        for(auto x:base.extracted)assert(x==0);
        for(const auto& b:base.b)assert(!b.ox&&!b.oy);
    }
    Animal& a=base.a[0];a={};a.p=birth_p;a.e=BIRTH;
    a.mass=born.mass;a.drag=born.drag;a.ds=born.ds;a.da=born.da;a.eye=born.eye;a.limb=born.limb;
    assert(equal_bytes(a,born) && !a.flow && base.clock==256);
    meta.photons_base=base.photons;meta.water0=base.water0;meta.boundary_base=base.boundaryV;
    int n=0;
    for(int i=0;i<24;i++){
        const Basin& b=base.b[outlet(i)];
        if(b.kind==1){assert(n<6);meta.vent_order[n++]=b.band;}
    }
    assert(n==6);
    for(const auto& b:base.b){
        meta.water_base+=b.water;
        if(b.kind==1)meta.store_base[b.band]+=b.store;
        for(int k=0;k<6;k++)meta.pool_base[k]+=b.m[k];
    }
    for(int k=0;k<6;k++){
        meta.eps[k]=native.eps[k];meta.stock0[k]=base.stock0[k];meta.vent_base[k]=base.ventOut[k];meta.drain_base[k]=base.drainOut[k];
    }
    Sense raw{};Patch film{};see(base,0,film,raw);
    int counts[7]={};
    for(int h=0;h<8;h++){
        copy_to(scratch,base);signs(scratch,native,h);Sense f{};see(scratch,0,film,f);
        assert(equal_bytes(f,raw));meta.raw_equal++;
        Transit pipe{};Sense empty{},directed=raw;
        orient(directed,(a.eye&65536)?a.eye:((-a.eye)&65535));
        for(int t=0;t<=a.ds;t++){
            Sense current=raw;
            const Sense& sent=afferent(pipe,current,a,t);
            if(t<a.ds){assert(equal_bytes(sent,empty));meta.delayed_zero++;}
            else {assert(equal_bytes(sent,directed));meta.delivered++;}
        }
        int temp[]={0,2,4,1,3,5};
        for(int j=0;j<6;j++){
            int u=(j+1)%6;
            meta.spatial[h]+=scratch.eps[meta.vent_order[j]]!=scratch.eps[meta.vent_order[u]];
            if constexpr(WORLD_ID==34)meta.temporal[h]+=scratch.eps[temp[j]]!=scratch.eps[temp[u]];
        }
        assert(meta.spatial[h]==2 || meta.spatial[h]==4 || meta.spatial[h]==6);
        if constexpr(WORLD_ID==34)counts[meta.temporal[h]]++;
    }
    if constexpr(WORLD_ID==34)assert(counts[2]==6 && counts[4]==0 && counts[6]==2);
}
static void ladder(Oracle& o,int j){
    Value& v=o.value[j];
    auto y=[&](int a,int h){const Account& b=o.a[a][h];return j?b.Z:b.Y;};
    constexpr L low=-(1LL<<52);
    v.eight_geom=v.eight_bit=v.eight_max1=low;
    for(int a=0;a<5;++a){
        L sum=0;for(int h=0;h<8;h++)sum+=y(a,h);
        if(!a)v.eight_drift=sum;
        v.eight_geom=std::max(v.eight_geom,sum);
        for(int b=0;b<5;b++){
            L bits=0;for(int h=0;h<8;h++)bits+=std::max(y(a,h),y(b,h));
            v.eight_bit=std::max(v.eight_bit,bits);
        }
    }
    for(int h=0;h<8;h++){
        L best=low;
        for(int a=0;a<5;a++)best=std::max(best,y(a,h));
        v.eight_3cue+=best;
        for(int a=0;a<5;a++)if(y(a,h)==best)v.argmax[h]|=1<<a;
        assert(v.argmax[h]);v.tied+=bool(v.argmax[h]&(v.argmax[h]-1));
    }
    for(int m=0;m<3;m++){
        for(int bit=0;bit<2;bit++){
            L best=low;
            for(int a=0;a<5;++a){
                L sum=0;for(int h=0;h<8;h++)if(((h>>m)&1)==bit)sum+=y(a,h);
                best=std::max(best,sum);
            }
            v.eight_m[m]+=best;
        }
        v.twentyfour_1cue+=v.eight_m[m];v.eight_max1=std::max(v.eight_max1,v.eight_m[m]);
        for(int h=0;h<8;h++)if(!(h&(1<<m)))v.disjoint[m]+=!(v.argmax[h]&v.argmax[h^(1<<m)]);
    }
    for(int g=-1;g<=1;g++){
        L best=low;
        for(int a=0;a<5;a++){
            L sum=0;for(int h=0;h<8;h++)if(o.taste[h]==g)sum+=y(a,h);
            best=std::max(best,sum);
        }
        v.eight_taste1+=best;
    }
    int common=31;for(auto b:v.argmax)common&=b;
    v.flip_any=!common;assert(v.flip_any==(v.eight_3cue>v.eight_geom));
    assert(v.eight_drift<=v.eight_geom && 3*v.eight_geom<=v.twentyfour_1cue && v.twentyfour_1cue<=3*v.eight_max1);
    assert(v.eight_max1<=v.eight_bit && v.eight_bit<=v.eight_3cue);
    assert(v.eight_geom<=v.eight_taste1 && v.eight_taste1<=v.eight_3cue);
}
static void oracle(const Entry& e,Oracle& o,Lagoon& s){
    for(int a=0;a<5;++a)for(int h=0;h<8;++h){
        copy_to(s,e.base);signs(s,e.native,h);Animal& z=s.a[0];
        Transit pipe{};Motor m{};if(a)m.lane[a-1]=264;
        for(int t=0;t<256 && z.e>0;t++){
            V u=efferent(pipe,thrust(m),z,t);int rent=0;advance(s,&u,&rent);
            if(!t){
                assert(!u.x&&!u.y);
                if(!a && !h){
                    o.x1=z.p.x;o.y1=z.p.y;
                    for(int k=0;k<6;k++)o.first_take[k]=s.extracted[k];
                }
                assert(z.p.x==o.x1 && z.p.y==o.y1);
                for(int k=0;k<6;k++)assert(o.first_take[k]==s.extracted[k]);
                L g=(z.income>z.loss)-(z.income<z.loss);
                if(!a)o.taste[h]=g;
                assert(o.taste[h]==g);
            }
        }
        account(o.a[a][h],e.base,s);
        assert(!z.rent && s.clock==256+z.aliveTicks);
    }
    ladder(o,0);ladder(o,1);
}
// The inactive tail (cap..1023) is kept zero on both sides for the entire group.
// Kernel code never addresses it. Copy all potentially mutable cells + the full
// Pool header, including inactive historical slots below cap.
struct Buffers {
    Pool birth,exposure[8],fork[8],run,settled;
    Lagoon start,scene,early[2],scratch;
    Transit pipe,delay[2];
    int last_cap;
    void reset(int cap){
        if(cap!=last_cap){std::memset(this,0,sizeof *this);last_cap=cap;}
    }
};
struct EndState {Pool tissue; Lagoon water; Transit delay;};
static void clone(Pool& dst,const Pool& src,int cap){
    static_assert(offsetof(Pool,copy)==CAP*sizeof(Cell));
    assert(src.n>=1 && src.n<=cap);
    if(cap==CAP){copy_to(dst,src);return;}
    std::memcpy(dst.z,src.z,cap*sizeof(Cell));
    constexpr size_t at=offsetof(Pool,copy);
    std::memcpy(reinterpret_cast<char*>(&dst)+at,reinterpret_cast<const char*>(&src)+at,sizeof(Pool)-at);
}
static void frozen(const Pool& snap,const Pool& p,Recall& out){
    assert(p.n==snap.n && p.divisions==snap.divisions && p.deaths==snap.deaths &&
           p.bonded==snap.bonded && p.pruned==snap.pruned && p.muscular==snap.muscular &&
           p.sensory==snap.sensory && p.created==snap.created && p.lost==snap.lost && p.recycled==snap.recycled);
    for(int i=0;i<p.n;i++){
        const Cell &c=p.z[i], &d=snap.z[i];
        assert(c.na==d.na && c.no==d.no && c.degree==d.degree && c.degree>=0 && c.degree<=FAN);
        assert(equal_bytes(c.quad,d.quad) && !c.synthesis && !d.synthesis);
        assert(equal_bytes(c.aff,d.aff) && equal_bytes(c.out,d.out) && equal_bytes(c.in,d.in));
        out.cells_checked++;out.edge_slots_checked+=FAN+2;
    }
}
template<bool recall=false> static inline int step(Pool& p,Lagoon& s,Transit& pipe,const DNA& dna,int cap,int t){
    constexpr Flags opt{false,true,true,true};
    Animal& a=s.a[0];const int before=a.e,absorbed=a.absorbed;
    int bill=0,accel=0;V u{};
    if(before){
        Sense f;Patch film{};see(s,0,film,f);
        const Sense& input=afferent(pipe,f,a,t);
        Motor m;
        if constexpr(recall){
            int cost=upkeep(p);
            m=probe_tick(opt,p,dna,input,a.flow,a.e,cap,Intact,bill);
            assert(bill==cost/2048 && p.frac==cost%2048);
            for(int i=0;i<p.n;i++)assert(!p.z[i].synthesis);
        }else m=tick(p,dna,input,a.flow,a.e,cap,Intact,bill);
        assert(p.n>0 && p.n<=cap);
        u=efferent(pipe,thrust(m),a,t);
        if constexpr(recall)accel=norm2(scale(u,1,a.mass))>0;
    }
    if constexpr(recall)probe_advance(opt,s,&u,&bill);else advance(s,&u,&bill);
    if(!before)assert(!a.e && a.absorbed==absorbed);
    L extracted=0;for(auto v:s.extracted)extracted+=v;
    assert(extracted==a.absorbed && a.flow==a.e-before);
    if constexpr(recall)assert(!a.income && !a.loss);else assert(a.income+a.loss==a.absorbed);
    return accel;
}
static int target(int h,int k){return k==0?h:k==4?7-h:h^(1<<(k-1));}
static void exposure(Buffers& b,Row& row,const DNA& dna,int h){
    Exposure& e=row.exposure[h];Pool& p=b.exposure[h];Lagoon& s=b.scene;
    int cap=row.cap;
    clone(p,b.birth,cap);copy_to(s,b.start);signs(s,b.start,h);b.pipe={};
    for(auto& first:e.first_unequal)first=256;
    for(int t=0;t<row.t_exp;t++){
        int pre[6];std::memcpy(pre,s.extracted,sizeof pre);
        step(p,s,b.pipe,dna,cap,t);
        auto& v=row.exp_take[h][t];
        for(int k=0;k<6;k++){
            int take=s.extracted[k]-pre[k];assert(take>=0 && take<=s.umax);v[k]=uint16_t(take);
        }
        for(int m=0;m<3;m++)if(v[2*m]!=v[2*m+1] && e.first_unequal[m]==256)e.first_unequal[m]=t;
    }
    assert(s.clock==row.t_exp);
    account(e.life,b.start,s,&p);e.alive=s.a[0].e>0;e.n256=e.alive?p.n:0;
    row.sum8_n_256+=e.n256;row.n_alive+=e.alive;
    e.flow=s.a[0].flow;
    for(int i=0;i<p.n;i++)e.synthesis_sum+=p.z[i].synthesis;
    if(h==0 || h==7){copy_to(b.early[h/7],s);b.delay[h/7]=b.pipe;}
    if(e.alive)clone(b.fork[h],p,cap);
    if(!row.t_exp)assert(e.alive && e.n256==1 && equal_bytes(b.birth,b.fork[h]));
}
static void continuous(Buffers& b,Row& r,const DNA& dna,int side,EndState* check){
    const int h=side*7;
    const auto& src=b.early[side];
    auto& s=b.scene;
    if(!r.exposure[h].alive){
        // Never continue a dead history. For the independent native end-state
        // check only, preserve its stopped tissue, delay and clock-256 lagoon.
        if(!side && check){
            copy_to(check->tissue,b.exposure[h]);copy_to(check->water,src);check->delay=b.delay[0];
        }
        return;
    }
    for(int k=0;k<2;k++){
        clone(b.run,b.fork[h],r.cap);
        copy_to(s,src);signs(s,b.start,7*k);b.pipe=b.delay[side];
        assert(s.a[0].flow==r.exposure[h].flow && s.clock==r.t_exp);
        for(int t=r.t_exp;t<r.t_exp+256;t++)step(b.run,s,b.pipe,dna,r.cap,t);
        assert(s.clock==r.t_exp+256);
        account(r.unreset[side][k],src,s,&b.run);
        if(!side && !k && check){
            copy_to(check->tissue,b.run);copy_to(check->water,s);check->delay=b.pipe;
        }
    }
}
static void controlled(Buffers& b,Row& row,const Entry& entry,const DNA& dna,int h){
    if(!row.exposure[h].alive)return;
    int cap=row.cap;const Pool& fork=b.fork[h];
    clone(b.settled,fork,cap);
    for(int i=0;i<b.settled.n;i++)b.settled.z[i].synthesis=0;
    auto& s=b.scene;
    for(int k=-1;k<5;k++){
        clone(b.run,b.settled,cap);copy_to(s,entry.base);b.pipe={};
        const Animal& a=s.a[0];assert(s.clock==256 && a.e==BIRTH && a.p.x==row.x0 && a.p.y==row.y0 && !a.flow);
        if(k<0){
            Recall& z=row.recall[h];
            for(int t=0;t<256;t++){
                int acc=step<true>(b.run,s,b.pipe,dna,cap,t);
                if(t<32)z.accel32+=acc;
                if(t==31){z.dx32=a.p.x-row.x0;z.dy32=a.p.y-row.y0;}
            }
            frozen(b.settled,b.run,z);
            account(z.life,entry.base,s,&b.run,true);
        }else{
            signs(s,b.start,target(h,k));
            for(int t=0;t<256;t++)step(b.run,s,b.pipe,dna,cap,t);
            account(row.live[h][k],entry.base,s,&b.run);
        }
        assert(s.clock==512);
    }
}
static void effects(Buffers& b,Row& r){
    for(int h=0;h<8;h++)if(r.exposure[h].alive){
        assert(equal_bytes(b.exposure[h],b.fork[h]));r.immutable_checks++;
    }
    int coverage[8][5]={};
    for(int m=0;m<3;m++){
        int bg=0;
        for(int i=0;i<8;i++)if(!(i&(1<<m))){
            int j=i^(1<<m),k=m+1; Pair& x=r.pair[m][bg++];
            x.plus=i;x.minus=j;
            for(int h:{i,j}){coverage[h][0]++;coverage[h][k]++;}
            assert(target(i,k)==j && target(j,k)==i);
            const auto &a=r.exposure[i],&d=r.exposure[j];
            x.both=a.alive*d.alive;
            assert(a.first_unequal[m]==d.first_unequal[m]);
            x.eq256=a.first_unequal[m]==256;x.eq255=a.first_unequal[m]>=255;
            if(x.both && x.eq255){assert(equal_bytes(b.fork[i],b.fork[j]));x.pool_equal=1;}
            if(x.both && x.eq256){
                assert(equal_bytes(r.recall[i],r.recall[j]));x.recall_equal=1;
                assert(equal_bytes(r.live[i][0],r.live[j][k]));x.plus_equal=1;
                assert(equal_bytes(r.live[i][k],r.live[j][0]));x.minus_equal=1;
            }
            auto diff=[&](L Account::*v){
                return (r.live[i][0].*v-r.live[i][k].*v)-(r.live[j][k].*v-r.live[j][0].*v);
            };
            x.u=diff(&Account::Y);x.z=diff(&Account::Z);x.clip=diff(&Account::clip);
            assert(x.u==x.z+x.clip);
            r.eight_U_single[m]+=x.u*x.both;r.eight_U_Z_single[m]+=x.z*x.both;r.eight_U_single_all[m]+=x.u;
            for(int u=0;u<3;u++){
                auto J=[&](int h){const auto& v=r.recall[h].life.draw;return r.eps[2*u]*(v[2*u]-v[2*u+1]);};
                x.f[u]=J(i)-J(j);r.eight_F[u][m]+=x.both*x.f[u];
                if(x.both && x.eq256)assert(!x.f[u]);
            }
            x.dx32=r.recall[i].dx32-r.recall[j].dx32;
            x.dy32=r.recall[i].dy32-r.recall[j].dy32;
            x.accel32=r.recall[i].accel32-r.recall[j].accel32;
            if(x.both && x.eq256)assert(!x.u && !x.z && !x.clip && !x.dx32 && !x.dy32 && !x.accel32);
        }
        assert(bg==4);
        r.twentyfour_U_1pair+=r.eight_U_single[m];r.twentyfour_F_1pair+=r.eight_F[m][m];
    }
    for(const auto& a:coverage)assert(a[0]==3 && a[1]==1 && a[2]==1 && a[3]==1 && a[4]==0);
    r.both_global=r.exposure[0].alive*r.exposure[7].alive;
    L Account::*fields[]={&Account::Y,&Account::Z,&Account::clip};
    for(int j=0;j<3;j++){
        auto v=fields[j];
        r.two_U_unreset_all[j]=r.unreset[0][0].*v-r.unreset[0][1].*v-r.unreset[1][0].*v+r.unreset[1][1].*v;
        r.two_U_reset_global_all[j]=r.live[0][0].*v-r.live[0][4].*v-r.live[7][4].*v+r.live[7][0].*v;
        r.two_U_unreset[j]=r.two_U_unreset_all[j]*r.both_global;
        r.two_U_reset_global[j]=r.two_U_reset_global_all[j]*r.both_global;
        if(!r.t_exp)assert(!r.two_U_unreset[j]&&!r.two_U_reset_global[j]);
    }
    if(!r.t_exp)assert(r.sum8_n_256==8 && !r.twentyfour_U_1pair && !r.twentyfour_F_1pair);
}
static void simulate(Buffers& b,Row& r,const Entry& entry,const DNA& dna,int pkg,int cap,int i,int w,int seed,int t,EndState* check){
    b.reset(cap);int salt=seed^0x54dbdc4;
    b.start={};flood(b.start,{seed,4,salt,cap,1},1);
    const V birth_p=b.start.a[0].p;
    assert(equal_bytes(b.start,entry.native));
    assert(equal_bytes(b.start.a[0],entry.base.a[0]));
    r.pkg=pkg;r.cap=cap;r.island=i;r.w=w;r.seed=seed;r.salt=salt;r.t_exp=t;r.birth_key=birthkey(salt,0);
    r.x0=birth_p.x;r.y0=birth_p.y;
    for(int k=0;k<S;k++)r.eps[k]=b.start.eps[k];
    germ(b.birth,r.birth_key);assert(b.birth.n==1);
    for(int h=0;h<8;h++)exposure(b,r,dna,h);
    for(int side=0;side<2;side++)continuous(b,r,dna,side,check);
    for(int h=0;h<8;h++)controlled(b,r,entry,dna,h);
    effects(b,r);
}
static int native_check(Buffers& b,EndState& expected,const DNA& dna,int cap,int seed){
    b.reset(cap);const int salt=seed^0x54dbdc4;
    b.start={};flood(b.start,{seed,4,salt,cap,1},1);
    germ(b.birth,birthkey(salt,0));clone(b.run,b.birth,cap);b.pipe={};
    bool stopped=expected.water.clock==256;
    for(int t=0;t<512;t++){
        step(b.run,b.start,b.pipe,dna,cap,t);
        if(stopped && t==255){
            assert(!b.start.a[0].e && equal_bytes(expected.water,b.start) &&
                   equal_bytes(expected.delay,b.pipe) && equal_bytes(expected.tissue,b.run));
        }
    }
    if(stopped){
        // Water-only audit for the stopped prefix. No organism, no scoring.
        V zero{};int bill=0;
        for(int t=0;t<256;t++)advance(expected.water,&zero,&bill);
    }
    assert(expected.water.clock==512 && equal_bytes(expected.water,b.start) &&
           equal_bytes(expected.delay,b.pipe) && equal_bytes(expected.tissue,b.run));
    return stopped;
}
int main(int argc,char** argv){
    assert(getpriority(PRIO_PROCESS,0)==19 && argc>=3);
    struct rlimit st{};assert(!getrlimit(RLIMIT_STACK,&st) && st.rlim_cur>=64UL*1024*1024);
    assert(!std::strcmp(std::getenv("OMP_STACKSIZE"),"128M") && !std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),""));
    int base=std::atoi(argv[2]);bool dev=base==884000000;
    struct stat meta{};assert(!stat("../../CPU_START.json",&meta) && (meta.st_mode&0777)==0444);
    if(!dev)assert(!stat("../../RECHECK_LOCK.json",&meta) && (meta.st_mode&0777)==0444 && base==992000000);
    assert(omp_get_max_threads()==16 && !omp_get_dynamic());
    double pre=0,act=0,zero=0,verify=0;
    int stopped=0;
    std::vector<Entry> entries(256);
    if(!std::strcmp(argv[1],"oracle")){
        assert(argc==3 && PACKAGE_ID<2);
        std::vector<Oracle> out(256);
        double t=omp_get_wtime();
        #pragma omp parallel num_threads(16)
        {
            assert(omp_get_num_threads()==16 && getpriority(PRIO_PROCESS,0)==19);
            auto scratch=std::make_unique<Lagoon>();
            #pragma omp for schedule(dynamic,1)
            for(int w=0;w<256;++w)prepare(entries[w],out[w].world,base+w,w,*scratch);
        }
        pre=omp_get_wtime()-t;t=omp_get_wtime();
        #pragma omp parallel num_threads(16)
        {
            assert(omp_get_num_threads()==16 && getpriority(PRIO_PROCESS,0)==19);
            auto scratch=std::make_unique<Lagoon>();
            #pragma omp for schedule(dynamic,1)
            for(int w=0;w<256;++w)oracle(entries[w],out[w],*scratch);
        }
        act=omp_get_wtime()-t;
        assert(std::fwrite(out.data(),sizeof(Oracle),256,stdout)==256);
        assert(std::fwrite(entries.data(),sizeof(Entry),256,stdout)==256);
    }else{
        assert(!std::strcmp(argv[1],"rows") && argc>=4);
        assert(std::fread(entries.data(),sizeof(Entry),256,stdin)==256 && std::fgetc(stdin)==EOF);
        DNA genes[4];FILE *fp=std::fopen("genes.bin","rb");
        assert(fp && std::fread(genes,80,4,fp)==4 && std::fgetc(fp)==EOF);std::fclose(fp);
        std::vector<int> caps;
        for(int i=3;i<argc;i++){
            int cap=std::atoi(argv[i]);assert(cap==16 || cap==64 || cap==256 || cap==1024);
            if(!caps.empty())assert(cap>caps.back());
            caps.push_back(cap);
        }
        const int n=caps.size();
        assert(caps[0]==16 && (!dev || n==4));
        std::vector<Row> rows(n*1024),t0(dev?64:0);
        std::unique_ptr<EndState[]> checks(dev?new EndState[n*64]:nullptr);
        double timer=0;
        #pragma omp parallel num_threads(16) reduction(+:stopped)
        {
            assert(omp_get_num_threads()==16 && getpriority(PRIO_PROCESS,0)==19);
            auto b=std::make_unique<Buffers>();
            if(dev){
                #pragma omp single
                timer=omp_get_wtime();
                #pragma omp for schedule(dynamic,1)
                for(int j=0;j<64;j++)simulate(*b,t0[j],entries[j%16],genes[j/16],PACKAGE_ID,16,j/16,j%16,base+j%16,0,nullptr);
                #pragma omp single
                zero=omp_get_wtime()-timer;
            }
            #pragma omp single
            timer=omp_get_wtime();
            #pragma omp for schedule(dynamic,1)
            for(int j=0;j<n*1024;j++){
                int group=n-1-j/1024,i=j%4,w=(j%1024)/4;
                EndState* out=dev && w<16?&checks[group*64+i*16+w]:nullptr;
                simulate(*b,rows[group*1024+i*256+w],entries[w],genes[i],PACKAGE_ID,caps[group],i,w,base+w,256,out);
            }
            #pragma omp single
            {act=omp_get_wtime()-timer;timer=omp_get_wtime();}
            if(dev){
                #pragma omp for schedule(dynamic,1)
                for(int j=0;j<n*64;j++){
                    int k=(n-1-j/64)*64+(j%64);
                    stopped+=native_check(*b,checks[k],genes[(k%64)/16],caps[k/64],base+k%16);
                }
                #pragma omp single
                verify=omp_get_wtime()-timer;
            }
        }
        assert(std::fwrite(rows.data(),sizeof(Row),rows.size(),stdout)==rows.size());
        if(dev)assert(std::fwrite(t0.data(),sizeof(Row),64,stdout)==64);
    }
    std::fprintf(stderr,R"json({"nice":19,"threads":16,"stack":%lu,"omp_stack":134217728,"pool":%zu,"buffers":%zu,"entry":%zu,"edge":%zu,"row":%zu,"oracle":%zu,"assertions":true,"preflow_seconds":%.9f,"task_seconds":%.9f,"T0_seconds":%.9f,"native_seconds":%.9f,"stopped_native_checks":%d})json",
        (unsigned long)st.rlim_cur,sizeof(Pool),sizeof(Buffers),sizeof(Entry),sizeof(Edge),sizeof(Row),sizeof(Oracle),pre,act,zero,verify,stopped);
}
