// Read-only observers and paired interventions. The kernel never sees trial metadata.
#include "match.hpp"
#include "probes.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <omp.h>
using namespace tide;
enum Treat {Base,Deaf,Permute,Grey,Rotate,Swap,Freeze,Random,Uni,One,NoWire,
            Isolated,NoDiff,RateOff,MonoRef,LightRef,SingleBandRef,LearnRef,ShallowRef,ForceOff,MechanicsOff,FullRef,Rewire,RewireFixed,
            RewireCut,NoForecast,NoStretch,NoBouton,ConstantPins,NoSigned,FixedTissue,FixedPlexus,RewireJunction,PostCalibration};
struct Trial{int seed,mode,players,focus,test,cap,orbit,all;DNA genome[4];};
enum Field{
    R,alive,steps,energy,soft,hard,acid,hurt,motor,rent,slips,cracks,taste,sour,fast,fresh,
    first_hard,first_acid,first_steps,first_taste,first_sour,first_fast,first_cracks,first_hurt,
    peak,terminal_n,links,births,deaths,pruned,cell_ticks,edge_ticks,endpoint_ticks,units,peak_units,
    tracking,tracking_steps,control,age_to_growth,bytes_live,scalars_live,receptor_count,
    muscles_at_peak,edges_at_peak,peak_bands,path_bands,max_hops,fast_slow,post_receptors,
    fast_ticks,slow_ticks,gate_cells,calories,expend,hard_before,late_expend,refused,
    first_e,post_sweet,epoch,epoch_last=epoch+7,alpha,alpha_last=alpha+15,
    broken,crushed,attempts,unloaded,paid,force_sum,stress_max,first_broken,first_attempts,first_paid,
    first_rent,first_motor,first_soft,first_burn,first_peak,first_recycled,burn,recycled,first_hard_work,
    tds,tda,signed_in,signed_out,late_in,late_out,normal_power,contact_steps,braking_steps,first_brakes,first_pressure_steps,
    aligned,aligned_late,aligned_early,aligned_tail,wire_score,crosscredit,first_alive,first_vent,
    seg_e,seg_e_last=seg_e+7,seg_h,seg_h_last=seg_h+7,seg_a,seg_a_last=seg_a+7,seg_b,seg_b_last=seg_b+7,
    toxic_cost,first_toxic_cost,
    generated,injury_while_releasing,releases_queued,pending_force,under_load,spike_load,
    post_early_align,post_tail_align,post_early_active,post_tail_active,post_gross,
    cal_b,cal_h,cal_lo,cal_hi,probe_ticks,probe_norm,probe_frozen,probe_smaller,probe_bigger,
    delay_release,queue_crash,queue_rescue,queue_ticks,released_past,broken_past,
    anchor0,anchor1,stamp,history,head_lo,head_hi,digest_lo,digest_hi,columns
};
struct Report{L x[columns];};
static_assert(sizeof(Trial)==416);
constexpr int FORK=192;
inline void permute(int* p,int n,U r){
    for(int j=0;j<n;j++)p[j]=j;
    for(int j=n-1;j>0;j--)std::swap(p[j],p[roll(r)%(j+1)]);
}
void perturb(Sense& f,int test,U seed,int t){
    if(test==Deaf&&t>=FORK)std::memset(f.x,0,sizeof f.x);
    if(test==Grey||test==Rotate||(test==Swap&&t>=T/2)){
        int pr[6]={1,2,3,4,5,0};
        if(test==Rotate)permute(pr,6,mix(seed+t*109913u));
        for(int j=0;j<8;j++){
            int mean=0,a[6];
            for(int i=0;i<6;i++){a[i]=f.x[i][j];mean+=a[i];}
            for(int i=0;i<6;i++)f.x[i][j]=test==Grey?mean/6:a[pr[i]];
        }
    }
}
V beacon(int t,U seed){
    double a=(mix(seed)%1024)/1024.0+(seed&1?1:-1)*t/(184.+mix(seed+1)%61);
    return {3200+int(2260*cos(6.283185307179586*a)),3200+int(2260*sin(6.283185307179586*a))};
}
int cut_of(int test,int t){
    if((test==NoWire&&t>=FORK)||test==Isolated)return Isolate;
    if(test==NoDiff)return Synchronize;
    if(test==RateOff)return StopRate;
    if((test==PostCalibration&&t>=64)||test==Freeze||test==RewireFixed||(test==RewireCut&&t>=T/2))return Fixed;
    if(test==NoBouton)return NoLearnLoad;
    if(test==NoSigned)return NoSignedEdges;
    if(test==FixedTissue)return StillCortex;
    if(test==FixedPlexus||(test==RewireJunction&&t>=T/2))return FixedRoot;
    return Intact;
}
inline void fingerprint(L* x,const void* bytes,int n){
    auto p=(const unsigned char*)bytes;
    uint64_t h=x[0],j=x[1];
    for(int k=0;k<n;k+=8){
        uint64_t a=0;
        std::memcpy(&a,p+k,std::min(8,n-k));
        h=(h^a)*0x9e3779b185ebca87ULL;
        j=(j+a)*0xc2b2ae3d27d4eb4fULL+(h>>31);
    }
    x[0]=L(h);x[1]=L(j);
}
inline void snapshot(L* x,const Pool& p){
    int adj=p.bonded-p.pruned;
    int roots=peripheral(p)/M;
    constexpr int active_junction=4*sizeof(Crossing)+sizeof(I)*(2+2+2*TAPS+1)+2*sizeof(U);
    x[bytes_live]=sizeof(Pool)-sizeof(p.z)-sizeof(Junction)+active_junction+
        (offsetof(Cell,aff)-sizeof(p.z[0].next))*p.n+sizeof(Edge)*(adj+roots);
    // Count only changing numeric neural state, excluding addresses, bookkeeping, noise generators and scratch.
    x[scalars_live]=(1+3*M+2+1+2)*p.n+13*(adj+roots)+
                      4*(TAPS+2)+2+2+2*TAPS+1+4+4+1+2;
    x[receptor_count]=roots-p.muscular;x[muscles_at_peak]=p.muscular;x[edges_at_peak]=adj;
    int d[CAP]={},queue[CAP],n=0,mask=0,valid=0,maxdist=0;
    for(int j=0;j<p.n;j++){
        auto& c=p.z[j];
        if(c.no){d[j]=1;queue[n++]=j;}
        if(c.na)mask|=1<<(c.aff.src/16);
    }
    for(int j=0;j<n;j++){
        int h=queue[j];auto& c=p.z[h];
        if(c.na)valid|=1<<(c.aff.src/16);
        maxdist=hi(maxdist,d[h]-1);
        for(int k=0;k<c.degree;k++){
            int a=c.in[k].src;
            if(!d[a]){d[a]=d[h]+1;queue[n++]=a;}
        }
    }
    x[peak_bands]=used_sites(mask&63);x[path_bands]=used_sites(valid&63);x[max_hops]=maxdist;
}
inline void record(L* x,const Pool& p,int t,int before){
    x[cell_ticks]+=before;x[epoch+t/96]+=before;
    x[edge_ticks]+=p.bonded-p.pruned;x[endpoint_ticks]+=peripheral(p);
    x[units]+=p.muscular;x[peak_units]=hi(x[peak_units],p.muscular);
    if(p.n>x[peak]){
        x[peak]=p.n;x[age_to_growth]=t+1;
        snapshot(x,p);
    }
    // Binned local half-life over every 32nd live update, with no interpolation.
    if((t&31)==31){
        int fa=0,sl=0;
        for(int i=0;i<p.n;i++){
            int m=0;
            for(auto v:p.z[i].alpha)m+=v;
            if(!m)continue;
            int bin=lo(15,((m+2)/4)/32);
            x[alpha+bin]++; x[gate_cells]++;
            fa+=m>=600;sl+=m<=16;
        }
        x[fast_ticks]+=fa;x[slow_ticks]+=sl;x[fast_slow]+=fa&&sl;
    }
}
void play(const Trial& k,Report* reports){
    Pool p[4];Cable path[4];Scene s{};Patch film[4]{};Probe ref{};Wiring wiring{};
    const int n=k.players,id=k.focus,test=k.test;
    create(s,{k.seed,k.mode,0,0},n);
    for(int j=0;j<n;j++){
        germ(p[j],birthkey(k.seed^0x36579,j));
        wire(path[j],U(k.seed)+U(j)*501u,k.mode);
        int q=j==id?test:Base;
        if((q>=MonoRef&&q<=ShallowRef)||q==FullRef||q==ConstantPins)path[j].eye=path[j].hand=0;
        auto& r=reports[j]; r.x[tds]=path[j].ds;r.x[tda]=path[j].da;
        r.x[signed_in]=path[j].eye;r.x[signed_out]=path[j].hand;
    }
    if(k.orbit){s.count=0;s.nr=0;}
    // A second ring is observer-only. Check the applied impulse against
    // historical emissions even when both external bases have just changed.
    V past[4][4]{};
    int stop=0;V issued[4]{};int prevload[4]={};
    for(int t=0;t<T;t++){
        V u[4]{};int cost[4]{};
        V source{};
        if(k.orbit){source=beacon(t,k.seed);}
        bool moving=false;
        for(int i=0;i<n;i++){
            auto& a=s.a[i];
            if(!a.e)continue;
            moving=true;
            Sense f;
            see(s,i,film[i],f);
            int e=i==id?test:Base;
            if(k.orbit){
                V d=source-a.p;
                int amp=lo(1024,820000000/(500000+norm2(d)));
                for(int j=0;j<6;j++)lobes(f.x[j],d,amp,amp/8);
            }
            int count=p[i].n;
            Motor act{}; auto& line=path[i];U code=U(k.seed)+U(i)*501u;
            if(t==T/2 && (e==Rewire||e==RewireFixed||e==RewireCut||e==RewireJunction))regraft(line,code);
            convey(line,f);f=readout(line);
            if((e>=MonoRef&&e<=ShallowRef)||e==FullRef){
                int kind=e==MonoRef?Mono:e==LightRef?LightOnly:e==SingleBandRef?SingleCone:e==LearnRef?Learn:e==FullRef?int(FullPush):int(Shallow);
                auto drive=instrument(ref,f,a.flow,kind,s.tint[0]);
                act=muscles(drive);
                issued[i]=drive;u[i]=transmit(line,drive);cost[i]=4;
            }else{
                perturb(f,e,k.seed,t);
                if(e==ForceOff||e==MechanicsOff){
                    f.load={};for(int j=0;j<8;j++) f.x[9][j]=0;
                }
                if(e==MechanicsOff){f.flow={};for(int j=0;j<8;j++) f.x[8][j]=0;}
                if(e==NoStretch)f.spindle={};
                if(e==Deaf&&t>=FORK)f.load=f.flow=f.spindle={};
                const Wiring* wire=nullptr;
                if(e==Permute&&t>=FORK){
                    // Affine permutations of 640 scalar inputs. Slope is a unit modulo 640.
                    U state=mix(U(k.seed)+t*67079u);
                    int mul=1+10*(state%64),off=(state>>16)%(K*D);
                    for(int h=0;h<K*D;h++){
                        wiring.ports[h]=channel(f,h,nullptr);wiring.in[h]=(h*mul+off)%(K*D);
                    }
                    for(int h=0;h<4;h++)wiring.out[h]=h;
                    wire=&wiring;
                }
                // Standard mixed shoal with one B, one A (64) and one unicell beside the focal seat.
                int seats[]={k.cap,CAP,64,1};
                int cap=seats[(i+n-id)%n];
                int dc=cut_of(e,t);
                int teach=a.flow+p[i].internal_cost;
                act=tick(p[i],k.genome[i],f,a.flow,a.e,cap,dc,cost[i],wire);
                if(i==id && (e==Base||e==Rewire) && norm2(f.load)>0){
                    // The twin is never stepped. impulse() depends only on these
                    // local potentials, the emitted vector and delayed afferents.
                    Pool twin;
                    auto prepare=[&](){
                        twin.muscular=p[i].muscular;
                        twin.relief=p[i].relief;twin.stress=p[i].stress;
                        twin.last=p[i].last;twin.approach=p[i].approach;
                        twin.flow_ema=p[i].flow_ema;
                    };
                    prepare();int observed=norm(impulse(twin,k.genome[i],f,act,teach,Intact));
                    prepare();int frozen=norm(impulse(twin,k.genome[i],f,act,teach,NoPrediction));
                    auto* obs=reports[i].x;
                    obs[probe_ticks]++;obs[probe_norm]+=observed;obs[probe_frozen]+=frozen;
                    obs[probe_smaller]+=observed<frozen;obs[probe_bigger]+=observed>frozen;
                }
                V raw=contract(p[i],k.genome[i],f,act,teach,e==NoForecast?NoPrediction:dc);
                u[i]=transmit(line,raw);
                if(i==id||k.all){
                    L* r=reports[i].x;
                    V next=transform(raw,line.hand);issued[i]=next;
                    V want=transform(thrust(act),(line.eye&4)?(4|((line.eye&1)<<1)|((line.eye&2)>>1)):line.eye);
                    int d=norm(next)*norm(want);
                    int sc=d?int(1024LL*dot(next,want)/d):0;
                    r[aligned]+=sc;r[aligned_early]+=sc*(t<32);r[aligned_late]+=sc*(t>=384&&t<416);
                    r[aligned_tail]+=sc*(t>=480&&t<608);
                    if(t>=384&&t<400){r[post_early_align]+=sc;r[post_early_active]++;}
                    if(t>=496&&t<624){r[post_tail_align]+=sc;r[post_tail_active]++;}
                    r[crosscredit]+=ab(p[i].root.contact[0][1].efficacy)+ab(p[i].root.contact[1][0].efficacy);
                    r[wire_score]+=ab(p[i].root.contact[0][0].efficacy)+ab(p[i].root.contact[1][1].efficacy);
                    if(norm(f.load)>100){
                        r[contact_steps]++;
                        r[normal_power]+=pos(-dot(thrust(act),f.load))/hi(1,norm(f.load));
                        r[braking_steps]+=norm(next)*4<norm(want)*3;
                    }
                }
            }

            if(i!=id&&!k.all)continue;
            L* x=reports[i].x;
            if((e<MonoRef||e>ShallowRef)&&e!=FullRef)record(x,p[i],t,count);
            if(k.orbit&&t>=FORK){
                V d=source-a.p;
                x[tracking]+=dot(u[i],d)*L(1024)/hi(1,norm(d))/416;
                x[tracking_steps]++;
            }
            past[i][t&3]=issued[i];
            V delayed=past[i][(t+4-line.da)&3];
            if(delayed.x!=u[i].x||delayed.y!=u[i].y)std::abort();
            x[queue_ticks]+=line.da>0;
            x[delay_release]+=norm(issued[i])<=128&&norm(u[i])>128;
            x[control]+=norm(u[i]);x[generated]+=norm(issued[i]);
            if(norm(f.load)>0){
                x[under_load]++;
                x[pending_force]+=norm(u[i]);
                x[spike_load]+=norm(f.load)>prevload[i];
            }
            x[expend]+=cost[i];if(t>=384)x[late_expend]+=cost[i];
            prevload[i]=norm(f.load);
            int v[]={t,a.p.x,a.p.y,a.v.x,a.v.y,a.e,int(act.lane[0]),int(act.lane[1]),int(act.lane[2]),int(act.lane[3]),u[i].x,u[i].y,issued[i].x,issued[i].y,a.load.x,a.load.y,cost[i],p[i].n};
            fingerprint(x+digest_lo,v,sizeof v);
            if(t==FORK-1){x[head_lo]=x[digest_lo];x[head_hi]=x[digest_hi];}
        }
        if(!moving)break;
        int n0=s.a[id].broken,y0=s.a[id].hard;
        advance(s,u,cost);
        auto& obs=s.a[id];L* w=reports[id].x;
        if(obs.broken>n0){
            w[broken_past]+=norm(u[id]);w[queue_crash]+=norm(issued[id]);
            if(norm(issued[id])<=128&&norm(u[id])>128)w[injury_while_releasing]++;
        }
        if(obs.hard>y0){w[released_past]+=norm(u[id]);w[queue_rescue]+=norm(issued[id]);}
        if(obs.hard>y0&&norm(issued[id])>128)w[releases_queued]++;
        if(t==T/2-1){w[anchor0]=w[digest_lo];w[anchor1]=w[digest_hi];}
        stop=t+1;
        if(stop==64||stop<64&&!obs.e){
            w[cal_b]=obs.broken;w[cal_h]=obs.hard;w[cal_lo]=w[digest_lo];w[cal_hi]=w[digest_hi];
        }
        if((stop%96)==0||!s.a[id].e){
            for(int j=0;j<n;j++){
                L* r=reports[j].x;auto& b=s.a[j];int k0=t/96;
                r[seg_e+k0]=b.e;r[seg_h+k0]=b.hard;r[seg_a+k0]=b.acid;r[seg_b+k0]=b.broken;
            }
        }
        if(stop==T/2||(!k.all&&!s.a[id].e&&stop<T/2)){
            for(int i=0;i<n;i++){
                auto& a=s.a[i];L* x=reports[i].x;
                x[first_alive]=a.e>0;x[first_broken]=a.broken;x[first_attempts]=a.attempts;x[first_paid]=a.paid;
                x[first_rent]=a.rent;x[first_motor]=a.motor;x[first_soft]=a.soft;x[first_burn]=a.scald;
                x[first_brakes]=x[braking_steps];x[first_pressure_steps]=x[contact_steps];
                x[first_hard]=a.hard;x[first_acid]=a.acid;x[first_taste]=a.taste;
                x[first_sour]=a.sour;x[first_fast]=a.fast;x[first_cracks]=a.cracks;
                x[first_steps]=a.aliveTicks;x[first_e]=a.e;x[first_hurt]=a.hurt;
            }
        }
        if(!k.all&&!s.a[id].e)break;
    }
    for(int i=0;i<n;i++){
        if(i!=id&&!k.all)continue;
        auto& a=s.a[i];auto& b=p[i];L* x=reports[i].x;
        x[R]=pos(a.e-BIRTH);x[alive]=a.e>0;x[steps]=a.aliveTicks;x[energy]=a.e;
        x[soft]=a.soft;x[hard]=a.hard;x[acid]=a.acid;x[fast]=a.fast;x[fresh]=a.fresh;
        x[hurt]=a.hurt;x[motor]=a.motor;x[rent]=a.rent;x[slips]=a.slips;x[cracks]=a.cracks;
        x[taste]=a.taste;x[sour]=a.sour;x[terminal_n]=b.n;x[links]=b.bonded-b.pruned;
        x[births]=b.divisions;x[deaths]=b.deaths;x[pruned]=b.pruned;x[calories]=s.calories;
        x[post_receptors]=peripheral(b)/M-b.muscular;
        x[late_in]=path[i].eye;x[late_out]=path[i].hand;
        x[paid]=a.paid;x[burn]=a.scald;x[broken]=a.broken;x[crushed]=a.crushed;x[attempts]=a.attempts;
        x[unloaded]=a.unloaded;x[force_sum]=a.force_sum;x[stress_max]=a.stress_max;x[recycled]=b.recycled;
        x[toxic_cost]=a.sour*550+POISON*a.acid+a.scald;
        x[first_toxic_cost]=x[first_sour]*550+POISON*x[first_acid]+x[first_burn];
        x[post_gross]=a.e-x[first_e];
        x[stamp]=k.seed;x[history]=k.mode;
        fingerprint(x+digest_lo,&a,sizeof a);
        fingerprint(x+digest_lo,&b.root,sizeof b.root);
        fingerprint(x+digest_lo,&path[i],sizeof path[i]);
        fingerprint(x+digest_lo,b.z,b.n*sizeof(Cell));
        if(stop<T/2){
            x[first_alive]=a.e>0;x[first_broken]=a.broken;x[first_attempts]=a.attempts;x[first_paid]=a.paid;
                x[first_rent]=a.rent;x[first_motor]=a.motor;x[first_soft]=a.soft;x[first_burn]=a.scald;
                x[first_brakes]=x[braking_steps];x[first_pressure_steps]=x[contact_steps];
                x[first_hard]=a.hard;x[first_acid]=a.acid;x[first_taste]=a.taste;x[first_sour]=a.sour;
            x[first_steps]=a.aliveTicks;x[first_e]=a.e;x[first_fast]=a.fast;x[first_cracks]=a.cracks;x[first_hurt]=a.hurt;
        }
    }
}
extern "C" int size_report(){return sizeof(Report);}
extern "C" int evaluate_trials(const Trial* tasks,Report* out,int count,int threads){
    int actual=0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        actual=omp_get_num_threads();
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<count;i++){
            Report a[4]{};play(tasks[i],a);
            for(int j=0;j<4;j++)out[4*i+j]=a[j];
        }
    }
    return actual;
}
