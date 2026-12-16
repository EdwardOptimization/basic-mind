// Read-only observers and paired interventions. The kernel never sees trial metadata.
#include "match.hpp"
#include "probes.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <omp.h>
using namespace tide;
enum Treat {Base,Deaf,Permute,Grey,Rotate,PairBlend,Freeze,Random,Uni,One,NoWire,
            Isolated,NoDiff,RateOff,BlockLater,BlockBirth,NoTouch,NoKinematic,MonoRef,LightRef,SingleBandRef,LearnRef,ShallowRef,ConstantPress,RewardOff,MaxPushRef};
struct Trial{int seed,mode,players,focus,test,cap,orbit,all;DNA genome[4];};
enum Field{
    R,alive,steps,energy,soft,hard,acid,hurt,motor,rent,slips,cracks,taste,sour,fast,fresh,
    first_hard,first_acid,first_steps,first_taste,first_sour,first_fast,first_cracks,first_hurt,
    crushed,breached,first_crushed,first_breach,contact_ticks,encounters,first_enc,stable_at,stable_tick,stable,internal,two_plus,naive_hidden,high_periph,touch_flux,axis,visual,delay_s,delay_a,mass,drag,core_impulse,post_dev,hidden_ticks,delta_updates,first_profit,peak,terminal_n,links,births,deaths,pruned,cell_ticks,edge_ticks,endpoint_ticks,units,peak_units,
    tracking,tracking_steps,control,age_to_growth,bytes_live,scalars_live,receptor_count,
    muscles_at_peak,edges_at_peak,peak_bands,path_bands,max_hops,fast_slow,post_receptors,
    fast_ticks,slow_ticks,gate_cells,calories,expend,hard_before,late_expend,refused,
    first_e,post_sweet,cal0,cal1,cal2,cal3,n0,n1,n2,n3,epoch,epoch_last=epoch+7,alpha,alpha_last=alpha+15,
    stamp,history,head_lo,head_hi,digest_lo,digest_hi,columns
};
struct Report{L x[columns];};
static_assert(sizeof(Trial)==352);
constexpr int FORK=192;
inline void permute(int* p,int n,U r){
    for(int j=0;j<n;j++)p[j]=j;
    for(int j=n-1;j>0;j--)std::swap(p[j],p[roll(r)%(j+1)]);
}
void perturb(Sense& f,int test,U seed,int t){
    if(test==Deaf&&t>=FORK)std::memset(f.x,0,sizeof f.x);
    if((test==NoTouch||test==NoKinematic)&&t>=FORK){
        std::memset(f.x[9],0,sizeof f.x[9]);
        if(test==NoKinematic)std::memset(f.x[8],0,sizeof f.x[8]);
    }
    if(test==Grey||test==Rotate||test==PairBlend){
        int pr[6]={1,2,3,4,5,0};
        if(test==Rotate)permute(pr,6,mix(seed+t*109913u));
        for(int j=0;j<8;j++){
            int mean=0,a[6];
            for(int i=0;i<6;i++){a[i]=f.x[i][j];mean+=a[i];}
            for(int i=0;i<6;i++)f.x[i][j]=test==Grey?mean/6:(test==PairBlend?(a[i]+a[i^1])/2:a[pr[i]]);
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
    if(test==Freeze)return Fixed;
    if(test==RewardOff)return NoValue;
    if((test==BlockLater&&t>=FORK)||test==BlockBirth)return NoAssoc;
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
    x[bytes_live]=sizeof(Pool)-sizeof(p.z)+(sizeof(Cell)-sizeof(Edge)*(2+FAN))*p.n+sizeof(Edge)*(adj+roots);
    // Delta-state lower bound excludes wiring, slot IDs, noise, counts, RNG and bills.
    x[scalars_live]=4+18*p.n+(5+48*UNTIED)*(adj+roots)+UNTIED*(p.n*4+16*p.muscular);
    x[receptor_count]=roots-p.muscular;x[muscles_at_peak]=p.muscular;x[edges_at_peak]=adj;
    int d[CAP]={},queue[CAP],n=0,mask=0,valid=0,maxdist=0,hidden=0;
    for(int j=0;j<p.n;j++){
        auto& c=p.z[j];
        if(!c.no&&!c.na)hidden++;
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
    x[internal]=hidden;x[two_plus]=0;x[naive_hidden]=0;
    for(int i=0;i<p.n;i++)if(!p.z[i].no&&!p.z[i].na){x[two_plus]+=d[i]>=3;x[naive_hidden]+=!d[i];}
    x[peak_bands]=used_sites(mask&63);x[path_bands]=used_sites(valid&63);x[max_hops]=maxdist;
}
inline void record(L* x,const Pool& p,int t,int before){
    x[cell_ticks]+=before;x[epoch+t/96]+=before;
    x[high_periph]=hi(x[high_periph],peripheral(p)/4-p.muscular);
    x[hidden_ticks]+=p.n-peripheral(p)/4+p.muscular;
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
    // Storage does not carry state between births. germ() initializes the only
    // live cell. divide_cell() overwrites each recruited slot before it is read.
    static thread_local Pool p[4];
    Transit queue[4]{};Scene s{};Patch film[4]{};Probe ref{};Wiring wiring{};
    const int n=k.players,id=k.focus,test=k.test;
    create(s,{k.seed,k.mode,k.seed^0x36579,k.cap,1},n);
    auto &body=s.a[id];L* focus=reports[id].x;
    focus[axis]=body.limb;focus[visual]=body.eye;focus[delay_s]=body.ds;focus[delay_a]=body.da;
    focus[mass]=body.mass;focus[drag]=body.drag;
    int busy=0,hist[6]={},counted=0,first=0,active=-1,prev=-1,found=0;
    for(int j=0;j<n;j++)germ(p[j],birthkey(k.seed^0x36579,j));
    if(k.orbit){s.count=0;s.nr=0;}
    int stop=0;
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
            afferent(queue[i],f,a,t);
            int count=p[i].n;
            Motor act{};
            if((e>=MonoRef&&e<=ShallowRef)||e==MaxPushRef){
                int kind= e==MonoRef?Mono:e==LightRef?LightOnly:e==SingleBandRef?SingleCone:e==LearnRef?Learn:e==MaxPushRef?Push:Shallow;
                act=ref.act(f,a.flow,kind,s.tint[0],16);cost[i]=4;
            }else{
                perturb(f,e,k.seed,t);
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
                int cap=i==id?k.cap:CAP_EVO;
                act=tick(p[i],k.genome[i],f,a.flow,a.e,cap,cut_of(e,t),cost[i],wire);
            }
            V out=thrust(act);
            if(e==ConstantPress)out=limit(scale(out,416,hi(1,norm(out))),416);
            u[i]=efferent(queue[i],out,a,t);
            if(i!=id&&!k.all)continue;
            L* x=reports[i].x;
            if(e<MonoRef||e==ConstantPress||e==RewardOff)record(x,p[i],t,count);
            if(k.orbit&&t>=FORK){
                V d=source-a.p;
                x[tracking]+=dot(u[i],d)*L(1024)/hi(1,norm(d))/416;
                x[tracking_steps]++;
            }
#if UNTIED
            // Read-only alignment witness. Push two virtual unit axes through the
            // plate weights in their anatomical frame. The organism never sees angles.
            if(i==id&&(e<MonoRef||e==ConstantPress||e==RewardOff)){
                int period=(t>=32)+(t>=64)+(t>=192);
                for(int l=0;l<count&&l<p[i].n;l++)if(p[i].z[l].no){
                    const auto& cell=p[i].z[l];
                    for(int m=0;m<2;m++){
                        V observed=rotate(cardinal(m),a.eye);int y[4]={};
                        for(int j=0;j<4;j++)for(int h=0;h<4;h++)
                            y[j]+=dot(cardinal(cell.quad[h]),observed)/256*cell.out.weight[4*j+h]/256;
                        V mapped=rotate({y[0]-y[2],y[1]-y[3]},a.limb);
                        int r=hi(1,norm(mapped));
                        x[cal0+period]+=L(dot(mapped,cardinal(m)))*4/r;
                        x[n0+period]++;
                    }
                }
            }
#endif
            x[control]+=norm(u[i]);
            x[expend]+=cost[i];if(t>=384)x[late_expend]+=cost[i];
            int v[]={t,a.p.x,a.p.y,a.v.x,a.v.y,a.e,int(act.lane[0]),int(act.lane[1]),int(act.lane[2]),int(act.lane[3]),cost[i],p[i].n};
            fingerprint(x+digest_lo,v,sizeof v);
            if(t==FORK-1){x[head_lo]=x[digest_lo];x[head_hi]=x[digest_hi];}
        }
        if(!moving)break;
        int touches=body.contacts,awards=body.hard,bad=body.acid+body.crushed;
        advance(s,u,cost);
        // A contact interaction starts after a gap or a change of object.
        if(body.contacts!=touches){
            int target=body.last_id;
            if(!busy||prev!=target){
                
                active=counted++%6;hist[active]=0;prev=target;
                focus[encounters]++;if(t<T/2)focus[first_enc]++;
            }
            busy=1;
            hist[active]+=(body.hard-awards)-2*(body.acid+body.crushed-bad);
            if(body.acid+body.crushed>bad)hist[active]=-20;
            if(hist[active]>0&&counted>=6&&!found){
                int ok=0;
                for(int k=0;k<6;k++)ok+=hist[k];
                if(ok>=2){
                    focus[stable_at]=counted;focus[stable_tick]=t+1;found=1;
                }
            }
        }else busy=0;
        if(!first&&body.e>BIRTH){focus[first_profit]=t+1;first=1;}
        stop=t+1;
        if(stop==T/2||(!k.all&&!s.a[id].e&&stop<T/2)){
            for(int i=0;i<n;i++){
                auto& a=s.a[i];L* x=reports[i].x;
                x[first_crushed]=a.crushed;x[first_breach]=a.breach;x[first_hard]=a.hard;x[first_acid]=a.acid;x[first_taste]=a.taste;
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
        x[crushed]=a.crushed;x[breached]=a.breach;x[contact_ticks]=a.contacts;
        x[stable]=found;x[core_impulse]=a.core_J;x[touch_flux]=a.acid_touch;
        x[post_dev]=a.shell_touch;
#if UNTIED
        for(int j=0;j<b.n;j++){
            auto& c=b.z[j];
            for(int k=-2;k<c.degree;k++){
                if((k==-2&&!c.na)||(k==-1&&!c.no))continue;
                auto &e=k==-2?c.aff:k==-1?c.out:c.in[k];
                if(k==-1)for(int v:e.weight)x[delta_updates]+=v!=0;
            }
        }
#endif
        x[soft]=a.soft;x[hard]=a.hard;x[acid]=a.acid;x[fast]=a.fast;x[fresh]=a.fresh;
        x[hurt]=a.hurt;x[motor]=a.motor;x[rent]=a.rent;x[slips]=a.slips;x[cracks]=a.cracks;
        x[taste]=a.taste;x[sour]=a.sour;x[terminal_n]=b.n;x[links]=b.bonded-b.pruned;
        x[births]=b.divisions;x[deaths]=b.deaths;x[pruned]=b.pruned;x[calories]=s.calories;
        x[post_receptors]=peripheral(b)/M-b.muscular;
        x[stamp]=k.seed;x[history]=k.mode;
        fingerprint(x+digest_lo,&a,sizeof a);
        fingerprint(x+digest_lo,&queue[i],sizeof(Transit));
        fingerprint(x+digest_lo,&b.copy,sizeof(Pool)-sizeof b.z);
        fingerprint(x+digest_lo,b.z,b.n*sizeof(Cell));
        if(stop<T/2){
            x[first_crushed]=a.crushed;x[first_breach]=a.breach;x[first_hard]=a.hard;x[first_acid]=a.acid;x[first_taste]=a.taste;x[first_sour]=a.sour;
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
