// Read-only assays. No worlds know the arm, capacity, genome or decisions.
#include "match.hpp"
#include <omp.h>
#include <algorithm>
#include <cstring>
#include <cassert>
using namespace tide;
struct Trial{int seed,mode,players,focus,cut,cap,medium,spare;DNA genome[4];};
enum Field{
    seed,mode,R,energy,alive,steps,uptake,hard,acid,crushed,hurt,motor,rent,contacts,
    early_energy,early_uptake,early_hard,early_acid,early_crushed,
    peak,terminal_n,cell_ticks,hidden_ticks,edge_ticks,terminal_edges,births,deaths,
    receptors,units,hidden,two_plus,reaches,active_path,quiet_edges,trained_edges,hidden_weights,changed_edges,trace_edges,rem_edges,
    peak_edges,bytes_live,scalars_live,first_gain,stable_at,learning,
    decisions,correct,wrong,ties,score,conflicts,anticipate,fallacy,sign_now,
    budget_v,budget_m,check_v,check_m,world_debit,world_intake,
    mean_speed,orientation,eyes,ds,da,peak_force,
    epN,epN_last=epN+7,epE,epE_last=epE+7,epU,epU_last=epU+7,
    epRight,epRight_last=epRight+7,epWrong,epWrong_last=epWrong+7,
    returning,returned_changed,inner_chain,pruned_total,arrival_span,peak_births,peak_cost,first_tissue,
    live_gate,slow7,slow3,slow1,fast150,hidden_active,dynamic_return,body_synth,triggered_return,
    digest_lo,digest_hi,columns
};
struct Report{L x[columns];};
static_assert(sizeof(Trial)==352&&sizeof(Cell)==2048);
inline void mark(L* x,const void* bytes,int n){
    auto p=(const unsigned char*)bytes;uint64_t h=x[digest_lo],j=x[digest_hi];
    for(int i=0;i<n;i+=8){
        uint64_t a=0;std::memcpy(&a,p+i,std::min(8,n-i));
        h=(h^a)*0x9e3779b185ebca87ULL;j=(j+a)*0xc2b2ae3d27d4eb4fULL+(h>>31);
    }
    x[digest_lo]=L(h);x[digest_hi]=L(j);
}
void census(L* x,const Pool& p){
    int edges=p.bonded-p.pruned,roots=peripheral(p)/M;
    x[peak_edges]=edges;x[receptors]=roots-p.muscular;x[units]=p.muscular;
    x[bytes_live]=sizeof(Pool)-sizeof(p.z)+(sizeof(Cell)-sizeof(Edge)*(2+FAN))*p.n+sizeof(Edge)*(edges+roots);
    // Membrane variables and non-address dynamic scalars on live synapses.
    x[scalars_live]=4+23*p.n+16*p.muscular+53*(edges+roots);
}
// Count only weights outside every possible weak founding pattern.
bool natal(const Edge& e,const Cell& c,const Cell& b){
    int amp=0,side=0;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        int d=(4+int(c.quad[i])-int(b.quad[j]))&3;
        int value=int(e.weight[i*4+j])*(d>1?-1:1);
        int& slot=(d&1)?side:amp;
        if(!value||(slot&&value!=slot))return false;
        slot=value;
    }
    return (amp>=12&&amp<=16&&ab(side)<=4)||(c.na&&amp==2&&ab(side)==1);
}
void anatomy(L* x,const Pool& p,int cut){
    x[pruned_total]=p.pruned;
    for(int active=0;active<2;active++){
        int d[CAP]={},queue[CAP],n=0;
        for(int i=0;i<p.n;i++)if(p.z[i].no){d[i]=1;queue[n++]=i;}
        for(int i=0;i<p.n;i++){
            auto& c=p.z[i];
            if(!active)for(int l=0;l<c.degree;l++){
                auto& e=c.in[l];auto& b=p.z[e.src];
                if(!c.na||!b.na){
                    int w=0;for(int v:e.weight)w+=v!=0;
                    int te=0,re=0;
                    for(int v:e.elig)te|=v;
                    for(int v:e.rem)re|=v;
                    bool altered=!natal(e,c,b);
                    x[changed_edges]+=altered;
                    if(!b.na&&w){
                        x[returning]+=!!c.na;
                        x[returned_changed]+=c.na&&altered;
                        x[inner_chain]+=!c.na;
                    }
                    x[trace_edges]+=!!te;x[rem_edges]+=!!re;
                    x[hidden_weights]+=w;x[trained_edges]+=!!w;x[quiet_edges]+=!w;
                }
            }
        }
        for(int j=0;j<n;j++){
            int h=queue[j];auto& c=p.z[h];
            for(int k=0;k<c.degree;k++){
                auto& e=c.in[k];int a=e.src;
                if(active){
                    int w=0;for(int v:e.weight)w+=v!=0;
                    if(!w||cut==Isolate||(cut==Silent&&!p.z[a].na))continue;
                }
                if(!d[a]){d[a]=d[h]+1;queue[n++]=a;}
            }
        }
        for(int i=0;i<p.n;i++)if(!p.z[i].na&&!p.z[i].no){
            if(!active){x[hidden]++;x[two_plus]+=d[i]>=3;x[reaches]+=d[i]>0;}
            else x[active_path]+=d[i]>0;
        }
    }
}
struct Future{
    V origin;
    int axis,current,later;
    void start(const Lagoon& s,int id,int t){
        Lagoon clone=s;
        origin=s.a[id].p;
        int j=boxof(origin);axis=-1;
        for(int k=0;k<2;k++){
            int z=((t/64)+k)&1;
            if(pore(s,j,z)&&pore(s,j,z+2)){axis=z;break;}
        }
        if(axis<0)return;
        int m=delta(axis);
        current=s.b[j+m].c-s.b[j-m].c;
        clone.n=0;
        for(int k=0;k<48;k++)tide_step(clone);
        later=clone.b[j+m].c-clone.b[j-m].c;
    }
    void end(L* x,const Animal& a,int t){
        if(axis<0||!a.e)return;
        int dx=dot(a.p-origin,cardinal(axis))/256;
        int sign=(dx>0)-(dx<0),v=sign*((later>0)-(later<0));
        x[decisions]++;x[correct]+=v>0;x[wrong]+=v<0;
        x[epRight+t/96]+=v>0;x[epWrong+t/96]+=v<0;
        x[sign_now]+=sign*((current>0)-(current<0));
        if(L(current)*later<0){x[conflicts]++;x[anticipate]+=v>0;x[fallacy]+=v<0;}
    }
};
inline void init(Scene& s,Spec k,int n){create(s,k,n);}
inline void init(Lagoon& s,Spec k,int n){flood(s,k,n);}
template<class BasinType,bool tidal>void play(const Trial& k,Report& report,Pool* p){
    int n=k.players,id=k.focus;
    BasinType s{};init(s,{k.seed,k.mode,k.seed^0x54dbdc4,k.cap,1},n);
    auto& body=s.a[id];auto& b=p[id];auto x=report.x;
    Transit pipe[4]{};Patch patches[4]={};
    for(int j=0;j<n;j++)germ(p[j],birthkey(k.seed^0x54dbdc4,j));
    int initial=BIRTH,streak=0,mid=BIRTH;
    Future pred{};
    int old_count=0,old_bill=0,begin_cycle=0;
    int ring[16]={},synthesis[16]={};
    if constexpr(tidal)for(auto& node:s.b){x[budget_v]+=node.water;x[budget_m]+=node.mass;}
    for(int t=0;t<T;t++){
        int bill[4]={};V u[4]={};
        if constexpr(tidal)if(t&&t%64==0&&body.e)pred.start(s,id,t);
        if(body.e){
            x[cell_ticks]+=b.n;x[epN+t/96]+=b.n;
            x[hidden_ticks]+=b.n-peripheral(b)/M+b.muscular;x[edge_ticks]+=b.bonded-b.pruned;
        }
        for(int j=0;j<n;j++){
            auto& a=s.a[j];if(!a.e)continue;
            Sense f;see(s,j,patches[j],f);
            auto m=tick(p[j],k.genome[j],afferent(pipe[j],f,a,t),a.flow,a.e,k.cap,j==id?k.cut:int(Intact),bill[j]);
            V drive=thrust(m);
            if(id==j)x[peak_force]=hi(x[peak_force],norm(drive));
            u[j]=efferent(pipe[j],drive,a,t);
        }
        if(body.e){
            int births=b.divisions-old_count;
            x[body_synth]+=births*SPLIT;
            if(births&&!begin_cycle)begin_cycle=t+1;
            if(births)x[arrival_span]=t+2-begin_cycle;
            old_count=b.divisions;
            int cost=body.rent+bill[id]-old_bill;
            old_bill=body.rent+bill[id];
            int z=t%16;
            ring[z]=births;synthesis[z]=cost;
            int recent=0,recent_cost=0;
            for(int k=0;k<16;k++){recent+=ring[k];recent_cost+=synthesis[k];}
            x[peak_births]=hi(x[peak_births],recent);
            x[peak_cost]=hi(x[peak_cost],recent_cost);
            if(t<96)x[first_tissue]+=cost;
            if((t&15)==15){
                for(int h=0;h<b.n;h++){
                    auto& c=b.z[h];
                    if(!c.na&&!c.no){
                        int moving=0;
                        for(int k=0;k<M;k++){
                            int speed=c.alpha[k];
                            x[live_gate]++;x[slow7]+=speed<=7;x[slow3]+=speed<=3;
                            x[slow1]+=speed<=1;x[fast150]+=speed>=150;
                            moving|=c.ac[k];
                        }
                        x[hidden_active]+=!!moving;
                    }else for(int l=0;l<c.degree;l++){
                        auto& d=b.z[c.in[l].src];if(d.na||d.no)continue;
                        int hot=0;
                        for(int k=0;k<M;k++){
                            int soma=0;
                            for(int r=0;r<M;r++)soma+=int(d.s[r])*c.in[l].weight[k*M+r];
                            hot|=soma/256;
                        }
                        x[dynamic_return]++;
                        x[triggered_return]+=hot&&k.cut!=Isolate&&k.cut!=Silent;
                    }
                }
            }
        }
        if(b.n>x[peak]){x[peak]=b.n;census(x,b);}
        advance(s,u,bill);
        if constexpr(tidal){
            if(t>=64&&t%64==15)pred.end(x,body,t);
        }
        if(!x[first_gain]&&body.e>BIRTH)x[first_gain]=t+1;
        if((t+1)%32==0){
            streak=body.e>initial?streak+1:0;initial=body.e;
            if(!x[stable_at]&&streak>=3){x[stable_at]=t+1;x[learning]=T-t;}
        }
        if(body.e)x[mean_speed]+=norm(body.v);
        if(t==T/2-1){
            x[early_energy]=body.e;x[early_uptake]=body.soft;x[early_hard]=body.hard;
            x[early_acid]=body.acid;x[early_crushed]=body.crushed;
        }
        if((t+1)%96==0){
            x[epE+t/96]=body.e-mid;mid=body.e;
            x[epU+t/96]=body.soft;
        }
        mark(x,u,n*sizeof(V));mark(x,s.a,n*sizeof(Animal));
        if constexpr(tidal)mark(x,s.b,sizeof s.b);
    }
    for(int t=7;t>0;t--)x[epU+t]-=x[epU+t-1];
    x[score]=x[correct]-x[wrong];x[ties]=11-x[correct]-x[wrong];
    x[seed]=k.seed;x[mode]=k.mode;x[R]=pos(body.e-BIRTH);x[energy]=body.e;
    x[alive]=body.e>0;x[steps]=body.aliveTicks;x[Field::uptake]=body.soft;x[hard]=body.hard;x[acid]=body.acid;
    x[crushed]=body.crushed;x[hurt]=body.hurt;x[motor]=body.motor;x[rent]=body.rent;x[Field::contacts]=body.contacts;
    x[terminal_n]=b.n;x[births]=b.divisions;x[deaths]=b.deaths;x[terminal_edges]=b.bonded-b.pruned;
    x[orientation]=body.limb;x[eyes]=body.eye;x[ds]=body.ds;x[da]=body.da;
    if constexpr(tidal){
        x[check_v]=x[budget_v]+s.boundaryV;x[check_m]=x[budget_m]+s.boundaryM-s.extracted;
        for(auto& node:s.b){x[check_v]-=node.water;x[check_m]-=node.mass;}
        x[world_debit]=s.extracted;for(int i=0;i<n;i++)x[world_intake]+=s.a[i].soft;
    }
    anatomy(x,b,k.cut);
    for(int j=0;j<n;j++){
        mark(x,&pipe[j],sizeof(Transit));
        mark(x,&p[j].copy,sizeof(Pool)-sizeof p[j].z);
        mark(x,p[j].z,p[j].n*sizeof(Cell));
    }
}
extern "C" int size_report(){return sizeof(Report);}
extern "C" int evaluate_trials(const Trial* tasks,Report* out,int count,int threads){
    int actual=0;
    #pragma omp parallel num_threads(threads)
    {
        static thread_local Pool p[4];
        #pragma omp single
        actual=omp_get_num_threads();
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<count;i++){
            auto& k=tasks[i];Report a{};
            if(k.medium)play<Lagoon,true>(k,a,p);
            else play<Scene,false>(k,a,p);
            out[i]=a;
        }
    }
    return actual;
}
// No actuators, no neural rent. Counterfactual passive drifting in the
// ordinary (non-instrumented) solo habitat with identical birth and tides.
extern "C" void drifting(int first,int n,int env,int* out){
    #pragma omp parallel for num_threads(16)
    for(int i=0;i<n;i++){
        int seed0=first+i;Lagoon s{};
        flood(s,{seed0,env,seed0^0x54dbdc4,1,1},1);
        V u{};int rent0=0;
        for(int t=0;t<T;t++)advance(s,&u,&rent0);
        out[2*i]=pos(s.a[0].e-BIRTH);out[2*i+1]=s.a[0].soft;
    }
}
