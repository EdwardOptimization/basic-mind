// Evaluator only. No environment type crosses tick(). Clocks are for observers,
// specified interventions, and the position of a moving physical source.
#include "match.hpp"
#include <openssl/sha.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstdio>
#include <cassert>
#include <omp.h>
using namespace tide;
constexpr int FORK=T/4, POINTS=17;
enum Treat {B, Deaf, Scramble, One, Uni, NoWire, NoDiff, Off, Random,
            LocalOff, Relabel, Miswire, Polarity, NoLight, NoChem, Spectrum,
            Mirror, NetOff, ColdAfferent, MisOff, PolOff, NoVisionOrChem, OnlyChem};
struct Trial {int seed,mode,n,focus,test,cap,orbit; DNA genome[4];};
enum Metrics {
    R,alive,steps,energy,soft,hard,acid,hurt,motor,rent,cracks,burst,
    births,deaths,formed,lost,count,links,peak,peak_edges,
    first_soft,first_hard,first_acid,first_cracks,first_burst,first_hurt,
    first_steps,first_contacts,all_contacts,hard_encounters,first_encounters,
    charge,spent_actions,travel,cell_ticks,wire_ticks,enabled,divide_mass,
    tracking,right,left,nright,nleft,ntrack,command_cross,mirror_count,aligned,
    alpha_sum,readout_entropy_q20,body_bytes,scalar_count,
    tint,hotwire,actuated,drive_change,last_w0,last_w1,last_w2,
    first_meal_tick,terminal_cells,last_link_count,early_spectral_response,late_spectral_response,early_views,late_views,CostColumns
};
struct Report {
    L x[CostColumns];
    int timeline[POINTS][6]; // active, cell count, edge count, energy, genotype-independent activity, stock
    int rates[256], mature[256], cells[256];
    unsigned char prefix[32],final[32];
};
struct Micro {
    int x,y,vx,vy,ux,uy,e,n,edges,soft,hard,acid,total,source_x,source_y;
    int objects[FOODS][4],others[4][2],stones[ROCKS][3];
    int state[CAP][3],arcs[CAP][FAN];
    int fields[D][K],act[K];
};
void permute(int *p,int count,U key){
    for(int j=0;j<count;j++)p[j]=j;
    for(int j=count-1;j>0;j--)std::swap(p[j],p[roll(key)%(j+1)]);
}
void perturb(Sense& s,int test,U seed,int t){
    if(test==Deaf && t>=FORK){s=Sense{};return;}
    if((test==Scramble&&t>=FORK)||test==Relabel||test==Miswire||test==MisOff){
        U base=test==Scramble?mix(seed+U(t)*99017):seed;
        int lane[K],bundle[D];permute(bundle,D,mix(base));permute(lane,K,mix(base^23417));
        Sense a=s;
        for(int d=0;d<D;d++)for(int k=0;k<K;k++)
            s.x[bundle[d]][lane[k]]=a.x[d][k];
    }
    if(test==Polarity||test==PolOff){
        for(int d=0;d<D;d++)if(mix(seed^U(d)*8963)&1)for(auto &x:s.x[d])x=-x;
    }
    if(test==NoLight || test==NoVisionOrChem)for(int d=0;d<3;d++)for(I& x:s.x[d])x=0;
    if(test==NoChem || test==NoVisionOrChem)for(int d=3;d<5;d++)for(I& x:s.x[d])x=0;
    if(test==OnlyChem)for(int d=0;d<D;d++)if(d<3||d>4)for(auto &x:s.x[d])x=0;
    if(test==Mirror || (test==Spectrum&&t>=T/2)){
        for(int j=0;j<K;j++){
            I tmp=s.x[0][j];s.x[0][j]=s.x[1][j];s.x[1][j]=s.x[2][j];s.x[2][j]=tmp;
        }
    }
}
void remap(Motor& u,int test,U seed){
    if(test==Relabel){
        int lane[K];permute(lane,K,mix(seed^23417));
        Motor q=u;for(int j=0;j<K;j++)u.lane[j]=q.lane[lane[j]];
    }
}
int cut_of(int x){
    if(x==One||x==Uni)return Single;
    if(x==NoWire)return Isolate;
    if(x==NoDiff)return Synchronize;
    if(x==Off||x==PolOff||x==MisOff)return Fixed;
    if(x==LocalOff)return NoMod;
    return Intact;
}
inline int sz(int n,int edges){return 40+n*(int(sizeof(Cell))-FAN*14)+edges*14;}
double entropy(const Pool& p,const DNA& g,int de,int cut){
    double vol[CAP]={},total=0,H=0;
    for(int i=0;i<p.n;i++){
        int v[K]={},m[K]={};Edge e=p.z[i].out;
        send(e,g.x,p.z[i].s,p.copy.lane,p.copy.lane,bound(de/4,1024),p.z[i].dend,cut,v,m);
        for(int j=0;j<K;j++)vol[i]+=ab((v[j]*(128+g.x[77])+m[j]*g.x[78])/8192);
        total+=vol[i];
    }
    for(int i=0;i<p.n;i++)if(vol[i]>0){double a=vol[i]/total;H-=a*log2(a);}
    return H;
}
void micro(Micro& m,const Scene& s,const Pool& p,const V* u,int focus,V source,const Sense& f){
    const Animal& a=s.a[focus];
    m.x=a.p.x;m.y=a.p.y;m.vx=a.v.x;m.vy=a.v.y;
    m.ux=u[focus].x;m.uy=u[focus].y;m.e=a.e;m.n=p.n;m.edges=p.bonded-p.pruned;
    m.soft=a.soft;m.hard=a.hard;m.acid=a.acid;m.total=s.count;
    m.source_x=source.x;m.source_y=source.y;
    for(int i=0;i<s.count;i++){
        const Matter& q=s.m[i];int *e=m.objects[i];e[0]=q.p.x;e[1]=q.p.y;
        e[2]=q.rest?-1:q.kind;e[3]=q.wear;
    }
    for(int i=0;i<s.n;i++)if(i!=focus && s.a[i].e){
        m.others[i][0]=s.a[i].p.x;m.others[i][1]=s.a[i].p.y;
    }
    for(int i=0;i<s.nr;i++){
        auto& q=s.obs[i];m.stones[i][0]=q.p.x;m.stones[i][1]=q.p.y;m.stones[i][2]=q.r;
    }
    for(int i=0;i<p.n;i++){
        const Cell& c=p.z[i];
        int rate=0;for(int j=0;j<K;j++)rate+=c.alpha[j];
        m.state[i][0]=c.activity;m.state[i][1]=rate;m.state[i][2]=c.dend;
        for(int j=0;j<c.degree;j++)m.arcs[i][j]=c.src[j]+1;
    }
    for(int j=0;j<K;j++){
        m.act[j]=p.copy.lane[j];
        for(int d=0;d<D;d++)m.fields[d][j]=f.x[d][j];
    }
}
// The emitter is above the surface. It neither feeds nor collides. Constant
// angular speed is independent of any action, and visibility obeys the same law.
V beacon(int t,U seed){
    double a=(mix(seed)%1024)/1024.0+(seed&1?1:-1)*t/(184.+mix(seed+1)%61);
    return {3200+int(2260*cos(6.283185307179586*a)),3200+int(2260*sin(6.283185307179586*a))};
}
void shoot(const Trial& job,Report& rep,Micro* frames){
    constexpr int bands=T/(POINTS-1);
    int r=job.focus,test=job.test,cut=cut_of(test);
    U key=mix(U(job.seed)^0x8e4932aaU),wire=mix(key+11);
    Scene s{};create(s,{job.seed,job.mode,0,0},job.n);
    if(job.orbit){s.count=0;s.nr=0;}
    Pool p[4]{};Patch film[4]{};
    for(int j=0;j<s.n;j++)germ(p[j],birthkey(key,j));
    Animal& a=s.a[r];Pool& h=p[r];L* x=rep.x;
    x[tint]=s.tint[0];x[hotwire]=s.tint[1];x[peak]=1;
    auto view=[&](int i){
        int *k=rep.timeline[i];int ok=a.e>0;
        k[0]=ok;k[1]=h.n*ok;k[2]=(h.bonded-h.pruned)*ok;k[3]=a.e;k[4]=a.soft;k[5]=a.hard;
    };
    view(0);
    SHA256_CTX hash;SHA256_Init(&hash);
    V prior{};int in_contact=0;
    for(int t=0;t<T;t++){
        int pay[4]={}; V u[4]={};V source=job.orbit?beacon(t,key):V{};
        Sense sensed{};V pos0=a.p;
        int prev=a.cracks,old=a.e;
        for(int i=0;i<s.n;i++)if(s.a[i].e){
            Animal& b=s.a[i];
            Sense f;Patch oldfilm=film[i];
            if(job.orbit){s.m[0]={source,0,SOFT,0,0};s.count=1;}
            see(s,i,film[i],f);
            if(job.orbit)s.count=0;
            if(i==r){
                perturb(f,test,wire,t);sensed=f;
                if(test==ColdAfferent&&t==T/2){
                    // Erase learned input couplings only. All other state persists.
                    for(int j=0;j<h.n;j++)for(auto& z:h.z[j].aff)z=Edge{};
                }
                x[cell_ticks]+=h.n;x[wire_ticks]+=h.bonded-h.pruned;
                int sig=bound(b.flow/4,1024);
                for(int j=0;j<h.n;j++){
                    int q=pos(activity_gate(job.genome[i].x,48,h.z[j],sig));
                    x[enabled]+=q>0;x[divide_mass]+=q;
                }
                if(job.orbit && t>=FORK && t%4==0 && test==B){
                    // Snapshot test. Reflect the physical source about the current body.
                    // The counterfactual sampler is local and does not advance the arena.
                    V diff=limit(source-b.p,lo(900,lo(lo(b.p.x,BOX-b.p.x),lo(b.p.y,BOX-b.p.y))));
                    V alternatives[2];
                    for(int k=0;k<2;k++){
                        Sense qf;Patch qpatch=oldfilm;Pool copy=h;int cost=0;
                        s.count=1;s.m[0].p=k?b.p-diff:b.p+diff;
                        see(s,i,qpatch,qf);s.count=0;
                        alternatives[k]=thrust(tick(copy,job.genome[i],qf,b.flow,b.e,job.cap,cut,cost));
                    }
                    s.m[0].p=source;
                    x[command_cross]+=dot(alternatives[0]-alternatives[1],diff)/hi(1,norm(diff));
                    x[mirror_count]++;
                }
            }
            V substituted{}, field{};
            if(i==r && (test==B || test==Off) && !job.orbit && t%4==0){
                // A diagnostic copy. Neither the identity of the material nor any
                // observer state is available to the actual controller.
                Sense ff=f;
                for(int k=0;k<K;k++){
                    I &bright=ff.x[s.tint[SHELL]][k],&other=ff.x[s.tint[ACID]][k];
                    field=field+scale(unit(k),bright-other,256);
                    std::swap(bright,other);
                }
                if(norm2(field)>0){
                    Pool copy=h;int bill;
                    substituted=thrust(tick(copy,job.genome[i],ff,b.flow,b.e,job.cap,cut,bill));
                }
            }
            Motor v=tick(p[i],job.genome[i],f,(i==r&&test==NetOff)?0:b.flow,b.e,
                i==r?job.cap:CAP,i==r?cut:Intact,pay[i]);
            if(i==r)remap(v,test,wire);
            u[i]=thrust(v);
            if(norm2(field)>0){
                x[early_spectral_response+(t>=T/2)]+=dot(u[i]-substituted,field)/hi(1,norm(field));
                x[early_views+(t>=T/2)]++;
            }
        }
        if(old){
            x[actuated]+=norm(u[r]);x[drive_change]+=norm(u[r]-prior);prior=u[r];
            if(t>=FORK&&job.orbit){
                V d=source-a.p;int v=dot(d,u[r])/hi(1,norm(d));
                x[tracking]+=v;x[aligned]+=v>0;
                x[right]+=d.x>=0?u[r].x:0;x[left]+=d.x<0?-u[r].x:0;
                x[nright]+=d.x>=0;x[nleft]+=d.x<0;x[ntrack]++;
            }
        }
        advance(s,u,pay);
        if(old){
            x[travel]+=norm(a.p-pos0);x[spent_actions]+=norm2(u[r])>0;
            int hit=(a.cracks>prev);x[all_contacts]+=hit;
            x[hard_encounters]+=hit&&!in_contact;in_contact=hit;
            if(!x[first_meal_tick]&&(a.soft||a.hard))x[first_meal_tick]=t+1;
            x[peak]=std::max(x[peak],L(h.n));x[peak_edges]=std::max(x[peak_edges],L(h.bonded-h.pruned));
            for(int j=0;j<h.n;j++){
                int mean=0;
                for(int k=0;k<K;k++){
                    int w=h.z[j].alpha[k];rep.rates[w]++;x[alpha_sum]+=w;mean+=w;
                    if(t>=T*3/4)rep.mature[w]++;
                }
                if(t>=T*3/4)rep.cells[mean/K]++;
            }
        }
        if((t+1)%bands==0)view((t+1)/bands);
        if(t+1==T/2){
            x[first_soft]=a.soft;x[first_hard]=a.hard;x[first_acid]=a.acid;x[first_cracks]=a.cracks;
            x[first_burst]=a.failed;x[first_hurt]=a.hurt;x[first_steps]=a.aliveTicks;
            x[first_contacts]=x[all_contacts];x[first_encounters]=x[hard_encounters];
        }
        if(frames)micro(frames[t],s,h,u,r,source,sensed);
        SHA256_Update(&hash,&s,sizeof(s));SHA256_Update(&hash,u,sizeof(u));
        SHA256_Update(&hash,film,sizeof(film));SHA256_Update(&hash,&sensed,sizeof(sensed));
        for(int j=0;j<s.n;j++)SHA256_Update(&hash,&p[j],sizeof(Pool));
        if(t+1==FORK){SHA256_CTX tmp=hash;SHA256_Final(rep.prefix,&tmp);}
    }
    SHA256_Final(rep.final,&hash);
    x[R]=pos(a.e-BIRTH);x[alive]=a.e>0;x[steps]=a.aliveTicks;x[energy]=a.e;
    x[soft]=a.soft;x[hard]=a.hard;x[acid]=a.acid;x[hurt]=a.hurt;x[motor]=a.motor;x[rent]=a.rent;
    x[cracks]=a.cracks;x[burst]=a.failed;
    x[births]=h.divisions;x[deaths]=h.deaths;x[formed]=h.bonded;x[lost]=h.pruned;
    x[count]=h.n;x[links]=h.bonded-h.pruned;x[charge]=a.rent-11*x[cell_ticks]-x[wire_ticks];
    x[readout_entropy_q20]=llround(entropy(h,job.genome[r],a.flow,cut)*1048576.);
    x[body_bytes]=sz(h.n,int(x[links]));x[scalar_count]=14+74*h.n+7*x[links];
    x[terminal_cells]=h.n*(a.e>0);x[last_link_count]=x[links]*(a.e>0);
    int color[3]={};
    for(int k=0;k<3;k++){
        for(int j=0;j<h.n;j++)color[k]+=h.z[j].aff[s.tint[k]].w;
        x[last_w0+k]=color[k]/h.n;
    }
}
extern "C" int sizes(int* shape){
    shape[0]=sizeof(Trial);shape[1]=sizeof(Report);shape[2]=sizeof(Micro);
    shape[3]=CostColumns;shape[4]=sizeof(Pool);shape[5]=sizeof(Cell);shape[6]=sizeof(Edge);
    return 0;
}
extern "C" int examine(const Trial* cases,Report* out,int n,Micro* frames,const int* picks){
    omp_set_dynamic(0);
    int actual=0;
    #pragma omp parallel num_threads(16)
    {
        #pragma omp single
        actual=omp_get_num_threads();
        #pragma omp for schedule(dynamic,8)
        for(int i=0;i<n;i++){
            out[i]=Report{};
            shoot(cases[i],out[i],picks[i]<0?nullptr:frames+T*picks[i]);
        }
    }
    return actual;
}
