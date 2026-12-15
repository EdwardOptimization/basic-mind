// Supplementary, never a second blind panel or genetic fitness. Unchanged
// physics, no switches in an individual life, no hand-picked replacements.
#include "fixture_controllers.hpp"
#include "match.hpp"
#include <cstring>
#include <cassert>
constexpr int Stress=18;
using namespace tide;
static void clear_state(Pool& p,int test){
    for(int j=0;j<p.n;j++){
        Cell& c=p.z[j];
        if(test==12)for(int l=0;l<K;l++)c.s[l]=0;
        for(int l=0;l<PORTS+c.degree;l++){
            Edge& e=l<D?c.aff[l]:(l==D?c.out:c.in[l-D-1]);
            if(test==1)e.w=e.mu=0;  // previous learned weights only
            if(test==2)e.trace=0;
            if(test==3)e.mean=e.bias=e.align=0;
            if(test==4&&l<3)e=Edge{};
            if(test==5&&l>=3&&l<8)e=Edge{};
            if(test==6&&l==8)e=Edge{};
            if(test==7)e.w=0;
            if(test==8)e.mu=0;
            if(test==9 && l<3)e.w=e.mu=0;
            if(test==10 && l>=3)e.w=e.mu=0;
        }
    }
}
static void lesion(const DNA& g,int seed,int test,Ledger& out){
    Scene s{};create(s,{seed,2,0,0},1);
    Pool p{};germ(p,mix(seed+397u));Patch film{};
    for(int t=0;t<T;t++){
        Animal& a=s.a[0];if(!a.e)break;
        int bill;Sense f;see(s,0,film,f);
        clear_state(p,test);
        if(test==13)f=Sense{};
        if(test==14 || test==15){
            // Each tick bundles have either the same or randomly changing
            // correspondence. No dependence on material ID or payoff.
            int j=mix(seed+13u*t)%3;
            Sense old=f;
            for(int k=0;k<K;k++)for(int d=0;d<3;d++){
                f.x[d][k]=test==14?old.x[(d+j)%3][k]:(old.x[0][k]+old.x[1][k]+old.x[2][k])/3;
            }
        }
        Motor v=tick(p,g,f,test==11?0:a.flow,a.e,32,
                     test==16?Fixed:(test==17?NoMod:Intact),bill);
        V u=thrust(v);advance(s,&u,&bill);
    }
    out=finish(s.a[0],p);
}
extern "C" void controls(const DNA* g,int n,Ledger* out){
    #pragma omp parallel for num_threads(16) schedule(dynamic)
    for(int i=0;i<n*Stress;i++)lesion(g[0],740000+i%n,i/n,out[i]);
}
// Blind amplitude sweep. Fixed heading, circles at four curvatures, meandering,
// thigmotaxis-free drift with an energy-difference hill-climb and correlated noise.
const int blind_turn[]={0,4,12,24,48,96,144,-1,-2,-3};
static Ledger route(int amp,int q,int seed,int *first){
    Scene s{};create(s,{seed,2,0,0},1);
    Probe p{};p.start(Blind,mix(seed));V d=p.direction;Animal &a=s.a[0];
    for(int t=0;t<T && a.e;t++){
        int k=q;
        if(q==-1)k=int(roll(p.seed)%121)-60;
        if(q==-2)k=a.flow < -120 ? (int(roll(p.seed)%801)-400) : 0;
        if(q==-3)k=a.flow < -1100 ? 768 : int(roll(p.seed)%61)-30;
        V v=d+scale({-d.y,d.x},k,256);
        d=scale(v,1024,hi(norm(v),1));
        V u=limit(scale(d,amp,1024),amp);int rent=10;advance(s,&u,&rent);
        if(first && !first[0] && a.hard){first[0]=t+1;first[1]=a.p.x;first[2]=a.p.y;}
    }
    Pool dummy{};return finish(a,dummy);
}
extern "C" void sweep(int n, int *out){
    #pragma omp parallel for num_threads(16) schedule(dynamic,16)
    for(int i=0;i<16*10*n;i++){
        int amp=(1+(i/n)%16)*64;
        int q=blind_turn[(i/n)/16]; int seed=750000+i%n;
        Ledger a=route(amp,q,seed,nullptr);int *v=out+5*i;
        v[0]=a.surplus;v[1]=a.remaining>0;v[2]=a.soft;v[3]=a.hard;v[4]=a.acid;
    }
}
extern "C" void confirm(const DNA* g,Ledger* blind,int* first,Ledger* matched){
    const int ops[]={0,15,14,4,16,11};
    #pragma omp parallel for num_threads(16) schedule(dynamic,8)
    for(int i=0;i<16384;i++){
        int j=i/8192;
        blind[i]=route(j?768:576,j?-2:12,820000+i%8192,first+i*3);
        if(i<6*2048)lesion(g[0],820000+i%2048,ops[i/2048],matched[i]);
    }
}
extern "C" void league(const DNA* g,int n, Ledger* out){
    #pragma omp parallel for num_threads(16) schedule(dynamic,4)
    for(int idx=0;idx<4*n;idx++){
        int seed=770000+idx/4;Scene s{};create(s,{seed,2,0,0},4);
        Pool p[2]{};Probe control[2];Patch film[4]={};
        for(int j=0;j<2;j++){
            germ(p[j],mix(seed));control[j].start(j?Learning:Reflex,mix(seed));
        }
        for(int t=0;t<T;t++){
            int bill[4]={};V u[4]{};
            for(int k=0;k<4;k++){
                int i=(idx+k)%4;Animal& a=s.a[i];if(!a.e)continue;
                Sense f;see(s,i,film[i],f);
                if(k<2){
                    Motor v=tick(p[k],g[k],f,a.flow,a.e,k?1:CAP,k?Single:Intact,bill[i]);
                    u[i]=thrust(v);
                }else{bill[i]=10;u[i]=control[k-2].action(f,a.flow);}
            }
            advance(s,u,bill);
        }
        Pool dummy{};
        for(int k=0;k<4;k++)out[idx*4+k]=finish(s.a[(idx+k)%4],k<2?p[k]:dummy);
    }
}
