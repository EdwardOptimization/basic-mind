// Detached instruments. No Cell / DNA code, no communication with selection.
#include "tidal2d.hpp"
#include <cstdio>
#include <cassert>
#include <cstdlib>
#include <omp.h>
#include <array>
#include <vector>
using namespace tide;
static void totals(const Lagoon& s,int &w,int &m){
    w=m=0;
    for(auto &b:s.b){assert(b.water>0&&b.mass>=0);w+=b.water;m+=b.mass;}
}
static void physical(){
    int minv=1<<30,closed=0,opened=0,diff=0;
    for(int mode=0;mode<5;mode++)for(int i=0;i<16;i++){
        Lagoon s{};flood(s,{1870310000+mode*100+i,mode,i,0,1},4);
        int w,m,v,n;totals(s,w,m);
        for(int t=0;t<T;t++){
            tide_step(s,false);totals(s,v,n);assert(v==w&&n==m);closed++;
            for(auto &b:s.b)minv=lo(minv,b.water);
        }
        U state=i;V u[4];int rent[4]={};
        for(int t=0;t<T;t++){
            for(auto &x:u)x=limit({int(roll(state)%901)-450,int(roll(state)%901)-450},416);
            advance(s,u,rent);
            totals(s,v,n);
            assert(v==w+s.boundaryV && n+s.extracted==m+s.boundaryM);
            int used=0;
            for(auto &a:s.a){
                assert(a.p.x>=RAD&&a.p.x<=PITCH*NX-RAD&&a.p.y>=RAD&&a.p.y<=PITCH*NY-RAD);
                used+=a.soft;
                if(a.e)assert(a.e==BIRTH+a.soft-BASE*a.aliveTicks-a.motor-a.rent-a.hurt);
            }
            assert(used==s.extracted);opened++;
        }
        s.n=1;s.a[0].e=1;s.a[0].p=centre(MID)+V{HALF-2,0};
        s.b[MID].water+=7000;Lagoon v0=s;v0.n=0;
        tide_step(s,false);tide_step(v0,false);assert(s.b[MID].water>v0.b[MID].water);
        for(int k=0;k<16;k++){tide_step(s,false);tide_step(v0,false);}
        diff+=s.b[MID+2].water!=v0.b[MID+2].water;
    }
    Lagoon c{};flood(c,{13112,4,141,0,1},4);
    for(auto& a:c.a)a.p=centre(MID);
    auto& b=c.b[MID];b.mass=11;b.water=11;b.c=salt(b);uptake(c);
    assert(b.mass==3&&c.extracted==8);for(auto& a:c.a)assert(a.soft==2);
    assert(diff>0);
    printf("{\"basins\":%d,\"field_bytes\":%zu,\"closed_steps\":%d,\"open_steps\":%d,\"closed_delta\":[0,0],\"open_residual\":[0,0],\"min_water\":%d,\"distal_responses\":%d,\"occlusion_tests\":80,\"scarcity_split\":[2,2,2,2,3]}\n",NV,sizeof(c.b),closed,opened,minv,diff);
}
// An isolated family of controllers with calibrated axes. No positions,
// model state, source coordinates, or future tides. Same cable and quanta.
static V inverse(V x,int chart){
    return rotate(x,(chart&65536)?chart:((-chart)&65535));
}
static V view(const Sense& f,int row){
    return V{channel(f,row*K,nullptr)-channel(f,row*K+32,nullptr),
             channel(f,row*K+16,nullptr)-channel(f,row*K+48,nullptr)};
}
struct Pilot{
    V ring[512],sum,fast,mid,now;
    int H,power;
    V move(const Sense& f,int t,int eye,int limb){
        V beam=view(f,1),m=view(f,0),z=view(f,2);
        V x=beam+z+m;
        V a=inverse(x,eye);
        // Fixed local waterway axis for this instrument.
        a.y/=8;
        int i=t%H,l=16;
        V y=a;
        if(H>8)fast=fast-ring[(t+H-l)%H]+a;
        if(H>64)mid=mid-ring[(t+H-64)%H]+a;
        sum=sum-ring[i]+y;ring[i]=y;
        int n=lo(t+1,H);
        V b=scale(sum,1,n);
        if(H>8){
            V v=scale(fast,1,lo(t+1,l));
            V m=H>64?scale(mid,1,lo(t+1,64)):b;
            b=(v-scale(m,1,4))+(H>64?scale(b,2,4):V{});
        }
        now=limit({bound(b.x,6400)*power/64,bound(b.y,6400)*power/64},384);
        return limit(inverse(now,limb),384);
    }
};
struct Sample {int R,absorbed,x,y,expense;};
static Sample run(int seed,int mode,int H,int power,int side=0){
    Lagoon s{};flood(s,{seed,mode,seed^0x54dbdc4,1,1},1);
    Animal& a=s.a[0];Transit pipe{};Patch patch{};int rent=0;
    Pilot pilot{};pilot.H=H;pilot.power=power;if(side)s.side=side;
    U u=mix(seed^0xab243U);
    for(int t=0;t<T&&a.e;t++){
        Sense f;see(s,0,patch,f);auto &q=afferent(pipe,f,a,t);
        V x{};
        if(H>0)x=pilot.move(q,t,a.eye,a.limb);
        if(H==-1){do{x={int(roll(u)%769)-384,int(roll(u)%769)-384};}while(norm2(x)>384*384);}
        if(H==-2)x={period(t*4,360),period(t*4+256,360)};
        if(H==-3||H==-4)x=inverse(V{(bool((mix(seed+39421u)&1))==(H==-3))?320:-320,0},a.limb);
        V v=efferent(pipe,x,a,t);
        advance(s,&v,&rent);
    }
    return {pos(a.e-BIRTH),a.soft,a.p.x,a.p.y,a.motor+a.hurt};
}
// Measurements of the transport operator. An isolated, marked plume
// is followed with identical water levels but nutrient-free boundary flux.
static void hydraulics(){
    for(int m:{3,4}){
        L sumq=0,sumg=0;int minlag=T,maxlag=0,samples=0,totlag=0;
        for(int i=0;i<64;i++){
            Lagoon s{};flood(s,{1871100000+m*10000+i,m,i,1,1},0);
            for(int t=0;t<64;t++)tide_step(s);
            for(auto& b:s.b)b.mass=0;
            s.b[MID-3].mass=50000;s.rich=0;
            int when=0,peak=0;
            for(int t=1;t<=300;t++){
                for(int j=0;j<NV;j++){
                    auto& b=s.b[j];
                    for(int k=0;k<2;k++){
                        int g=k?b.ry:b.rx;if(!g)continue;
                        auto& d=s.b[j+delta(k)];
                        int q=(b.water+b.bed-d.water-d.bed)*g/(3800+m*1600);
                        sumq+=ab(lo(b.water/6,hi(-d.water/6,q)));sumg+=g;
                    }
                }
                tide_step(s);
                int value=s.b[MID-2-NX].mass;
                if(value>peak){when=t;peak=value;}
            }
            if(when){minlag=lo(minlag,when);maxlag=hi(maxlag,when);totlag+=when;samples++;}
        }
        printf("%d,%lld,%lld,%d,%d,%d,%d\n",m,(long long)sumq,(long long)sumg,minlag,maxlag,totlag,samples);
    }
}
int main(int argc,char**argv){
    if(argc==1){physical();return 0;}
    if(argc==2){hydraulics();return 0;}
    int n=atoi(argv[1]),base=atoi(argv[2]);
    int hh[]={0,-1,-2,-3,-4,1,8,64,512};
    puts("seed,mode,drift,wander,periodic,cruise,opposite,H1,H8,H64,H512");
    for(int m:{1,3,4}){
        int size=m==1?lo(n,512):n;
        int z=base+m*100000;
        std::vector<int> R(size*9);
        #pragma omp parallel for num_threads(16) schedule(dynamic,9)
        for(int j=0;j<size*9;j++)R[j]=run(z+j/9,m,hh[j%9],256).R;
        for(int i=0;i<size;i++){
            printf("%d,%d",z+i,m);
            for(int j=0;j<9;j++)printf(",%d",R[i*9+j]);
            puts("");
        }
    }
}
