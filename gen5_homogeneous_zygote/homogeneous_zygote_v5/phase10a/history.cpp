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
        Lagoon s{};flood(s,{1510310000+mode*100+i,mode,i,0,1},4);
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
// Mirror-symmetric confluences, equal initial concentrations in every
// paired basin. The only intervention swaps the two upstream tidal feeds.
static Lagoon junction(int seed,int mode,int side){
    Lagoon s{};flood(s,{seed,mode,seed+9731,0,1},1);
    s.side=side;
    for(int y=0;y<NY;y++)for(int x=0;x<NX;x++){
        auto& b=s.b[x+y*NX];int u=lo(x,NX-1-x),v=lo(y,NY-1-y);
        auto& ref=s.b[u+v*NX];
        b.bed=ref.bed;b.water=ref.water;b.mass=ref.mass;b.c=ref.c;
        b.rx=x==NX-1?0:s.b[lo(x,NX-2-x)+v*NX].rx;
        b.ry=y==NY-1?0:s.b[u+lo(y,NY-2-y)*NX].ry;
    }
    s.a[0].p=centre(MID);
    return s;
}
static int sail(Lagoon s,int direction,int* gross=nullptr){
    auto &a=s.a[0]; V pipe[3]={}; int rent=0;
    
    while(s.clock<T){
        int i=s.clock%a.da;
        int goal=centre(MID+2*(direction==2?((s.clock/128)&1?1:-1):direction)).x;
        V u=pipe[i];
        pipe[i]={bound((goal-a.p.x)/2-12*a.v.x,360),0};
        advance(s,&u,&rent);
    }
    if(gross)*gross=a.soft;
    return pos(a.e-BIRTH);
}
constexpr int WAIT=512;
struct Row{
    int seed,mode,side,central,left,right,startE,drift,L,R,periodic,cruise,feedL,feedR,upL,upR,match;
};
static Row diagnostic(int seed,int mode,int sign,short* tape){
    Lagoon s=junction(seed,mode,sign);Row r{};
    r.seed=seed;r.mode=mode;r.side=sign;
    Patch patch{};int zero=0;V still{};
    for(int t=0;t<WAIT;t++){
        Sense f;see(s,0,patch,f);int when=t+s.a[0].ds-1;
        if(when==WAIT-1){
            r.match=1;
            for(int k=0;k<D;k++)r.match&=f.x[k][0]==f.x[k][4];
        }
        if(when<WAIT)for(int k=0;k<4;k++){
            int plus=channel(f,k*K,nullptr),minus=channel(f,k*K+32,nullptr);
            tape[8*when+k]=plus-minus;tape[8*when+k+4]=f.x[k][0]-f.x[k][4];
        }
        r.feedL+=inlet(s,-1);r.feedR+=inlet(s,1);
        advance(s,&still,&zero);
        if(t==255){r.upL=s.b[MID-3].mass;r.upR=s.b[MID+3].mass;}
        assert(norm2(s.a[0].p-centre(MID))==0);
    }
    r.startE=s.a[0].e;r.central=s.b[MID].c;r.left=s.b[MID-1].c;r.right=s.b[MID+1].c;
    r.L=sail(s,-1);r.R=sail(s,1);r.periodic=sail(s,2);
    r.cruise=(mix(seed+17931u)&1)?r.L:r.R;
    int cost=0;
    while(s.clock<T)advance(s,&still,&cost);
    r.drift=pos(s.a[0].e-BIRTH);
    return r;
}
int main(int argc,char**argv){
    if(argc==1){physical();return 0;}
    int n=atoi(argv[1]),base=atoi(argv[3]);
    std::vector<Row> rows(3*n);std::vector<short> tape(3*n*WAIT*8);
    #pragma omp parallel for num_threads(16) schedule(dynamic,8)
    for(int i=0;i<3*n;i++){
        int mode=i/n==0?1:i/n+2;int seed=base+mode*100000+i%n;
        int sign=mix(seed^0x54355u)&1?1:-1;
        rows[i]=diagnostic(seed,mode,sign,&tape[i*WAIT*8]);
    }
    auto fp=fopen(argv[2],"wb");fwrite(tape.data(),2,tape.size(),fp);
    puts("seed,mode,side,central,left,right,startE,drift,L,R,periodic,cruise,feedL,feedR,upL,upR,match");
    auto line=[](const Row& r){
        printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
               r.seed,r.mode,r.side,r.central,r.left,r.right,r.startE,r.drift,r.L,r.R,r.periodic,r.cruise,
               r.feedL,r.feedR,r.upL,r.upR,r.match);
    };
    for(auto&r:rows)line(r);
    for(int j=1;j<3;j++){
        int count=0;
        for(int i=n*j+n/2;i<n*(j+1);i++){
            Row& r=rows[i];if(!r.match||r.L==r.R)continue;
            short rev[WAIT*8]={};
            Row q=diagnostic(r.seed,r.mode,-r.side,rev);
            assert(q.central==r.central&&q.match&&q.startE==r.startE); if(q.L!=r.R||q.R!=r.L)fprintf(stderr,"pixel-boundary %d %d %d %d %d\n",r.seed,q.L,r.R,q.R,r.L);
            for(int z=0;z<8;z++)assert(rev[(WAIT-1)*8+z]==tape[(i*WAIT+WAIT-1)*8+z]);
            line(q);fwrite(rev,2,WAIT*8,fp);count++;
        }
        fprintf(stderr,"T%d equivocal snapshots %d\n",j+2,count);
    }
    fclose(fp);
}
