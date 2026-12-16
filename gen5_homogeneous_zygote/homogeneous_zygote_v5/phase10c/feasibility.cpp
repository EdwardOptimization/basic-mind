// Standalone CPU probe. There is no import path to the founder sampler.
#include "match.hpp"
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <omp.h>
using namespace tide;
struct Row{int seed,mode,cap,cut,R,alive,cells,edges,nz,changed,ac,hidden,rent;};
static Row one(int seed,int mode,int cap,int cut){
    DNA g{};g.x[6]=122;g.x[30]=90;g.x[48]=-20;g.x[15]=g.x[16]=g.x[68]=g.x[72]=-100;
    static thread_local Pool p;
    germ(p,birthkey(seed^0x54dbdc4,0));
    Lagoon s{};flood(s,{seed,mode,seed^0x54dbdc4,cap,1},1);
    Transit pipe{};Patch patch{};auto& a=s.a[0];
    Row v{seed,mode,cap,cut};
    for(int t=0;t<T&&a.e;t++){
        v.cells+=p.n;
        Sense f;see(s,0,patch,f);int cost;
        auto m=tick(p,g,afferent(pipe,f,a,t),a.flow,a.e,cap,cut,cost);
        V u=efferent(pipe,thrust(m),a,t);
        for(int h=0;h<p.n;h++)if(!p.z[h].na&&!p.z[h].no){
            v.hidden++;int live=0;for(int x:p.z[h].ac)live|=x;v.ac+=!!live;
        }
        advance(s,&u,&cost);
    }
    v.R=pos(a.e-BIRTH);v.alive=!!a.e;v.rent=a.rent;
    for(int h=0;h<p.n;h++){
        auto& c=p.z[h];
        for(int j=0;j<c.degree;j++){
            auto& e=c.in[j];auto& b=p.z[e.src];
            if(c.na&&b.na)continue;
            v.edges++;int w=0,changed=0;
            for(int i=0;i<4;i++){
                int sum=0;
                for(int k=0;k<4;k++){
                    w|=e.weight[4*i+k];sum+=e.weight[4*i+k];
                }
                changed|=sum;
            }
            // All sprouts have zero row sums, so nonzero sums certify change.
            v.nz+=!!w;v.changed+=!!changed;
        }
    }
    return v;
}
int main(int argc,char**argv){
    assert(argc==3);
    int n=atoi(argv[1]),base=atoi(argv[2]);
    int caps[]={8,16,64,256,64,256,64,256};
    int cuts[]={0,0,0,0,Silent,Silent,Isolate,Isolate};
    std::vector<Row> a(16*n+128);
    #pragma omp parallel for num_threads(16) schedule(dynamic,1)
    for(int i=0;i<int(a.size());i++){
        int m=i<16*n?3+i/(8*n):0;
        a[i]=m?one(base+m*100000+i/8%n,m,caps[i%8],cuts[i%8]):one(base+i-16*n,0,1024,Intact);
    }
    puts("seed,mode,cap,cut,R,live,ticks,edges,nz,changed,ac,hidden,rent");
    for(auto v:a)printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",v.seed,v.mode,v.cap,v.cut,v.R,v.alive,v.cells,v.edges,v.nz,v.changed,v.ac,v.hidden,v.rent);
}
