// Separate, post-freeze mechanism panel. Compiles against temporary
// instrumented translations only. No path into the scored ecology.
#include "match.hpp"
#include <cassert>
#include <vector>
#include <cstdio>
#include <omp.h>
using namespace tide;
struct Result {
    int R,rent,uptake,first,at_source,rich_intake,rich_ticks,velocity;
    int at64,at256,at512,peak,internal_live,internal_from_eye,internal_into_eye;
};
static Result measure(int seed,int mode,int variant,int cap,const DNA& d){
    static thread_local Pool p;
    int saltseed=seed^0x54dbdc4;
    germ(p,birthkey(saltseed,0)); Lagoon s{};flood(s,{seed,mode,saltseed,cap,1},1);
    Transit pipe{};Patch patch{};auto& a=s.a[0];
    Result r{};r.first=T+1;
    for(int t=0;t<T&&a.e;t++){
        Sense f;see(s,0,patch,f);int cost;
        auto m=tick(p,d,afferent(pipe,f,a,t),a.flow,a.e,cap,variant,cost);
        V u=efferent(pipe,thrust(m),a,t);
        int prior=a.soft;
        advance(s,&u,&cost);
        int loc=boxof(a.p);
        if(loc==MID+3*s.side){
            r.first=lo(r.first,t+1);r.rich_intake+=a.soft-prior;r.rich_ticks++;
        }
        r.at_source+=loc==MID-3||loc==MID+3;
        r.velocity+=norm(a.v);
        if(t==63)r.at64=p.n;
        if(t==255)r.at256=p.n;
        if(t==511)r.at512=p.n;
        r.peak=hi(p.n,r.peak);
    }
    r.R=pos(a.e-BIRTH);r.rent=a.rent;r.uptake=a.soft;
    for(int h=0;h<p.n;h++){
        const auto &c=p.z[h];r.internal_live+=!c.na;
        for(int j=0;j<c.degree;j++){
            auto& b=p.z[c.in[j].src];
            r.internal_into_eye+=c.na&&!b.na;
            r.internal_from_eye+=b.na&&!c.na;
        }
    }
    return r;
}
int main(int argc,char**argv){
    assert(argc==2);
    DNA g{};auto f=fopen(argv[1],"rb");assert(f&&fread(&g,1,80,f)==80);fclose(f);
    constexpr int n=128;
    int cap[]={16,64,256,256,256,256,256,256,1024};
    int variant[]={0,0,0,9,10,11,12,13,0};
    int q=sizeof(cap)/sizeof(*cap);
    std::vector<Result> data(2*n*q);
    #pragma omp parallel for num_threads(16) schedule(dynamic,1)
    for(int i=0;i<int(data.size());i++){
        int m=3+i/(n*q),k=i%q,seed=1983000000+m*100000+(i/q)%n;
        data[i]=measure(seed,m,variant[k],cap[k],g);
    }
    puts("mode,seed,cap,cut,R,rent,uptake,first,at_source,rich_intake,rich_ticks,velocity,N64,N256,N512,peak,terminal_hidden,from_external,to_external");
    for(int i=0;i<int(data.size());i++){
        int m=3+i/(n*q),k=i%q;auto r=data[i];
        printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",m,1983000000+m*100000+(i/q)%n,cap[k],variant[k],
             r.R,r.rent,r.uptake,r.first,r.at_source,r.rich_intake,r.rich_ticks,r.velocity,r.at64,r.at256,r.at512,r.peak,r.internal_live,r.internal_from_eye,r.internal_into_eye);
    }
}
