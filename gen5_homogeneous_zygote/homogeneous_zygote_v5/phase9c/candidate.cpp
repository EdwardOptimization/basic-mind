// Feasibility on independent source worlds. Never linked into selection.
#include "match.hpp"
#include <cstdlib>
#include <cstdio>
#include <omp.h>
using namespace tide;
static DNA reference(){
    DNA d{};d.x[6]=42;d.x[48]=35;d.x[30]=56;
    return d;
}
static int relative(int eye,int limb){
    int offset=(limb+((limb&65536)?-eye:eye))&65535;
    return offset|((limb^eye)&65536);
}
void run(int seed,int mode,int cap,int cut,int supply,int dump,int *res,DNA d){
    static thread_local Pool p;
    Scene s{};create(s,{seed,mode,seed^0x179ac49,cap,1},1);
    Animal& a=s.a[0];Patch patch{};Transit pipe{};
    U st=mix(seed);int ix=relative(a.eye,a.limb);
    // Forced large offsets, balanced handedness; each individual keeps the
    // original independent draw for the eye. Uniform in the opposing semicircle.
    int flip=(seed&1)<<16;
    int desired=16384+int(roll(st)%32769);
    int opposite=(a.eye&65536)^flip;
    a.limb=opposite|((desired-(opposite?-a.eye:a.eye))&65535);
    if(dump)printf("layout %d %d %d %d rel=%d\n",a.eye,a.limb,a.ds,a.da,relative(a.eye,a.limb));
    germ(p,birthkey(seed^1723492,0));
    int cells=0,peak=1,draw=0,active=0;
    for(int t=0;t<T&&a.e;t++){
        Sense f{};see(s,0,patch,f);afferent(pipe,f,a,t);
        int bill=0;
        cells+=p.n;
        Motor u=tick(p,d,f,a.flow,a.e,cut==Single?1:cap,cut,bill);
        V cmd=thrust(u);V v=efferent(pipe,cmd,a,t);
        peak=hi(peak,p.n);draw+=norm(cmd);active+=p.n>16;
        int prior=a.taste+a.sour+a.acid+a.hard+a.crushed;
        advance(s,&v,&bill);
        if(supply){a.e+=supply;a.flow+=supply;}
        if(dump&&(t%10==0||prior!=a.taste+a.sour+a.acid+a.hard+a.crushed)){
            auto &c=p.z[0];
            printf("%3d %2d %d %d %d |%3d %3d cmd=%4d,%4d vel=%d,%d s=%d,%d ac=%d,%d post=%d,%d w=%d,%d,%d,%d | %d %d %d %d %d\n",t,p.n,a.e,a.flow,p.muscular,a.p.x,a.p.y,cmd.x,cmd.y,a.v.x,a.v.y,c.s[0],c.s[1],c.ac[0],c.ac[1],c.recent[0],c.recent[1],c.out.weight[0],c.out.weight[1],c.out.weight[4],c.out.weight[5],a.taste,a.sour,a.hard,a.acid,a.crushed);
        }
    }
    int z[]={seed,mode,cap,cut,pos(a.e-BIRTH),int(a.e>0),a.hard,a.acid,a.crushed,a.taste,a.sour,a.soft,cells,peak,p.n,a.aliveTicks,draw,a.rent,a.motor,a.contacts,a.hurt,relative(a.eye,a.limb),a.ds,a.da,active};
    for(int j=0;j<25;j++)res[j]=z[j];
}
int main(int argc,char**argv){
    int start=atoi(argv[1]),n=atoi(argv[2]),cap=atoi(argv[3]),cut=atoi(argv[4]);
    int env=atoi(argv[5]),supply=atoi(argv[6]);DNA d=reference();
    if(argc>7)for(int j=7;j<argc;j+=2)d.x[atoi(argv[j])]=atoi(argv[j+1]);
    int* data=new int[25*n];
    #pragma omp parallel for num_threads(16) schedule(dynamic,4)
    for(int i=0;i<n;i++)run(start+i,env<0?3+(i/2)%2:env,cap,cut,supply,n==1,data+i*25,d);
    if(n>1)fwrite(data,4,25*n,stdout);
    delete[]data;
}
