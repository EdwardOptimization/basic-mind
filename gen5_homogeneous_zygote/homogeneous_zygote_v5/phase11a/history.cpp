// Diagnostic only, never linked to selection. All windows use the same
// moving average of physical receptor differences and the same motor gains.
#include "audit.hpp"
#include <cstdio>
#include <omp.h>
using namespace tide;
static int diagnostic(int seed,int mode,int window){
    Lagoon s{};flood(s,{seed,lo(mode,4),seed^0x1294,1,1+(mode==5)},1);
    auto start=inventory(s);auto& a=s.a[0];V ring[512]={},sum{};Transit t{};Patch p{};
    for(int i=0;i<T;i++){
        Sense f;see(s,0,p,f);auto& q=afferent(t,f,a,i);
        V x{};
        for(int j=0;j<6;j++)for(int k=0;k<4;k++)
            x=x+scale(cardinal(k),channel(q,j*K+16*k,nullptr),256);
        V thrust0{};
        if(window){
            int h=i%window;sum=sum-ring[h]+x;ring[h]=x;
            V avg=scale(sum,1,lo(window,i+1));
            thrust0=limit(avg,324);
        }
        V u=efferent(t,thrust0,a,i);int bill=0;advance(s,&u,&bill);
        balance(s,start);
    }
    return pos(a.e-BIRTH);
}
int main(){
    constexpr int w[5]={0,1,8,64,512};int v[6*5*128];
    #pragma omp parallel for num_threads(16) schedule(dynamic,4)
    for(int j=0;j<6*5*128;j++)v[j]=diagnostic(1625000000+j%128,j/640,w[j/128%5]);
    puts("habitat,H,n,positive,mean_R");
    for(int j=0;j<30;j++){
        int total=0,p=0;
        for(int k=0;k<128;k++){int a=v[j*128+k];total+=a;p+=a>0;}
        printf("L%d%s,%d,128,%d,%.8f\n",lo(4,j/5),j>=25?"X":"",w[j%5],p,total/128.);
    }
}
