#include "probes.hpp"
#include <cstdio>
#include <cstdlib>
#include <omp.h>
using namespace tide;
int torque[]={0,4,12,24,48,96,144,-1,-2,-3};
struct Row{int x[15];};
void play(int mode,int seed,int turn,int amp,int test,Row* res,int scan=-1){
    Scene s{};int n=test>=6?4:1;create(s,{seed,mode,0,0},n);
    U r=mix(seed);int x=int(roll(r)%2049)-1024,y=int(roll(r)%2049)-1024;
    V d=scale({x,y},1024,hi(1,norm({x,y})));
    int hit[4]={},survived[4]={},followed[4]={};Probe p[4]{};Patch film[4]{};
    for(int t=0;t<T;t++){
        V u[4]{};int bill[4]={4,4,4,4};int live=0;
        for(int i=0;i<n;i++)if(s.a[i].e){
            if(hit[i])followed[i]=1;live++;int which=(i+seed)%4;
            int q=n==4?(which?int( (which==1)?Mono:(which==2?LightOnly:Shallow) ):test-6):test;
            if(q==5)q=SingleCone;
            int de=s.a[i].flow;
            if(q<0){
                int k=turn;
                if(turn==-1)k=int(roll(r)%121)-60;
                if(turn==-2)k=de< -120 ? int(roll(r)%801)-400:0;
                if(turn==-3)k=de< -1100 ? 768:int(roll(r)%61)-30;
                V v=d+scale({-d.y,d.x},k,256);d=scale(v,1024,hi(norm(v),1));
                u[i]=thrust(muscles(limit(scale(d,amp,1024),amp)));
            }else{
                Sense f;see(s,i,film[i],f);
                if(q==SingleCone)f=one_cone(f,s.tint[0]);
                u[i]=thrust(p[i].act(f,de,q,q==SingleCone?scan:-1));
            }
        }
        if(!live)break;
        advance(s,u,bill);for(int i=0;i<n;i++)if(!hit[i]&&s.a[i].acid){hit[i]=t+1;survived[i]=s.a[i].e>0;}
    }
    for(int i=0;i<n;i++){
        Animal &a=s.a[i];
        if(n==1||!((i+seed)%4))res[0]={pos(a.e-BIRTH),a.e>0,a.soft,a.hard,a.acid,a.slips,a.failed,a.taste,a.sour,a.hurt,a.cracks,p[i].hold,survived[i],followed[i],hit[i]};
    }
}
int main(int argc,char**argv){
    int mode=atoi(argv[4]);int first=atoi(argv[1]),n=atoi(argv[2]),m=atoi(argv[3]);int size=n*(12+160+32)+2*m;
    Row* res=new Row[size]{};
    #pragma omp parallel for num_threads(28) schedule(dynamic,16)
    for(int i=0;i<204*n+2*m;i++){
        int j=i/n;
        if(j<160)play(mode,first+i%n,torque[j/16],64*(1+j%16),-1,res+i);
        else if(j<172)play(mode,first+i%n,0,0,j-160,res+i);
        else if(j<204)play(mode,first+i%n,0,0,j<188?5:11,res+i,(j-172)%16);
        else{int k=i-204*n;play(mode,first+1000+k%m,k<m?12:-2,k<m?576:768,-1,res+204*n+k);}
    }
    fwrite(res,sizeof(Row),size,stdout);delete[] res;
}
