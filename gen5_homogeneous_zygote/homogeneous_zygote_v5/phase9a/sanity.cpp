#include "probes.hpp"
#include "conduit.hpp"
#include <cstdio>
#include <cstdlib>
#include <omp.h>
using namespace tide;
int torque[]={0,4,12,24,48,96,144,-1,-2,-3};
struct Row{int x[15];};
void play(int mode,int seed,int turn,int amp,int test,Row* res,int scan=-1,int samples=16){
    Scene s{};int n=test>=7?4:1;create(s,{seed,mode,0,0},n);
    U r=mix(seed);int x=int(roll(r)%2049)-1024,y=int(roll(r)%2049)-1024;
    V d=scale({x,y},1024,hi(1,norm({x,y})));
    int hit[4]={},survived[4]={},followed[4]={};Probe p[4]{};Patch film[4]{};
    Cable paths[4];
    for(int i=0;i<n;i++){wire(paths[i],U(seed)+U(i)*501u,mode);paths[i].eye=paths[i].hand=0;}
    for(int t=0;t<T;t++){
        V u[4]{};int bill[4]={4,4,4,4};int live=0;
        for(int i=0;i<n;i++)if(s.a[i].e){
            if(hit[i])followed[i]=1;live++;int which=(i+seed)%4;
            int q=n==4?(which?int( (which==1)?Mono:(which==2?LightOnly:Shallow) ):test-7):test;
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
                
                convey(paths[i],f);u[i]=instrument(p[i],readout(paths[i]),de,q,s.tint[0],samples,q==SingleCone?scan:-1);
            }
            u[i]=transmit(paths[i],u[i]);
        }
        if(!live)break;
        advance(s,u,bill);for(int i=0;i<n;i++)if(!hit[i]&&s.a[i].acid){hit[i]=t+1;survived[i]=s.a[i].e>0;}
    }
    for(int i=0;i<n;i++){
        Animal &a=s.a[i];
        if(n==1||!((i+seed)%4))res[0]={pos(a.e-BIRTH),a.e>0,a.soft,a.hard,a.acid,a.slips,a.broken,a.taste,a.sour,a.hurt,a.cracks,p[i].hold,survived[i],followed[i],hit[i]};
    }
}
int main(int argc,char**argv){
    int mode=atoi(argv[4]),first=atoi(argv[1]),n=atoi(argv[2]),m=atoi(argv[3]);
    int size=n*160+46*m;
    Row* res=new Row[size]{};
    #pragma omp parallel for num_threads(16) schedule(dynamic,8)
    for(int i=0;i<size;i++){
        if(i<160*n){
            int j=i/n;
            play(mode,first+i%n,torque[j/16],64*(1+j%16),-1,res+i);
        }else{
            int k=i-160*n,j=k/m;
            int spec=j<14?j:(j<30?5:12);
            play(mode,first+1000+k%m,0,0,spec,res+i,(j>=14)?(j-14)%16:-1,8);
        }
    }
    fwrite(res,sizeof(Row),size,stdout);delete[] res;
}
