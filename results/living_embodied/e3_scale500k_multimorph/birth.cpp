#include <mujoco/mujoco.h>
#include <random>
#include <cmath>
#include <algorithm>
using namespace std;
struct Env{
 mjData *d;
 mt19937 rng;
 double gx,gy;
 float prev[6]{};
 int t=0;
 double dist(){return hypot(gx-d->qpos[0],gy-d->qpos[1]);}
 void goal(){
   double a=uniform_real_distribution<>(-M_PI,M_PI)(rng),r=uniform_real_distribution<>(.6,1)(rng);
   gx=d->qpos[0]+r*cos(a); gy=d->qpos[1]+r*sin(a);
 }
 void reset(mjModel *m){
   mj_resetData(m,d);mj_forward(m,d);goal();t=0;fill_n(prev,6,0.f);
 }
 void obs(float *x){
   auto R=d->xmat+9,v=d->qvel;
   for(int i=0;i<6;i++){x[i]=d->qpos[7+i];x[6+i]=.05*v[6+i];x[12+i]=prev[i];}
   x[18]=R[8];
   for(int i=0;i<3;i++){
     x[19+i]=-R[6+i];x[22+i]=.2*v[3+i];x[25+i]=R[i]*v[0]+R[i+3]*v[1]+R[i+6]*v[2];
   }
   double a=atan2(gy-d->qpos[1],gx-d->qpos[0])-atan2(R[3],R[0]);
   x[28]=d->qpos[2];x[29]=cos(a);x[30]=sin(a);x[31]=min(2.,dist());
 }
};
static mjModel *m;
static Env e[512];
extern "C" int birth(int n,float *x){
 char err[1024];m=mj_loadXML("raw/crawler.xml",nullptr,err,1024);
 if(!m||mj_version()!=4002000||m->nu!=6)return 1;
 for(int i=0;i<n;i++){
   auto& a=e[i];a.rng.seed(1+i%8);a.rng.discard(4096*(i/8));a.d=mj_makeData(m);a.reset(m);a.obs(x+32*i);
 }
 return 0;
}
extern "C" void steps(int n,const float* u,float *x,float *r){
 #pragma omp parallel for num_threads(20) schedule(static)
 for(int i=0;i<n;i++){
   auto &a=e[i];auto d=a.d;double start=a.dist(),cost=0;
   for(int j=0;j<6;j++){d->ctrl[j]=.68f*a.prev[j];double v=u[i*6+j];cost+=v*v;a.prev[j]=v;}
   for(int k=0;k<3;k++)d->xfrc_applied[6+k]=normal_distribution<>(0.,3.2)(a.rng);
   for(int k=0;k<4;k++)mj_step(m,d);
   double l=a.dist(),v=(start-l)*50; bool cap=l<.22,fall=d->xmat[17]<.76||d->qpos[2]<.09;
   r[3*i]=2*v+.6*cap-1.5*(1.-d->xmat[17])-.002*cost-5*fall;
   r[3*i+1]=fall||++a.t>=500;r[3*i+2]=v;
   if(r[3*i+1])a.reset(m);else if(cap)a.goal();
   a.obs(x+32*i);
 }
}
