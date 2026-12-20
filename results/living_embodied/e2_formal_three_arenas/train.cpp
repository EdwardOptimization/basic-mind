#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <random>
using namespace std;
struct Env{
 mjData *d;
 mt19937 rng;
 double x,y;
 float prev[12]{};
 int age=0;
 void spawn(){
  double a=uniform_real_distribution<>(-M_PI,M_PI)(rng),r=uniform_real_distribution<>(.6,1.)(rng);
  x=d->qpos[0]+r*cos(a);y=d->qpos[1]+r*sin(a);
 }
 double dist(){return hypot(x-d->qpos[0],y-d->qpos[1]);}
 void obs(float*o){
  for(int j=0;j<12;j++){o[j]=d->qpos[j+7];o[j+12]=d->qvel[j+6]*.05;o[j+24]=prev[j];}
  auto R=d->xmat+9;auto v=d->qvel;
  o[36]=R[8];
  for(int j=0;j<3;j++){o[37+j]=-R[j+6];o[40+j]=v[j+3]*.2;o[43+j]=R[j]*v[0]+R[j+3]*v[1]+R[j+6]*v[2];}
  double a=atan2(y-d->qpos[1],x-d->qpos[0])-atan2(R[3],R[0]);
  o[46]=d->qpos[2];o[47]=cos(a);o[48]=sin(a);o[49]=min(2.,dist());
 }
};
Env env[512];mjModel*m;
extern "C" void init(int B,float*o){
 char e[1024];m=mj_loadXML("raw/hex12.xml",nullptr,e,1024);
 assert(m&&m->nu==12&&mj_version()==4002000&&B<=512);
 for(int i=0;i<B;i++){
  auto &a=env[i];a.rng.seed(1+i%8);a.rng.discard(1024*(i/8));a.d=mj_makeData(m);mj_forward(m,a.d);
  assert(!a.d->ncon);a.spawn();a.age=i%200;a.obs(o+i*50);
 }
}
extern "C" void step(int B,float*u,float*o,float*out){
 #pragma omp parallel for num_threads(16) schedule(dynamic,4)
 for(int i=0;i<B;i++){
  auto&a=env[i];auto d=a.d;
  double old=a.dist(),energy=0;
  for(int j=0;j<12;j++){
    d->ctrl[j]=.68f*a.prev[j];a.prev[j]=u[i*12+j];energy+=a.prev[j]*a.prev[j];
  }
  for(int j=0;j<4;j++)mj_step(m,d);
  double dist=a.dist(),v=(old-dist)*50;
  bool cap=dist<.22,fall=d->xmat[17]<.4,done=fall||++a.age>=400;
  if(cap)a.spawn();
  out[i*4]=v+cap*1.5-.002*energy-.25*(1-d->xmat[17])-fall*3;
  out[i*4+1]=done;out[i*4+2]=v;out[i*4+3]=cap;
  if(done){mj_resetData(m,d);mj_forward(m,d);a.spawn();a.age=0;fill_n(a.prev,12,0);}
  a.obs(o+50*i);
 }
}
