// Independent action-only simulator. No controller functions, World or shared state.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <cstring>
#include <mutex>
static std::mutex loading;
extern "C" void play(const char *xml,int n,int mask,const float *action,const double *wind,
 const double *targets,const double *jitter,double *state,double *metrics,double *audit){
 char msg[512];
 mjModel *m;
 { std::lock_guard<std::mutex> lock(loading); m=mj_loadXML(xml,nullptr,msg,512); }
 assert(m&&m->nu==n&&m->nv==n+6&&m->nq==n+7&&m->opt.timestep==.005&&m->opt.cone==mjCONE_ELLIPTIC&&mj_version()==4002000&&sizeof(mjtNum)==8);
 auto a=mj_makeData(m),b=mj_makeData(m);
 for(auto d:{a,b}){mj_setConst(m,d);mj_resetData(m,d);mj_forward(m,d);assert(d->ncon==0);}
 int count=0;
 double gx=targets[0],gy=targets[1];
 auto range=[&](){return std::hypot(gx-a->qpos[0],gy-a->qpos[1]);};
 for(int t=0;t<16500;t++){
  double old=range();
  for(int j=0;j<n;j++){
   bool broken=t>=3000&&t<15000&&(mask&(1<<j));
   m->dof_damping[6+j]=broken?10:.36;
   m->actuator_gear[j*6]=broken?0:1;
   a->ctrl[j]=t?action[(t-1)*n+j]*.68f:0.;
   b->ctrl[j]=a->ctrl[j]+(broken?jitter[t*n+j]:0.);
   if(broken)assert(a->ctrl[j]!=b->ctrl[j]);
  }
  for(auto d:{a,b})std::copy_n(wind+3*t,3,d->xfrc_applied+6);
  for(int k=0;k<4;k++){
   mj_step(m,a);mj_step(m,b);
   assert(!memcmp(a->qpos,b->qpos,sizeof(double)*m->nq)&&!memcmp(a->qvel,b->qvel,sizeof(double)*m->nv));
   for(int j=0;j<a->ncon;j++)audit[0]=std::max(audit[0],-1000*a->contact[j].dist);
   if(t>=3000&&t<15000){
    for(int j=0;j<n;j++)if((mask>>j)&1){
     assert(m->actuator_gear[6*j]==0 && m->dof_damping[6+j]==10);
     for(auto d:{a,b})assert(d->qfrc_actuator[6+j]==0);
     audit[1]++;
    }
   }
   audit[2]++;
  }
  double dist=range();
  *metrics++=(old-dist)*50;*metrics++=a->xmat[17];*metrics++=dist<.22;
  if(dist<.22){
   assert(++count<2048);
   gx=a->qpos[0]+targets[count*2];gy=a->qpos[1]+targets[count*2+1];
  }
  state=std::copy_n(a->qpos,m->nq,state);state=std::copy_n(a->qvel,m->nv,state);
 }
 for(auto d:{a,b}){
  assert(std::abs(d->time-330)<1e-6);
  for(int i=0;i<mjNWARNING;i++)assert(!d->warning[i].number);
  mj_deleteData(d);
 }
 mj_deleteModel(m);
}
