#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <functional>
#include <mujoco/mujoco.h>
using namespace std;
#include "core.hpp"
#include "world.hpp"
static_assert(sizeof(mjtNum)==8 && D==3*N+14);
static mjModel* model;
static Net net;
extern "C" void init(const char* xml,const char* bin){
 char err[1024];model=mj_loadXML(xml,nullptr,err,1024);
 assert(model && mj_version()==4002000 && model->nu==N && model->opt.cone==mjCONE_ELLIPTIC && model->opt.timestep==.005);
 FILE *f=fopen(bin,"rb");assert(f&&fread(&net,sizeof(net),1,f)==1&&fgetc(f)==EOF);fclose(f);
}
using Clock=chrono::steady_clock;
// row = speed, up, gate, update, difference, capture, latency ms, penetration,
//       actions, physical state (used to compute the per-life SHA256)
extern "C" void life(int arm,int mask,const double*gene,const double*wx,const double*goals,const float*noise,double*out,int poison,float*stim){
 auto m=mj_copyModel(nullptr,model);
 {
 World w(m,goals);auto d=w.d;assert(!d->ncon);
 Brain b(gene);
 for(int t=0;t<16500;++t){
  bool hurt=t>=3000&&t<15000,pure=hurt&&t>=13500;
  auto p=wx+t*(D+3);
  double tau[N],force[N];
  if(poison)for(int j=0;j<N;j++){
   tau[j]=d->qfrc_actuator[j+6];force[j]=d->actuator_force[j];
   d->qfrc_actuator[j+6]=1e9*(j+1)*(t+1);d->actuator_force[j]=-d->qfrc_actuator[j+6];
  }
  F x[D],u[N],base[N];w.obs(x,p);
  auto start=Clock::now();
  if(arm==2){
   F h[H],y[N];net.actor(x,h,y);
   for(int j=0;j<N;j++)u[j]=base[j]=tanhf(y[j]);
  }else b.action(net,x,noise+t*N*J,pure,u,base);
  auto elapsed=Clock::now()-start;
  if(poison)for(int j=0;j<N;j++){d->qfrc_actuator[j+6]=tau[j];d->actuator_force[j]=force[j];}
  double before=w.dist(),pen=0;
  for(int j=0;j<N;j++){
   bool dead=hurt&&((mask>>j)&1);
   m->actuator_gear[6*j]=dead?0:1;m->dof_damping[j+6]=dead?10:.36;
   d->ctrl[j]=.68f*w.prev[j];w.prev[j]=u[j];
  }
  copy_n(p+D,3,d->xfrc_applied+6);
  for(int k=0;k<4;k++){
   mj_step(m,d);
   for(int j=0;j<d->ncon;j++)pen=max(pen,-d->contact[j].dist);
   if(hurt)for(int j=0;j<N;j++)if(mask>>j&1)assert(d->qfrc_actuator[j+6]==0.);
  }
  double after=w.dist(),v=(before-after)*50;
  bool hit=after<.22;if(hit){assert(w.spawned<2048);w.spawn();}
  start=Clock::now();
  if(!pure)b.update(v,arm==0);
  elapsed+=Clock::now()-start;
  out[0]=v;out[1]=d->xmat[17];out[2]=b.gate;out[3]=!pure&&arm==0&&b.gate>0;
  out[4]=memcmp(u,base,sizeof(u))!=0;out[5]=hit;out[6]=chrono::duration<double,milli>(elapsed).count();out[7]=pen*1000;
  copy_n(u,N,out+8);copy_n(d->qpos,m->nq,out+8+N);copy_n(d->qvel,m->nv,out+8+N+m->nq);
  out+=8+N+m->nq+m->nv;
  if(stim){copy_n(x,D,stim);stim[D]=v;stim+=D+1;}
 }
 assert(abs(d->time-330)<1e-6);
 for(int i=0;i<mjNWARNING;i++)assert(!d->warning[i].number);
 }
 mj_deleteModel(m);
}
extern "C" void odd(int n,const double*g,const F*in,F*out){
 Brain b(g);
 for(int i=0;i<n;i++,in+=5,out+=3){
  auto c=delta({in[0],in[1],in[2]},in[3],in[4],b.g);
  out[0]=c.w;out[1]=c.s;out[2]=c.t;
 }
}
#if N_ACT == 8
#include "quad_check.hpp"
#endif
