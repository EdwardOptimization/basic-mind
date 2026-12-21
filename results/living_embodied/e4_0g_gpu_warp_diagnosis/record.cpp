#if MOTOR_COUNT==8
#define MODEL_PATH "raw/quad.xml"
#define NET_PATH "raw/net.bin"
#else
#define MODEL_PATH "raw/crawler.xml"
#define NET_PATH "raw/crawler.bin"
#endif
#include "world.hpp"
extern "C" void record(int mask,double* gene,double* wx,double* goals,F* noise,double* buf) {
 World w(mj_copyModel(nullptr,orig),goals);
 Brain brain(gene);
 auto m=w.m;auto d=w.d;
 for(int t=0;t<1500;t++){
  auto p=wx+t*(D+3);
  F x[D],u[N],base[N];
  w.obs(x,p);
  brain.action(net,x,noise+t*N*J,false,u,base);
  double old=w.dist();
  for(int i=0;i<N;i++){
   d->ctrl[i]=w.prev[i]*.68f;
   m->actuator_gear[6*i]=(mask>>i)&1?0:1;
   m->dof_damping[6+i]=(mask>>i)&1?10:.36;
   w.prev[i]=u[i];
  }
  for(int j=0;j<3;j++) d->xfrc_applied[6+j]=F(p[D+j]);
  for(int k=0;k<4;k++){
   auto write=[&](const double* a,int len){buf=copy_n(a,len,buf);};
   write(d->ctrl,N);write(d->xfrc_applied+6,3);
   write(d->qpos,N+7);write(d->qvel,N+6);write(d->qacc_warmstart,N+6);
   *buf++=w.gx;*buf++=w.gy;
   mj_step(m,d);
   write(d->qpos,N+7);write(d->qvel,N+6);write(d->qfrc_actuator+6,N);
   *buf++=d->subtree_com[5];*buf++=d->ncon;*buf++=d->nefc;*buf++=d->solver_niter[0];
  }
  double dist=w.dist();
  if(dist<.22)w.spawn();
  brain.update((old-dist)*50,true);
 }
 mj_deleteModel(m);
}
