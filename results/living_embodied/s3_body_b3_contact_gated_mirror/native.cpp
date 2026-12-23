#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <cstring>
#include <cstdlib>
#include "meter.hpp"
extern "C" void fixture(const float* dna,int arm,int n,const float* a,const float* sense,double units,double external,double* out){
 Body b{};
 b.init(dna);
 for(int t=0;t<500;t++){
  R y[3+3*C];for(int j=0;j<3+3*n;j++)y[j]=units*sense[t*(3+3*n)+j];
  b.step(n,t,arm,true,true,y,a+32*t,a+32*t+3);
  std::memcpy(out+t*n,b.act,n*sizeof(R));
 }
}
#include <algorithm>
#include <cassert>
static_assert(sizeof(mjtNum)==8&&mjVERSION_HEADER==4002000);
extern "C" void run(const char* path,int count,int n,const float* dna,const float* packets,const int* jobs,int length,R* out,unsigned char* hashes,float* record,double* trace){
 char msg[2048];
 mjModel* model=mj_loadXML(path,nullptr,msg,sizeof(msg));
 assert(model&&model->nu==n&&n<=C&&model->opt.cone==1&&model->opt.timestep==.005&&mj_version()==mjVERSION_HEADER&&model->nv==n+6&&model->opt.solver==2);
 model->opt.iterations=24;
 for(int c=0;c<n;c++)assert(model->jnt_dofadr[model->actuator_trnid[2*c]]==6+c);
 bool hand=n>=16;
 int start=hand?1800:1950,width=hand?4:2;
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<count;i++){
  const int* job=jobs+4*i;
  int mode=job[3];
  auto m=mj_copyModel(nullptr,model);
  auto d=mj_makeData(m);
  Body b{};Meter meter{};
  b.init(dna+76*job[0]);
  SHA256_CTX h;SHA256_Init(&h);
  for(int t=0;t<length;t++){
    const float* a=packets+(job[1]*length+t)*32;
    int cut=int(a[31]);
    bool injury=mode!=6&&t>=start;
    if(mode==7&&!t)for(int c=0;c<n;c++)m->actuator_gear[6*c]=0;
    if(injury&&t==start)for(int c=cut;c<cut+width;c++){
      m->actuator_gear[6*c]=0;
      if(!hand)m->dof_damping[6+c]=10;
    }
    R y[3+3*C];velocity(hand,d->qpos,d->qvel,y);
    for(int c=0;c<n;c++){
      y[3+c]=d->qvel[6+c];y[3+n+c]=d->qfrc_constraint[6+c];y[3+2*n+c]=d->qpos[7+c];
    }
    if(record)for(int l=0;l<3+3*n;l++)record[t*(3+3*n)+l]=y[l];
    bool plastic=(t<1200||t>=start||mode==6||mode==8)&&mode!=2&&mode!=7;
    b.step(n,t,job[2],plastic,plastic,y,a,a+3);
    if(trace){
      R *r=trace+8*(i*length+t);
      for(int j=0;j<3;j++){r[j]=b.pred[j];r[j+3]=b.y[j];}
      r[6]=b.surp;r[7]=norm2(b.act,n);
    }
    meter.add(b,t,n,a,d->qpos,y);
    for(int c=0;c<n;c++)d->ctrl[c]=(hand?.32:.68)*b.act[c];
    for(int s=0;s<4;s++){
     mj_step(m,d);
     if(mode==7||mode==2)for(int c=0;c<n;c++){
       if(mode==7)assert(d->qfrc_actuator[6+c]==0);
       assert(d->ctrl[c]==0);
     }
     if(injury)for(int c=cut;c<cut+width;c++){
       assert(d->qfrc_actuator[6+c]==0&&m->actuator_gear[c*6]==0);
       meter.count++;
     }
     meter.nc=std::max(meter.nc,R(d->ncon));meter.ne=std::max(meter.ne,R(d->nefc));
     for(int j=0;j<d->nisland;j++)meter.it=std::max(meter.it,R(d->solver_niter[j]));
     SHA256_Update(&h,d->qpos,m->nq*sizeof(R));SHA256_Update(&h,d->qvel,m->nv*sizeof(R));
     SHA256_Update(&h,d->qfrc_actuator,m->nv*sizeof(R));
     for(int l=0;l<mjNWARNING;l++)if(d->warning[l].number)meter.fail=1;
    }
    SHA256_Update(&h,d->ctrl,n*sizeof(R));
  }
  SHA256_Update(&h,&b,sizeof(b));
  SHA256_Final(hashes+32*i,&h);meter.finish(out+32*i,length,hand);
  mj_deleteData(d);mj_deleteModel(m);
 }
 mj_deleteModel(model);
}
