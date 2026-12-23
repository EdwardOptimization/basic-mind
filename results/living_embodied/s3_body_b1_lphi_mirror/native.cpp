#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <cstring>
#include <cstdlib>
#include "meter.hpp"
extern "C" void fixture(const float* dna,int arm,int n,const float* a,const float* sense,double units,double external,double* out){
 Body b{};
 b.init(dna);
 for(int t=0;t<500;t++){
  R y[3+2*C];for(int j=0;j<3+2*n;j++)y[j]=units*sense[t*(3+2*n)+j];
  b.step(n,t,arm,true,true,y,a+32*t,a+32*t+3);
  std::memcpy(out+t*n,b.act,n*sizeof(R));
 }
}
extern "C" void run(const char* path,int count,int n,const float* dna,const float* packets,const int* jobs,int length,R* out,unsigned char* hashes,float* record){
 char msg[2048];
 mjModel* model=mj_loadXML(path,nullptr,msg,sizeof(msg));
 if(!model||model->nu!=n||n>C||model->opt.cone!=1||model->opt.timestep!=.005||mj_version()!=mjVERSION_HEADER||model->nv!=n+6)std::abort();
 for(int c=0;c<n;c++)if(model->jnt_dofadr[model->actuator_trnid[2*c]]!=6+c)std::abort();
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<count;i++){
  const int* j=jobs+4*i;
  int mode=j[3];
  auto m=mj_copyModel(nullptr,model);
  auto d=mj_makeData(m);
  Body b{};Meter meter{};
  b.init(dna+72*j[0]);
  SHA256_CTX h;SHA256_Init(&h);
  for(int t=0;t<length;t++){
    const float* a=packets+(j[1]*length+t)*32;
    int cut=int(a[31]);
    bool injury=mode!=6&&t>=2700&&t<4200;
    if(mode==7&&!t)for(int c=0;c<n;c++)m->actuator_gear[6*c]=0;
    if(mode!=6&&(t==2700||t==4200)){
      for(int c=cut;c<cut+2;c++){
        m->actuator_gear[6*c]=injury||mode==7?0:model->actuator_gear[6*c];
        m->dof_damping[6+c]=injury?10:model->dof_damping[6+c];
      }
    }
    R y[3+2*C]={d->qvel[0],d->qvel[1],d->qvel[5]};
    for(int c=0;c<n;c++){
      y[3+c]=d->qvel[6+c];y[3+n+c]=d->qfrc_actuator[6+c];
    }
    if(record&&t<500)for(int l=0;l<3+2*n;l++)record[t*(3+2*n)+l]=y[l];
    if(mode==4)for(int l=0;l<3+n;l++)y[l]*=2;
    float wrong[3]={a[2],a[0],a[1]};
    bool plastic=(t<1800||t>=2700)&&mode!=2&&mode!=7;
    bool learn=plastic&&!(mode==1&&t>=2700);
    b.step(n,t,j[2]&&mode!=5,plastic,learn,y,mode==3?wrong:a,a+3);
    for(int c=0;c<n;c++)d->ctrl[c]=b.act[c];
    for(int s=0;s<4;s++){
     mj_step(m,d);
     if(mode==7)for(int c=0;c<n;c++)if(d->qfrc_actuator[6+c]!=0)std::abort();
     if(injury)for(int c=cut;c<cut+2;c++){
       if(d->qfrc_actuator[6+c]!=0||m->actuator_gear[c*6]!=0||m->dof_damping[c+6]!=10)std::abort();
       meter.count++;
     }
     SHA256_Update(&h,d->qpos,m->nq*sizeof(R));SHA256_Update(&h,d->qvel,m->nv*sizeof(R));
     SHA256_Update(&h,d->qfrc_actuator,m->nv*sizeof(R));
     for(int l=0;l<mjNWARNING;l++)if(d->warning[l].number)meter.fail=1;
    }
    SHA256_Update(&h,d->ctrl,n*sizeof(R));
    R v[3]={d->qvel[0],d->qvel[1],d->qvel[5]};
    meter.add(b,t,n,a,v,1-2*(sq(d->qpos[4])+sq(d->qpos[5])));
  }
  SHA256_Update(&h,&b,sizeof(b));
  SHA256_Final(hashes+32*i,&h);meter.finish(out+32*i,length);
  mj_deleteData(d);mj_deleteModel(m);
 }
 mj_deleteModel(model);
}
