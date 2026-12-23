#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <cstring>
#include <cstdlib>
#include "meter.hpp"
extern "C" void fixture(const float* dna,int arm,int n,const float* a,const float* sense,double units,double external,double* out){
 Body b{};
 b.init(dna);
 for(int t=0;t<500;t++){
  R y[7+3*C];for(int j=0;j<7+3*n;j++)y[j]=(j<5+n?units:1)*sense[t*(7+3*n)+j];
  b.step(n,t,arm,true,true,y,a+32*t,a+32*t+5);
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
 int start=4200,width=2;
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<count;i++){
  const int* job=jobs+4*i;
  int mode=job[3];
  auto m=mj_copyModel(nullptr,model);
  auto d=mj_makeData(m);
  Body b{};Meter meter{};meter.rest=d->qpos[2];
  b.init(dna+88*job[0]);
  SHA256_CTX h;SHA256_Init(&h);
  for(int t=0;t<length;t++){
    const float* a=packets+(job[1]*length+t)*32;
    int cut=int(a[31]);
    if(!t||t==3000){
     if(!t){m->opt.gravity[0]=9.81*a[28];m->opt.gravity[1]=9.81*a[29];m->opt.gravity[2]=-9.81*a[30];}
     else std::memcpy(m->opt.gravity,model->opt.gravity,3*sizeof(R));
    }
    bool injury=mode!=6&&t>=start&&t<5700;
    if(mode==7&&!t)for(int c=0;c<n;c++)m->actuator_gear[6*c]=0;
    if(injury&&t==start)for(int c=cut;c<cut+width;c++){
      m->actuator_gear[6*c]=0;
      m->dof_damping[6+c]=10;
    }
    if(t==5700)for(int c=cut;c<cut+width;c++){
      m->actuator_gear[6*c]=model->actuator_gear[6*c];
      m->dof_damping[6+c]=model->dof_damping[6+c];
    }
    R y[7+3*C]={d->qvel[0],d->qvel[1],.20*d->qvel[5],meter.rest-d->qpos[2],d->qvel[2]};
    for(int c=0;c<n;c++){
      y[5+c]=d->qvel[6+c];y[5+n+c]=d->qfrc_constraint[6+c];y[5+2*n+c]=d->qpos[7+c];
    }
    imu(d->qpos,m->opt.gravity,y+5+3*n);
    if(record)for(int l=0;l<7+3*n;l++)record[t*(7+3*n)+l]=y[l];
    bool plastic=(t<3000||t>=start||((mode==6||mode==8)&&t>=4050))&&mode!=7&&mode!=2;
    bool learn=plastic&&mode!=3&&!(mode==1&&t>=start);
    float alternate[5]={-a[0],-a[1],-a[2],a[4],a[3]};
    R observed[7+3*C];
    for(int j=0;j<7+3*n;j++)observed[j]=y[j]*(mode==5&&j<5+n?2:1);
    float neutral[5]={};
    b.step(n,t,job[2]&&mode!=9,plastic,learn,observed,mode==4&&t>=3000?alternate:(mode==10&&t>=4050&&t<4200?neutral:a),a+5);
    if(trace){
      R *r=trace+12*(i*length+t);
      for(int j=0;j<5;j++){r[j]=b.pred[j];r[j+5]=b.y[j];}
      r[10]=b.surp;r[11]=norm2(b.act,n);
    }
    meter.add(b,t,n,a,d->qpos,y);
    if(t==5699)out[32*i+31]=meter.up/5700;
    for(int c=0;c<n;c++)d->ctrl[c]=(.68)*b.act[c];
    for(int s=0;s<4;s++){
     mj_step(m,d);
     if(t>=4050&&t<4200&&!d->ncon)out[32*i+26]+=.005;
     if(t>=5700)for(int c=cut;c<cut+width;c++)assert(m->actuator_gear[6*c]==model->actuator_gear[6*c]&&m->dof_damping[6+c]==model->dof_damping[6+c]);
     if(t==4199&&s==3)meter.after=d->qfrc_constraint[2]>0&&1-2*(sq(d->qpos[4])+sq(d->qpos[5]))>.5;
     if(mode==7||mode==2)for(int c=0;c<n;c++){
       if(mode==7)assert(d->qfrc_actuator[6+c]==0);
       assert(d->ctrl[c]==0);
     }
     if(injury)for(int c=cut;c<cut+width;c++){
       assert(d->qfrc_actuator[6+c]==0&&m->dof_damping[6+c]==10&&m->actuator_gear[c*6]==0);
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
  SHA256_Final(hashes+32*i,&h);meter.finish(out+32*i,length);
  mj_deleteData(d);mj_deleteModel(m);
 }
 mj_deleteModel(model);
}
