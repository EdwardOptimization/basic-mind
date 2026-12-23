#include <initializer_list>
#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <cstring>
#include <cstdlib>
#include "body.hpp"
extern "C" void birth(int seed,float* f){
 StreamBlockDNA g{};Rng rng(seed);
 StreamBlock<16,M> a{};
 a.init(g,M,rng);
 for(int i=0;i<M;i++)for(int j=0;j<D;j++)f[D*i+j]=a.W_ff[i][j];
}
extern "C" void fixture(const float* dna,const float* start,const float* a,const float* y,int k,int arm,double units,double external,double* out,unsigned char* hash){
 Brain b{};b.init(dna,start,64,k,arm);
 SHA256_CTX h;SHA256_Init(&h);
 for(int t=0;t<500;t++){
  R obs[21];for(int j=0;j<21;j++)obs[j]=y[t*21+j];
  b.step(a+F*t,obs,units);
  std::memcpy(out+t*k,b.act,k*sizeof(R));
  if(hash)SHA256_Update(&h,&b,sizeof(b));
 }
 if(hash)SHA256_Final(hash,&h);
}
extern "C" void run(const char* file,int count,int k,const float* dna,const float* start,const float* packet,const int* job,int length,int delay,R* out,unsigned char* hashes){
 char msg[2048];
 mjModel* model=mj_loadXML(file,nullptr,msg,2048);
 if(!model||model->nu!=k||model->opt.cone!=1||model->opt.timestep!=.005||mj_version()!=mjVERSION_HEADER)std::abort();
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<count;i++){
  const int* j=job+5*i;
  auto d=mj_makeData(model);
  Brain b{};Meter meter{};
  b.init(dna+154*j[0],start+M*D*j[1],j[2],k,j[3]);
  SHA256_CTX h;SHA256_Init(&h);
  for(int t=0;t<length;t++){
    const float* a=packet+(j[1]*length+t)*F;
    if(a[27])mj_resetData(model,d);
    R y[21];sense(d->qpos,d->qvel,k,y);
    b.step(a,y,j[4]==2?2:1);
    for(int c=0;c<k;c++)d->ctrl[c]=j[4]==3?0:b.act[c];
    for(int s=0;s<4;s++){
     mj_step(model,d);
     SHA256_Update(&h,d->qpos,(7+k)*sizeof(R));SHA256_Update(&h,d->qvel,(6+k)*sizeof(R));
    }
    SHA256_Update(&h,d->ctrl,k*sizeof(R));SHA256_Update(&h,b.h,b.n*sizeof(R));
    SHA256_Update(&h,&b.rel,sizeof(R));SHA256_Update(&h,&b.p,sizeof(R)*2);
    for(int l=0;l<mjNWARNING;l++)if(d->warning[l].number)meter.error=1;
    meter.add(a,b,d->qpos,d->qvel);
  }
  SHA256_Final(hashes+32*i,&h);
  meter.finish(out+24*i,length,delay);
  mj_deleteData(d);
 }
 mj_deleteModel(model);
}
extern "C" void profile(const float* dna,int arm,R* result){
 Brain b{};float f[M*D]{};b.init(dna,f,64,8,arm);
 for(int j=0;j<64;j++)result[j]=b.alpha[j];
 result[64]=b.g.g_shunt;
 int i=65;
 for(R x:{0.,.25,.5})for(R y:{-1.,0.,1.})for(R p:{-1.,0.,1.})result[i++]=b.g.pred_lr*b.g.eval_synapse(x,y,p,0);
}
