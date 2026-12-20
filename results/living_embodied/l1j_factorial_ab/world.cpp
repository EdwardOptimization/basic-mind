#include "brain.hpp"
#include <mujoco/mujoco.h>
#include <omp.h>
#include <chrono>
#include <vector>
constexpr int T=16500,K=24;
using Clock=std::chrono::steady_clock;
struct Stream{double goal[T][2],wind[T][3];float sensor[T][38],ou[T][40];};
extern "C" void batch(int N,int threads,const Model*model,const Stream**streams,const int*cfg,const float*genes,double*out,double*trace){
 char msg[1024];
 mjModel* templ=mj_loadXML("raw/quad.xml",nullptr,msg,sizeof(msg));if(!templ)abort();
 #pragma omp parallel num_threads(threads)
 {
 mjModel*m=mj_copyModel(nullptr,templ);mjData*d=mj_makeData(m);
 #pragma omp for schedule(dynamic)
 for(int l=0;l<N;l++){
  auto &s=*streams[l];auto p=cfg+l*6;
  int mask=p[0],mode=p[1]; bool dual=p[2],learn=mode==0,explore=mode!=2;
  Brain b; Genes g(genes+l*D);
  for(int i=0;i<8;i++){m->actuator_gear[6*i]=1;m->dof_damping[6+i]=.36;}
  mj_setConst(m,d);mj_resetData(m,d);mj_forward(m,d);
  double gx=s.goal[0][0],gy=s.goal[0][1],energy=90;
  float prev[8]{},v=0;double*o=out+l*K;int ng=0;
  std::vector<double>times;times.reserve(T);
  for(int t=0;t<T;t++){
   bool inj=t>=3000&&t<15000,pure=t>=13500&&inj;
   double*R=d->xmat+9,*pos=d->qpos,*vel=d->qvel;
   double dx=gx-pos[0],dy=gy-pos[1],old=hypot(dx,dy),angle=atan2(dy,dx)-atan2(R[3],R[0]);
   float x[38],u[8],a[8];
   for(int i=0;i<8;i++){x[i]=pos[7+i];x[8+i]=vel[6+i]*.05;x[16+i]=prev[i];}
   x[24]=R[8];
   for(int i=0;i<3;i++){
    x[25+i]=-R[6+i];x[28+i]=vel[3+i]*.2;
    x[31+i]=R[i]*vel[0]+R[3+i]*vel[1]+R[6+i]*vel[2];
   }
   x[34]=pos[2];x[35]=cos(angle);x[36]=sin(angle);x[37]=std::min(2.,old);
   for(int i=0;i<38;i++)x[i]+=s.sensor[t][i];
   float w0[40],c0[40];memcpy(w0,b.w,sizeof(w0));memcpy(c0,b.c,sizeof(c0));
   auto start=Clock::now();
   b.tick(*model,g,dual,learn,explore,pure,x,v,s.ou[t],u,a);
   if(trace)times.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
   bool diff=memcmp(u,a,sizeof(a)),changed=memcmp(w0,b.w,sizeof(w0))||memcmp(c0,b.c,sizeof(c0));
   o[7]+=t<1500&&changed;o[8]+=t<1500&&diff;o[9]+=t>=1500&&t<3000&&(b.mod>0||diff||changed);
   if(t>=15000&&(diff||changed||b.mod>0))o[10]=(t-14999)*20;
   o[11]+=b.mod==0&&diff;o[12]+=pure&&changed;o[13]+=inj&&b.mod>0;
   for(int i=0;i<8;i++){
    bool disabled=inj&&(mask>>i&1);
    m->actuator_gear[6*i]=disabled?0:1;m->dof_damping[6+i]=disabled?10:.36;
    d->ctrl[i]=p[3]&&disabled?s.ou[t][i]*11.:prev[i]*.68f;
    prev[i]=u[i];
   }
   memcpy(d->xfrc_applied+6,s.wind[t],24);
   for(int h=0;h<4;h++){
    mj_step(m,d);
    if(inj)for(int i=0;i<8;i++)if(mask>>i&1){
      o[14]=std::max(o[14],abs(d->qfrc_actuator[i+6]));o[15]++;
    }
    if(R[8]<=0){o[16]=1;if(t<1500)o[17]=1;}
   }
   double next=hypot(gx-pos[0],gy-pos[1]),speed=(old-next)*50000;
   v=speed*.001;bool caught=next<.22;
   if(caught){ng++;gx=pos[0]+s.goal[ng][0];gy=pos[1]+s.goal[ng][1];}
   if(t<1500)o[0]+=speed/1500;
   if(t>=4500&&t<6000)o[1]+=speed/1500;
   if(t>=12000&&inj)o[2]+=speed/3000;
   if(pure)o[3]+=speed/1500;
   if(inj){
    o[4]+=caught;o[5]+=speed/12000;
    energy-=.02;energy+=caught*25;
    if(energy>0&&o[6]==t-3000)o[6]++;
   }
   if(trace){
    double*z=trace+(l*T+t)*24;z[0]=speed;z[1]=b.mod;z[2]=caught;z[3]=R[8];
    z[4]=changed;z[5]=diff;z[6]=pos[0];z[7]=pos[1];
    for(int i=0;i<8;i++){z[8+i]=u[i];z[16+i]=b.r[i];}
   }
  }
  if(trace){std::sort(times.begin(),times.end());o[18]=times[16335];}
  for(int j=0;j<40;j++)o[19]+=b.w[j]*b.w[j];
 }
 mj_deleteData(d);mj_deleteModel(m);
 }
 mj_deleteModel(templ);
}
