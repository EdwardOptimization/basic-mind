// Independent action-only replay: no controller headers or native World.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
extern "C" int play(int N,int mask,int jobs,int shadowed,const double *trace,const double *target,const double *wind,const float *shadow,double *errors){
 char err[1024];
 mjModel *m0=mj_loadXML(N==8?"raw/quad.xml":"raw/crawler.xml",nullptr,err,sizeof err);
 if(!m0||m0->nu!=N||mj_version()!=4002000||m0->opt.cone!=mjCONE_ELLIPTIC)return -1;
 int bad=0;
 #pragma omp parallel for num_threads(16) reduction(+:bad)
 for(int b=0;b<jobs;b++){
  mjModel *m=mj_copyModel(nullptr,m0);
  mjData *d=mj_makeData(m);mj_setConst(m,d);mj_resetData(m,d);mj_forward(m,d);
  auto goal=target+4096*(b);
  double gx=goal[0],gy=goal[1],*e=errors+5*b;
  int index=0;
  float previous[16]={};
  auto dist=[&](){return std::hypot(gx-d->qpos[0],gy-d->qpos[1]);};
  for(int t=0;t<16500;t++){
   const double *r=trace+(2*N+16)*(16500*b+t);
   bool hurt=t>=3000&&(N==6||t<15000);
   double before=dist();
   for(int i=0;i<N;i++){
    bool dead=hurt&&((mask>>i)&1);
    float u=previous[i];
    if(dead&&shadowed)u=shadow[((b)*16500+t)*N+i];
    d->ctrl[i]=u*.68f;
    previous[i]=r[16+i];
    m->dof_damping[6+i]=dead?10:.36;m->actuator_gear[6*i]=dead?0:1;
   }
   std::copy_n(wind+3*((b)*16500+t),3,d->xfrc_applied+6);
   for(int k=0;k<4;k++){
    mj_step(m,d);
    if(hurt)for(int i=6;i<6+N;i++)if((mask>>(i-6))&1){e[3]=std::max(e[3],std::abs(d->qfrc_actuator[i]));e[4]++;}
   }
   double after=dist();
   bool hit=after<.22;
   if(hit){
    if(++index>=2048){bad++;break;}
    gx=d->qpos[0]+goal[2*index];gy=d->qpos[1]+goal[2*index+1];
   }
   e[0]=std::max(e[0],std::abs((before-after)*50-r[0]));
   e[1]=std::max(e[1],std::abs(d->xmat[17]-r[2]));
   for(int k=0;k<3;k++)e[2]=std::max(e[2],std::abs(d->qpos[k]-r[9+k]));
   if(!std::isfinite(after)||hit!=bool(r[1])||std::max({e[0],e[1],e[2]})>=1e-8){bad++;break;}
  }
  mj_deleteData(d);mj_deleteModel(m);
 }
 mj_deleteModel(m0);return bad;
}
