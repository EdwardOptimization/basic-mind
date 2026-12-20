#include "core.h"
#include <mujoco/mujoco.h>
#include <chrono>
#include <algorithm>
#include <cstring>
using Clock=std::chrono::steady_clock;
static void pca(State&s,const float*h){
 int t=s.t;float x[N];
 for(int j=0;j<N;j++){
  if(t<3000)s.mu[j]+=1.f/(1+t)*(h[j]-s.mu[j]);
  x[j]=h[j]-s.mu[j];
 }
 if(!t||(t>=3000&&!s.active))return;
 for(int k=0;k<K && k<t;k++){
  float*v=s.q[k],n=s.ev[k],dot=0;
  if(t<3000){
   for(int j=0;j<N;j++)dot+=x[j]*v[j];
   float lr=1.f/(t-k),a=t==k+1?1.f:dot/fmaxf(n,1e-7f);
   n=0;
   for(int j=0;j<N;j++){v[j]=(1-lr)*v[j]+lr*x[j]*a;n+=v[j]*v[j];}
   s.ev[k]=n=sqrtf(n);
  }
  float z=0;
  for(int j=0;j<N;j++)z+=x[j]*(v[j]/fmaxf(n,1e-7f));
  s.z[k]=clip(z/sqrtf(n+.0001f),3.f);
  for(int j=0;j<N;j++)x[j]-=z*(v[j]/fmaxf(n,1e-7f));
 }
}
static void layer(const float*&w,float*x,int k,float*y,int n,bool act){
 for(int i=0;i<n;i++){
  float a=0;
  #pragma omp simd reduction(+:a)
  for(int j=0;j<k;j++)a+=w[i*k+j]*x[j];
  a+=w[n*k+i];y[i]=act?tanhf(a):a;
 }
 w+=n*(k+1);
}
extern "C" int life(mjModel*m,mjData*d,const float*weights,const float*p,const float*env,const float*goals,int T,int mask,int mode,float*out,float*times,float*first,float*trace){
 State s{};Config c{0,mask,T==9250?8500:15000,mode};
 float x[46],l[N],h[N],y[38];
 for(int t=0;t<T;t++){
  auto begin=Clock::now();
  const float*w=weights;
  bool hurt=t>=3000&&t<c.end;
  for(int j=0;j<8;j++){
   d->ctrl[j]=s.prev[j]*.68;
   bool dead=hurt&&(mask>>j&1);
   m->actuator_gear[6*j]=dead?0:1;m->dof_damping[j+6]=dead?10:.36;
  }
  for(int j=0;j<3;j++)d->xfrc_applied[6+j]=env[38+j];
  observe(s,d->qpos,d->qvel,d->xquat+4,env,goals,x);
  detect(s,x,c);
  layer(w,x,38,l,128,true);layer(w,l,128,h,128,true);layer(w,h,128,y,8,false);
  pca(s,h);if(s.active)context(s);
  for(int j=0;j<8;j++)action(s,c,j,y,env,p,x);
  layer(w,x,46,l,64,true);layer(w,l,64,h,64,true);layer(w,h,64,y,38,false);
  for(int j=0;j<8;j++)s.expect[j]=x[8+j]+y[8+j]*w[8+j];
  auto mid=Clock::now();
  for(int i=0;i<4;i++){
   mj_step(m,d);
   if(hurt)for(int j=0;j<8;j++)if(mask>>j&1){
    if(m->actuator_gear[j*6]!=0||m->dof_damping[j+6]!=10||d->qfrc_actuator[j+6]!=0)return 1;
   }
  }
  auto post=Clock::now();
  float gx=s.gx,gy=s.gy,old=s.old;
  result(s,c,d->qpos,goals);
  for(int j=0;j<J;j++)update(s,c,j,p);
  auto finish=Clock::now();
  times[t*2]=std::chrono::duration<float,std::milli>(mid-begin+ (finish-post)).count();
  times[t*2+1]=std::chrono::duration<float,std::milli>(finish-begin).count();
  if(t==0){
   std::copy(x,x+46,first);
   std::copy(d->qpos,d->qpos+15,first+46);
  }
  float dx=gx-d->qpos[0],dy=gy-d->qpos[1];
  trace[t*5]=(old-sqrtf(dx*dx+dy*dy))*50;
  trace[t*5+1]=s.active;trace[t*5+2]=s.out[13];
  trace[t*5+3]=s.out[10];trace[t*5+4]=s.mod;
  env+=STR;
 }
 if(fabs(d->time-T*.02)>1.e-6)return 2;
 std::copy(s.out,s.out+NR,out);
 return 0;
}
extern "C" float parity(float *p,float*X,int n){
 float worst=0;
 for(int i=0;i<n;i++,X+=7){
  float a[3],b[3],z[3];
  neural(p,X[0],X[1],X[2],X[3],X[4],X[5],X[6],a);
  neural(p,-X[0],-X[1],-X[2],X[3],X[4],X[5],X[6],b);
  neural(p,0,0,0,X[3],X[4],X[5],X[6],z);
  for(int j=0;j<3;j++)worst=std::max(worst,std::max(fabsf(a[j]+b[j]),fabsf(z[j])));
  Syn syn{X[4],0,0,0};plastic(syn,p,X[3],X[5],X[6]);
  worst=std::max(worst,fabsf(syn.w-X[4]));
 }
 return worst;
}
