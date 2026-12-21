#include "paths.hpp"
#include "../e5_0_stage1_graduation_audit/world.hpp"
#include <random>
#include <cassert>
static_assert(sizeof(mjtNum)==8&&sizeof(F)==4);
extern "C" int collect(int count,const int* spec,const F*g,F* records,F* snaps,double* stats){
 int threads=0;
#pragma omp parallel num_threads(28)
 {
#pragma omp single
 threads=omp_get_num_threads();
#pragma omp for schedule(dynamic)
 for(int i=0;i<count;i++){
  auto s=spec+4*i;
  int seed=s[0],k=s[1],mask=s[2];
  assert(seed>=1001&&seed<=1032);
  seed_seq seq{seed,k,52};
  mt19937 rng(seq); normal_distribution<double> norm;
  double goals[4096],wx[D+3];
  for(int j=0;j<2048;j++){
   double angle=uniform_real_distribution<double>(-M_PI,M_PI)(rng);
   double l=uniform_real_distribution<double>(.6,1)(rng);
   goals[2*j]=cos(angle)*l;goals[2*j+1]=sin(angle)*l;
  }
  auto m=mj_copyModel(nullptr,orig);
  {
   World w(m,goals);Latent latent;Sensor sensor;
   F x[D],h[H],y[N],u[N],z[3],res[N]{},mean=0,fast=0,var=0;
   auto meta=stats+8*i;
   double torque=0;
   F amp=(k==0||k==1||k==6||k==7)?0:array<F,5>{.025,.09,.18,.32,.5}[(seed+k)%5];
   F rho=array<F,5>{.15,.65,.9,.96,.99}[(seed/5+k)%5];
   bool storm=k==1||k==7,hit=false;
   auto weather=[&](bool high){for(int j=0;j<D+3;j++)wx[j]=norm(rng)*(j<D?.0005:.2)*(high?10:1);};
   weather(false);w.obs(x,wx);
   for(int t=-400;t<800;t++){
    if(t==0&&k==5)for(int j=1;j<N;j+=2){
      m->actuator_gainprm[mjNGAIN*j]=4.8;
      m->actuator_biasprm[mjNBIAS*j+1]=-4.8;
    }
    if(t>=0&&t%32==0){
      F *p=snaps+(i*25+t/32)*(sizeof(Latent)/4+3*D+N+3);
      memcpy(p,&latent,sizeof latent);p+=sizeof(Latent)/4;
      for(auto src:{sensor.ex,sensor.err,sensor.mag}){copy_n(src,D,p);p+=D;}
      copy_n(sensor.response,N,p);p+=N; p[0]=mean;p[1]=fast;p[2]=var;
    }
    net.actor(x,h,y);latent.encode(h,z,false);sensor.step(x,net,g);
    for(int j=0;j<N;j++){
      if(t>=0)res[j]=rho*res[j]+sqrtf(1-rho*rho)*amp*norm(rng);
      u[j]=tanhf(y[j]+res[j]);
    }
    net.predict(x,u,sensor.ex);
    double v=w.step(u,t>=0?mask:0,wx+D,hit,torque);
    F td=F(v)-mean;
    mean+=g[17]*td;fast+=.06f*(F(v)-fast);var+=.03f*(td*td-var);
    F nx[D];weather(t>=-1&&storm);w.obs(nx,wx);
    if(t>=0){
      auto p=records+(i*800+t)*(2*D+H+3*N+3);
      copy_n(x,D,p);p+=D;copy_n(h,H,p);p+=H;
      for(auto src:{y,res,u}){copy_n(src,N,p);p+=N;}
      copy_n(nx,D,p);p+=D;p[0]=v;p[1]=w.d->xmat[17];p[2]=hit;
      meta[0]+=v;meta[1]+=hit;meta[2]+=p[1]>0;meta[3]=torque;meta[4]=amp;meta[5]=rho;meta[6]=w.sublow;meta[7]+=4*__builtin_popcount(mask);
    }
    copy_n(nx,D,x);
   }
   assert(torque==0&&abs(w.d->time-24)<1e-6);
  }
  mj_deleteModel(m);
 }
 }
 return threads;
}
