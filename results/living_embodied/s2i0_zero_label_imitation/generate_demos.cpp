#include "world.hpp"
#include <random>
extern "C" void record(int seed, float *stream, double *audit){
 char err[1024]{};
 World w(mj_loadXML("raw/quad.xml",nullptr,err,1024),nullptr);
 auto m=w.m;
 assert(mj_version()==4002000 && m->nu==8 && m->opt.cone==1 && m->opt.solver==2 && m->opt.iterations==12 && m->opt.timestep==.005);
 const double pi=acos(-1.);
 mt19937 rng(seed);
 double phi=2*pi*rng()/rng.max();
 const bool test=seed>7900;
 const int idx=seed-(test?7901:7001), k=idx%(test?2:3), family=idx/(test?2:3);
 assert(idx>=0 && family<4);
 const double hz=2.5+.14*k+(test?.07:0),hip=.75,knee=.55,phase=-pi/2,bias=family==3?.4:.18;
 double zero[50]{},torque=0; bool cap;
 for(int t=0;t<500;t++){
  double s=t/50., p=2*pi*hz*s+phi;
  F x[50],u[8];
  w.obs(x,zero);
  for(int j=0;j<3;j++)stream[3*t+j]=x[24+(j==2?6:7+j)];
  double v=0,r=0,gain=1;
  if(family==0){
    v=.54;
    r=.44*sin(2*pi*(test?.235+.095*k:.13+.06*k)*s+.9*k)+(test?(k?-.11:.12):0.);
  }else if(family==1){
    v=.38+.045*k;
    r=(test?-1:1)*(.58-.05*k)*tanh(((test?3.7+2.6*k:4.5+.5*k)-s)/.47);
  }else if(family==2){
    double brake=.5*(1-tanh((s-3.6)/.075)), restart=.5*(1+tanh((s-6.2)/.09));
    gain=brake+restart;
    v=(test&&!k?-1.:1.)*(.9-.06*k)*(brake-(test&&k?0.:1.)*restart);
    if(test&&k)r=.87*restart;
  }else{
    r=(k==1?-1:1)*(test?(.57+.31*s/10.):(k==2?.90:.87));
    v=test?.075*s/10.:(k==2?0.:.085-.02*k);
  }
  for(int j=0;j<4;j++){
    double side=(j&1)?1:-1;
    double a=p+((j==0||j==3)?pi:0.);
    u[2*j]=hip*(v-side*r)*sin(a);
    u[2*j+1]=side*(bias+knee*gain*sin(a+phase));
  }
  w.step(u,0,zero,cap,torque);
 }
 audit[0]=w.sublow;audit[1]=0;
 for(auto &z:w.d->warning)audit[1]+=z.number;
 assert(w.steps==2000);
}
