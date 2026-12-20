#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <random>
#include <chrono>
#include <cstring>
#include <cassert>
using namespace std;
using MV=void(*)(int,int,long,long,float,const float*,long,const float*,long,float,float*,long);
struct Loop{int (*f)(void*,char**,long*,long*,void*);void *ctx,*aux;};
static MV mv;
static Loop* loop;
static float* actor;
static float* pred;
static float* scale;
extern "C" void init(float *p,MV m,Loop* l){
 actor=p; pred=p+128*39+128*129+8*129;scale=pred+64*47+64*65+38*65;mv=m;loop=l;
}
void squash(float *x,long n){
 char* a[]={(char*)x,(char*)x};long strides[]={4,4};
 loop->f(loop->ctx,a,&n,strides,loop->aux);
}
void layer(const float*& p,const float*x,int n,float*y,int m,bool act){
 mv(101,111,m,n,1,p,n,x,1,0,y,1);p+=m*n;
 for(int i=0;i<m;i++)y[i]+=p[i];
 p+=m;
 if(act)squash(y,m);
}
extern "C" void runnet(float*x,float*h,float*y,bool policy){
 const float*p=policy?actor:pred;
 float z[128];int d=policy?128:64;
 layer(p,x,policy?38:46,z,d,true);
 layer(p,z,d,h,d,true);
 layer(p,h,d,y,policy?8:38,false);
}
double sq(double x){return x*x;}
double smooth(double x){x=clamp(x,0.,1.);return x*x*(3-2*x);}
struct Projection {
 double mean[128]{}, q[3][128]{}, var[3]{}, mass=0,energy=0,captured=0;
 int n=0;
 void observe(float*h,double*z,bool learn){
  double x[128],total=0;
  if(learn)n++;
  for(int j=0;j<128;j++){
   double delta=h[j]-mean[j];
   if(learn)mean[j]+=delta/n;
   x[j]=h[j]-mean[j];total+=sq(x[j]);
  }
  if(learn)energy+=total;
  for(int k=0;k<3;k++){
   double y=0;for(int j=0;j<128;j++)y+=q[k][j]*x[j];
   if(learn){
    captured+=y*y;
    double alpha=1./min(n,650);
    double w[128],norm=1.e-24;
    for(int j=0;j<128;j++)w[j]=(1-alpha)*var[k]*q[k][j]+alpha*x[j]*(var[k]>1.e-8?y:(n>=k+2?1.:0.));
    for(int i=0;i<k;i++){
     double dot=0;for(int j=0;j<128;j++)dot+=q[i][j]*w[j];
     for(int j=0;j<128;j++)w[j]-=dot*q[i][j];
    }
    for(double a:w)norm+=a*a;
    var[k]=sqrt(norm);
    for(int j=0;j<128;j++)q[k][j]=w[j]/var[k];
    y=0;for(int j=0;j<128;j++)y+=q[k][j]*x[j];
   }
   z[k]=clamp(y/sqrt(.01+var[k]),-3.,3.);
   for(int j=0;j<128;j++)x[j]-=q[k][j]*y;
  }
 }
};
struct Surprise{
 float expected[38]{};
 double state[38]{},level=0;
 bool ready=false;
 void sense(float*x){
  if(!ready)return;
  level=0;
  for(int j=0;j<38;j++){
   double err=abs(expected[j]-x[j])/scale[j], amp=abs(x[j])/scale[j];
   state[j]=clamp(.985*state[j]/(1+3.8*amp)+min(1.,err)-.10-2.4*amp,0.,5.);
   level=max(level,state[j]);
  }
 }
 void forecast(float*x,float*u){
  float in[46],h[64];
  copy_n(x,38,in);copy_n(u,8,in+38);
  runnet(in,h,expected,false);
  for(int i=0;i<38;i++)expected[i]=x[i]+expected[i]*scale[i];
  ready=true;
 }
};
struct Brain {
 Projection Q;
 Surprise S;
 double w[40]{},e[40]{},ou[40]{},pre[40]{},base=0,progress=0,g=0,sig=0,tau=0,eta=0;
 bool frozen=false,changing=false;
 float base_u[8]{};
 const float* p;
 int mode,arm;
 mt19937 rng;normal_distribution<double> normal;
 Brain(const float* genes,int method,int a,int seed):p(genes),mode(method),arm(a),rng(seed){}
 double f(int j)const{return tanh(p[j]);}
 void act(float*x,float*u,bool probe){
  float h[128],y[8];runnet(x,h,y,true);
  copy_n(y,8,base_u);squash(base_u,8);copy_n(base_u,8,u);
  S.sense(x);
  double on=3.3+.27*f(0),off=.82+.15*f(1);
  double a=clamp(S.level/on,0.,1.),b=tanh(6*progress);
  g=smooth((S.level-(on+g*(off-on)))/(.52+.25*f(2)));
  frozen|=g>0;
  double z[3];
  if(!frozen||g>0)Q.observe(h,z,!frozen);
  sig=0;
  if(g>0&&arm!=3){
   sig=probe?0:(mode?.24:.13)*exp(.65*f(3)+.3*a*f(4)-(1.1+.9*f(5))*b);
   tau=.4+.6*smooth(.5+.38*f(6)+.21*f(7)*a+.35*f(8)*b);
   double rho=exp(-.02/tau);
   if(!probe)for(int i=0;i<(mode?8:40);i++)ou[i]=rho*ou[i]+sqrt(1-rho*rho)*normal(rng);
   for(int i=0;i<8;i++){
    double d=mode?sig*ou[i]:0;
    for(int j=0;j<5;j++){
     int l=i*5+j;
     pre[l]=j<3?z[j]:(j==3?1.:base_u[i]);
     d+=pre[l]*(w[l]+(mode?0:sig*ou[l]));
    }
    u[i]=y[i]+g*d;
   }
   squash(u,8);
  }
  S.forecast(x,u);
 }
 double local(double delta,double trace,double feature,double weight)const{
  double r=delta*trace;
  return r*(1+.75*f(16)*tanh(abs(delta)*6)+.5*f(17)*tanh(abs(trace))+.4*f(18)*tanh(abs(feature))+.3*f(19)*tanh(abs(weight)*4));
 }
 void update(double v,bool probe){
  changing=false;
  if(g<=0||probe||arm==3)return;
  double delta=v-base;
  base+=.004*exp(1.4*f(9))*delta;
  progress+=.002*exp(1.1*f(10))*(v-progress);
  if(arm==1)return;
  double b=tanh(progress*6);
  eta=.006*exp(1.15*f(11)+.5*f(12)*tanh(S.level/5)-(1+.95*f(13))*b);
  double decay=.15*exp(1.25*f(14)+.3*f(15)*b);
  double lim=.85+.35*f(20);
  for(int l=0;l<40;l++){
   double xi=mode?ou[l/5]*pre[l]:ou[l];
   e[l]+=decay*(xi-e[l]);
   double rate=eta*g*exp(.6*f(21+l%5));
   double dw=rate*local(delta,e[l],pre[l],w[l]);
   double next=clamp(w[l]+dw,-lim,lim);
   changing|=next!=w[l]; w[l]=next;
  }
 }
};
struct World{
 mjModel*m;mjData*d;
 double gx,gy;
 const double* goals;
 int caps=0;
 float last[8]{};
 World(mjModel* src,const double* stream):m(mj_copyModel(nullptr,src)),d(mj_makeData(m)),goals(stream){
  mj_setConst(m,d);mj_resetData(m,d);mj_forward(m,d);spawn();
 }
 ~World(){mj_deleteData(d);mj_deleteModel(m);}
 void spawn(){gx=d->qpos[0]+goals[2*caps];gy=d->qpos[1]+goals[2*caps+1];}
 double dist(){return sqrt(sq(gx-d->qpos[0])+sq(gy-d->qpos[1]));}
 void obs(float*x,const float*noise){
  double*R=d->xmat+9;
  for(int i=0;i<8;i++){x[i]=d->qpos[7+i];x[i+8]=d->qvel[6+i]*.05;x[i+16]=last[i];}
  x[24]=R[8];for(int j=0;j<3;j++){
   x[25+j]=-R[6+j];x[28+j]=d->qvel[3+j]*.2;
   x[31+j]=R[j]*d->qvel[0]+R[3+j]*d->qvel[1]+R[6+j]*d->qvel[2];
  }
  double a=atan2(gy-d->qpos[1],gx-d->qpos[0])-atan2(R[3],R[0]);
  x[34]=d->qpos[2];x[35]=cos(a);x[36]=sin(a);x[37]=min(2.,dist());
  for(int i=0;i<38;i++)x[i]+=noise[i];
 }
 double step(float*u,const double*force,int mask,double& torque){
  double old=dist();
  for(int i=0;i<8;i++){
   bool bad=mask&(1<<i);
   m->actuator_gear[6*i]=bad?0:1;m->dof_damping[6+i]=bad?10:.36;
   d->ctrl[i]=last[i]*.68;last[i]=u[i];
  }
  copy_n(force,3,d->xfrc_applied+6);
  for(int sub=0;sub<4;sub++){
   mj_step(m,d);
   for(int i=0;i<8;i++)if(mask&(1<<i))torque=max(torque,abs(d->qfrc_actuator[6+i]));
  }
  double now=dist();if(now<.22){caps++;spawn();}
  return (old-now)*50;
 }
};
using Clock=chrono::steady_clock;
double elapsed(Clock::time_point t){return chrono::duration<double,micro>(Clock::now()-t).count();}
extern "C" void batch(mjModel*src,int size,int workers,int end,int length,int probe,int mode,
 int* cfg,float*genes,float*weather,double*force,double*goals,double*out,double*logs){
 #pragma omp parallel for num_threads(workers) schedule(dynamic)
 for(int j=0;j<size;j++){
  int *q=cfg+4*j,s=q[0];
  World world(src,goals+2*length*s);
  Brain b(genes+26*j,mode,q[1],q[2]);
  double*r=out+j*24;
  for(int t=0;t<length;t++){
   bool test=t>=end-probe&&t<end,hit=t>=3000&&t<end;
   float x[38],u[8];world.obs(x,weather+38*(length*s+t));
   auto tick=Clock::now();b.act(x,u,test);double us=elapsed(tick);
   int old=world.caps;
   double v=world.step(u,force+3*(length*s+t),hit?q[3]:0,r[0]);
   tick=Clock::now();b.update(v,test);us+=elapsed(tick);
   int cap=world.caps-old;
   double up=world.d->xmat[17];
   if(t<1500){r[1]+=v;r[2]+=up>.7;r[3]+=b.changing;r[4]+=memcmp(u,b.base_u,32)!=0;r[5]=max(r[5],b.S.level);}
   if(t>=1500&&t<3000){r[6]+=b.g>0;r[7]=max(r[7],b.S.level);}
   if(hit){
    r[8]+=b.g>0;r[9]+=v;r[10]+=cap;
    if(t>=4500&&t<6000)r[11]+=v;
    if(t>=end-2*probe){r[12]+=v;r[13]+=cap;}
    if(test){r[14]+=v;r[15]+=cap;r[16]+=b.changing||b.sig!=0;}
   }
   if(t>=end&&b.g>0)r[17]=(t-end+1)*20;
   if(up<.0)r[18]=1;
   if(t==1499){r[19]=b.Q.captured/b.Q.energy;r[20]=b.Q.n;}
   r[21]+=!b.g&&memcmp(u,b.base_u,32)!=0;
   if(logs){
    double*z=logs+((long)j*length+t)*65;
    double row[]={v,up,double(cap),b.S.level,b.g,b.sig,b.tau,double(b.changing),us,world.d->qpos[0],world.d->qpos[1]};
    copy_n(row,11,z);copy_n(x,38,z+11);copy_n(u,8,z+49);copy_n(b.base_u,8,z+57);
   }
  }
  for(double w:b.w)r[22]+=w*w;
  r[23]=b.Q.n;
 }
}
