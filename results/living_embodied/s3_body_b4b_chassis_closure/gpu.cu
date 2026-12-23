#include "meter.hpp"
struct World{Body b;Meter m;int tick,cut;};
extern "C" int bytes(){return sizeof(World);}
struct Args{
 World *w;float *dna,*a;int *jobs;float *q,*v,*f,*gear,*damp;int *overflow;
 float *out,*fixture,*load; int *nc,*ne,*it;float *acc,*gravity;
 int n,steps,mode;
};
__global__ void control(Args a){
 int i=blockIdx.x,n=a.n;
 World& w=a.w[i];Body& b=w.b;
 __shared__ R in[7+3*C];
 __shared__ int now;
 ONE now=w.tick;
 SYNC;
 int t=now;
 const float* z=a.a+32*(a.jobs[2*i]*a.steps+t);
 
 int start=4200;
 if(!t)b.init(a.dna+88*i);
 ONE {
  if(a.fixture){for(int j=0;j<7+3*n;j++)in[j]=a.fixture[t*(7+3*n)+j];}
  else{
   float *v=a.v+i*(6+n),*q=a.q+i*(7+n);
   float *g=a.gravity+3*i;
   if(!t||t==3000){g[0]=9.81f*z[28];g[1]=9.81f*z[29];g[2]=-9.81f*z[30];}
   imu(q,g,in+5+3*n);
   if(!t)w.m.rest=q[2];in[0]=v[0];in[1]=v[1];in[2]=.20f*v[5];in[3]=w.m.rest-q[2];in[4]=v[2];
   for(int c=0;c<n;c++){in[5+c]=v[6+c];in[5+n+c]=a.load[i*(6+n)+6+c];in[5+2*n+c]=q[7+c];}
   if(!t&&a.mode==7)for(int c=0;c<n;c++)a.gear[(i*n+c)*6]=0;
   if(t==start){
    w.cut=int(z[31]);
    for(int c=w.cut;c<w.cut+2;c++){
      a.gear[(i*n+c)*6]=0;a.damp[i*(6+n)+6+c]=10;
    }
   }
  }
 }
 SYNC;
 bool plastic=(t<3000||t>=start)&&(a.fixture||a.mode==0);
 b.step(n,t,a.jobs[2*i+1],plastic,plastic,in,z,z+5);
 EACH(c,n){
  a.out[(a.fixture?i*a.steps+t:i)*n+c]=a.fixture?b.act[c]:.68f*b.act[c];
 }
 ONE {
   if(!a.fixture)w.m.add(b,t,n,z,a.q+i*(7+n),in);
   w.tick++;
 }
}
__global__ void check(Args a,int size,bool last){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=size)return;
 World& w=a.w[i];Meter& m=w.m;int n=a.n;
 if(last&&w.tick==4200)m.after=a.load[i*(6+n)+2]>0&&1-2*(sq(a.q[i*(n+7)+4])+sq(a.q[i*(n+7)+5]))>.5f;
 if(a.overflow[i])m.fail=1;
 m.nc=fmaxf(m.nc,a.nc[0]);m.ne=fmaxf(m.ne,a.ne[i]);m.it=fmaxf(m.it,a.it[i]);
 for(int c=0;c<n+6;c++){
    int k=i*(n+6)+c;
    if(!isfinite(a.acc[k])||!isfinite(a.v[k])||!isfinite(a.f[k])||!isfinite(a.q[i*(n+7)+c]))m.fail=1;
    if(a.mode==7&&a.f[k]!=0)m.fail=1;
 }
 if(!isfinite(a.q[i*(n+7)+n+6]))m.fail=1;
 if(w.tick>a.steps-1500){
   for(int j=0;j<2;j++){
    int c=w.cut+j;float x=a.f[i*(6+n)+6+c];
    if(a.damp[i*(6+n)+6+c]!=10||x!=0||a.gear[6*(i*n+c)]!=0)m.fail=1;
    m.peak=fmaxf(m.peak,fabsf(x));m.count++;
   }
 }
 if(last&&w.tick==a.steps)m.finish(a.out+i*32,a.steps);
}
extern "C" int launch(cudaStream_t s,int size,int op,World* w,float* dna,float* a,int* jobs,float* q,float* v,float* f,float* gear,float* damp,int* overflow,float* out,float* fixture,float* load,int* nc,int* ne,int* it,float* acc,float* gravity,int n,int steps,int mode){
 Args args{w,dna,a,jobs,q,v,f,gear,damp,overflow,out,fixture,load,nc,ne,it,acc,gravity,n,steps,mode};
 if(op==0)control<<<size,128,0,s>>>(args);
 else check<<<(size+127)/128,128,0,s>>>(args,size,op==2);
 return cudaGetLastError();
}
