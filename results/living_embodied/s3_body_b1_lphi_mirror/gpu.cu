#include "meter.hpp"
struct World{Body b;Meter m;int tick,cut;};
extern "C" int bytes(){return sizeof(World);}
struct Args{
 World* w;float *dna,*a;int *jobs;float *q,*v,*f,*gear,*damp;int *overflow;
 float *out,*fixture;int n,steps,mode;
};
__global__ void control(Args a){
 int i=blockIdx.x,n=a.n;
 World& w=a.w[i];Body& b=w.b;
 __shared__ R in[3+2*C];
 __shared__ int now;
 ONE now=w.tick;
 SYNC;
 int t=now;
 const float* z=a.a+32*(a.jobs[2*i]*a.steps+t);
 if(!t)b.init(a.dna+72*i);
 ONE {
  if(a.fixture){for(int j=0;j<3+2*n;j++)in[j]=a.fixture[t*(3+2*n)+j];}
  else{
   float* v=a.v+i*(6+n);
   in[0]=v[0];in[1]=v[1];in[2]=v[5];
   for(int c=0;c<n;c++){in[3+c]=v[6+c];in[3+n+c]=a.f[i*(6+n)+6+c];}
   if(t==2700&&a.mode!=3){
    w.cut=int(z[31]);
    for(int c=w.cut;c<w.cut+2;c++){
      a.gear[(i*n+c)*6]=0;a.damp[i*(6+n)+6+c]=10;
    }
   }
  }
 }
 SYNC;
 bool plastic=t<1800||t>=2700;
 b.step(n,t,a.jobs[2*i+1],plastic,plastic,in,z,z+3);
 EACH(c,n){
  if(a.mode==2)b.act[c]=0;
  a.out[(a.fixture?i*a.steps+t:i)*n+c]=b.act[c];
 }
 ONE w.tick++;
}
__global__ void check(Args a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=a.steps)return;
 World& w=a.w[i];
 if(a.overflow[i])w.m.fail=1;
 if(w.tick>2700&&a.mode!=3){
   for(int j=0;j<2;j++){
    int c=w.cut+j;float x=a.f[i*(6+a.n)+6+c];
    if(x!=0||a.gear[6*(i*a.n+c)]!=0||a.damp[i*(6+a.n)+6+c]!=10)w.m.fail=1;
    if(fabsf(x)>w.m.peak)w.m.peak=fabsf(x);
    w.m.count++;
   }
 }
}
__global__ void measure(Args a){
 int i=blockIdx.x,n=a.n;
 World& w=a.w[i];
 float* q=a.q+i*(7+n);float* v=a.v+i*(6+n);
 R y[]={v[0],v[1],v[5]};
 w.m.add(w.b,w.tick-1,n,a.a+32*(a.jobs[2*i]*a.steps+w.tick-1),y,1-2*(sq(q[4])+sq(q[5])));
 if(w.tick==a.steps)w.m.finish(a.out+i*32,a.steps);
}
extern "C" int launch(cudaStream_t s,int size,int op,World* w,float* dna,float* a,int* jobs,float* q,float* v,float* f,float* gear,float* damp,int* overflow,float* out,float* fixture,int n,int steps,int mode){
 Args args{w,dna,a,jobs,q,v,f,gear,damp,overflow,out,fixture,n,steps,mode};
 if(op==0)control<<<size,96,0,s>>>(args);
 if(op==1){args.steps=size;check<<<(size+127)/128,128,0,s>>>(args);}
 if(op==2)measure<<<size,1,0,s>>>(args);
 return cudaGetLastError();
}
