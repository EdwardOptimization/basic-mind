#include "body.hpp"
struct World{Brain b;Meter m;int tick;};
extern "C" int bytes(){return sizeof(World);}
__global__ void kernel(World* all,float* dna,float* start,float* stream,int* jobs,float* q,float* vel,float* warm,float* ctrl,int* overflow,float* out,int k,int steps,float* fixture,int mode){
 int i=blockIdx.x;
 World &z=all[i];Brain &b=z.b;
 __shared__ int t;
 __shared__ R y[21];
 ONE {t=z.tick;}
 SYNC;
 int id=jobs[2*i];
 if(t==0)b.init(dna+i*152,start+id*M*D,64,k,jobs[2*i+1]);
 const float *a=stream+(id*steps+t)*F;
 if(mode==1){
  ONE {for(int j=0;j<9+k;j++)y[j]=fixture[t*21+j];}
 }else{
  q+=i*(7+k);vel+=i*(6+k);warm+=i*(6+k);ctrl+=i*k;
  ONE {
   if(a[27]!=0){
    for(int j=0;j<7+k;j++)q[j]=j==3?1.f:(j==2?.212f:0.f);
    for(int j=0;j<6+k;j++)vel[j]=warm[j]=0;
   }
   sense(q,vel,k,y);
  }
 }
 SYNC;
 b.step(a,y,1);
 ONE {
  if(mode==1){
    for(int j=0;j<k;j++)out[(i*steps+t)*k+j]=b.act[j];
  }else{
    for(int j=0;j<k;j++)ctrl[j]=mode==2?0:b.act[j];
  }
  z.tick++;
 }
}
__global__ void measure(World* all,float* stream,int* jobs,float* q,float* vel,int* overflow,float* out,int k,int steps){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 World &z=all[i];
 z.m.add(stream+(jobs[2*i]*steps+z.tick-1)*F,z.b,q+i*(7+k),vel+i*(6+k));
 if(overflow[i])z.m.error=1;
 if(z.tick==steps)z.m.finish(out+i*20,steps,125);
}
extern "C" int launch(cudaStream_t s,int w,World* all,float* dna,float* start,float* stream,int* jobs,float* q,float* vel,float* warm,float* ctrl,int* overflow,float* out,int k,int steps,float* fixture,int mode){
 if(mode==3)measure<<<w,1,0,s>>>(all,stream,jobs,q,vel,overflow,out,k,steps);
 else kernel<<<w,128,0,s>>>(all,dna,start,stream,jobs,q,vel,warm,ctrl,overflow,out,k,steps,fixture,mode);
 return cudaGetLastError();
}
