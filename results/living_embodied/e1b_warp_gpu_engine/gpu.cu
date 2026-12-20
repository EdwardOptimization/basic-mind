#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "core.h"
struct Args{
 State *s; Config *cfg; float *dna,*env,*goal,*weights,*q,*v,*rot,*ctrl,*gear,*damp,*force,*x,*h,*b,*y,*out,*torque;
 int B,T;
};
__global__ void obs(Args a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.B)return;
 State &s=a.s[i]; Config c=a.cfg[i];
 const float *env=a.env+(c.seedidx*a.T+s.t)*STR;
 observe(s,a.q+i*15,a.v+i*14,a.rot+40*i+4,env,a.goal+c.seedidx*2*NG,a.x+i*46);
 detect(s,a.x+i*46,c);
 for(int j=0;j<8;j++){
  bool dead=s.t>=3000&&s.t<c.end&&(c.dead>>j&1);
  a.ctrl[8*i+j]=.68f*s.prev[j];
  a.gear[48*i+6*j]=dead?0:1;a.damp[14*i+6+j]=dead?10:.36f;
 }
 // Warp spatial applied force is ordered as force then torque in xfrc_applied.
 for(int j=0;j<3;j++)a.force[i*60+6+j]=env[38+j];
}
__device__ float sum128(float v,float *r){
 int j=threadIdx.x;
 for(int z=16;z;z/=2)v+=__shfl_down_sync(~0u,v,z);
 if((j&31)==0)r[j/32]=v;
 __syncthreads();
 float s=r[0]+r[1]+r[2]+r[3];
 __syncthreads();return s;
}
__global__ void basis(Args a){
 int i=blockIdx.x,j=threadIdx.x;
 State &s=a.s[i]; int t=s.t;
 __shared__ float r[4];
 float h=a.b[i*128+j];
 if(t<3000){
  float lr=1.f/(t+1);
  s.mu[j]+=lr*(h-s.mu[j]);
 }
 if(!t || (t>=3000&&!s.active))return;
 float x=h-s.mu[j];
 for(int k=0;k<3;k++){
   if(t<=k)break;
   float v=s.q[k][j],n=s.ev[k];__syncthreads();
   if(t<3000){
    float dot=sum128(x*v,r);
    float lr=1.f/(t-k);
    v=(1-lr)*v+lr*x*(t==k+1?1.f:dot/fmaxf(n,1e-7f));
    n=sqrtf(sum128(v*v,r));
    s.q[k][j]=v;
    if(!j)s.ev[k]=n;
   }
   float dir=v/fmaxf(n,1e-7f);
   float z=sum128(x*dir,r);
   if(!j)s.z[k]=clip(z/sqrtf(n+.0001f),3.f);
   x-=z*dir;
 }
}
__global__ void act(Args a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.B)return;
 State&s=a.s[i];Config c=a.cfg[i];
 if(s.active)context(s);
 for(int j=0;j<8;j++)action(s,c,j,a.y+i*38,a.env+(c.seedidx*a.T+s.t)*STR,a.dna+52*i,a.x+46*i);
}
__global__ void pred(Args a,const float *scale){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.B)return;
 for(int j=0;j<8;j++)a.s[i].expect[j]=a.x[46*i+8+j]+a.y[38*i+8+j]*scale[8+j];
}
__global__ void end_tick(Args a){
 int i=blockIdx.x;
 State&s=a.s[i];Config c=a.cfg[i];
 if(threadIdx.x==0){
  result(s,c,a.q+i*15,a.goal+c.seedidx*NG*2);
  if(s.t>3000&&s.t<=c.end)for(int j=0;j<8;j++)if(c.dead>>j&1)
    s.out[17]=fmaxf(s.out[17],fabsf(a.torque[i*14+6+j]));
 }
 __syncthreads();
 update(s,c,threadIdx.x,a.dna+52*i);
 if(s.t==a.T&&threadIdx.x<NR)a.out[i*NR+threadIdx.x]=s.out[threadIdx.x];
}
__global__ void bias(float*y,const float*b,int n,int stride,int m,bool act){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=m*n)return;
 int j=i%n,k=i/n*stride+j;
 float x=y[k]+b[j];y[k]=act?tanhf(x):x;
}
static cublasHandle_t handle;
extern "C" int setup(cudaStream_t stream){
 if(cublasCreate(&handle))return 1;
 if(cublasSetStream(handle,stream))return 2;
 return cublasSetMathMode(handle,CUBLAS_PEDANTIC_MATH);
}
extern "C" long state_bytes(){return sizeof(State);}
extern "C" int before(cudaStream_t st,Args *ap){
 Args a=*ap;int n=(a.B+127)/128;
 obs<<<n,128,0,st>>>(a);
 float *p=a.weights;
 auto layer=[&](float*x,int k,int ldx,float*y,int m,int ldy,bool hidden){
 float one=1,zero=0;
 auto rc=cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,a.B,k,&one,p,k,x,ldx,&zero,y,ldy);
 if(rc!=CUBLAS_STATUS_SUCCESS)return (int)rc;
 p+=k*m;
 bias<<<(a.B*m+255)/256,256,0,st>>>(y,p,m,ldy,a.B,hidden);
 p+=m;return 0;
 };
 if(layer(a.x,38,46,a.h,128,128,true)||layer(a.h,128,128,a.b,128,128,true)||layer(a.b,128,128,a.y,8,38,false))return 1;
 basis<<<a.B,128,0,st>>>(a);act<<<n,128,0,st>>>(a);
 if(layer(a.x,46,46,a.h,64,64,true)||layer(a.h,64,64,a.b,64,64,true)||layer(a.b,64,64,a.y,38,38,false))return 2;
 pred<<<n,128,0,st>>>(a,p);
 return cudaGetLastError();
}
extern "C" int after(cudaStream_t st,Args*ap){
 end_tick<<<ap->B,128,0,st>>>(*ap);
 return cudaGetLastError();
}
