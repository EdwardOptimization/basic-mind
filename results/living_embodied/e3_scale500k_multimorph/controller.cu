#include <cuda_runtime.h>
using F=float;
constexpr int N=MOTOR_COUNT,D=3*N+14,H=128,J=18,K=16;
struct Cell {F w,s,t;};
struct State{
 F mean,gate,sigma,rho,pre[N*J],ou[N*J],elig[N*J];
 Cell cell[N*J];
 F mu[128],v[3][128],var[3],count;
 F ex[D],err[D],mag[D],response[N],prev[N],base[N];
 F gx,gy,dist,out[22];int t,spawn;
};
struct Args{
 State *state;
 int *cfg;
 F *dna,*wx,*goals,*net,*q,*vel,*quat,*ctrl,*gear,*damp,*force,*tau,*out,*stim,*record;
 int B,T;
};
__device__ F clip(F x,F a,F b){return fminf(fmaxf(x,a),b);}
__device__ F soft(F x){return x/sqrtf(1+x*x);}
__device__ void matrix(const F *q,F *R){
 F w=q[0],x=q[1],y=q[2],z=q[3];
 R[0]=1-2*(y*y+z*z);R[1]=2*(x*y-w*z);R[2]=2*(x*z+w*y);
 R[3]=2*(x*y+w*z);R[4]=1-2*(x*x+z*z);R[5]=2*(y*z-w*x);
 R[6]=2*(x*z-w*y);R[7]=2*(y*z+w*x);R[8]=1-2*(x*x+y*y);
}
__device__ void spawn(State&s,F*q,const F*g){
 int n=s.spawn++;if(n>=2048){s.out[18]=1;n=0;}
 s.gx=q[0]+g[2*n];s.gy=q[1]+g[2*n+1];
}
__device__ void observe(Args a,int i,State&s,int seed,int mask,const F*wx,F*x){
 F *q=a.q+(7+N)*i,*v=a.vel+(6+N)*i,R[9];matrix(a.quat+4*(N+2)*i+4,R);
 if(!s.t)spawn(s,q,a.goals+4096*seed);
 for(int j=0;j<N;j++){
  x[j]=q[7+j];x[N+j]=.05f*v[6+j];x[2*N+j]=s.prev[j];
  bool dead=(mask>>j)&1;
  a.ctrl[N*i+j]=s.prev[j]*.68f;
  a.gear[6*N*i+6*j]=dead?0:1;a.damp[(6+N)*i+6+j]=dead?10:.36f;
 }
 x[D-14]=R[8];
 for(int j=0;j<3;j++){
  x[D-13+j]=-R[6+j];x[D-10+j]=.2f*v[3+j];x[D-7+j]=R[j]*v[0]+R[3+j]*v[1]+R[6+j]*v[2];
  a.force[6*(N+2)*i+6+j]=wx[D-0+j];
 }
 F ang=atan2f(s.gy-q[1],s.gx-q[0])-atan2f(R[3],R[0]);
 s.dist=hypotf(s.gx-q[0],s.gy-q[1]);
 x[D-4]=q[2];x[D-3]=cosf(ang);x[D-2]=sinf(ang);x[D-1]=fminf(2,s.dist);
 for(int j=0;j<D;j++)x[j]+=wx[j];
}
template<int I,int O,bool nl=true>
__device__ const F* layer(const F*p,const F*x,F*y){
 int j=threadIdx.x;
 if(j<O){
  F sum=0;
  #pragma unroll 8
  for(int k=0;k<I;k++)sum+=x[k]*p[k*O+j];
  sum+=p[I*O+j];y[j]=nl?tanhf(sum):sum;
 }
 __syncthreads();
 return p+(I+1)*O;
}
__global__ void action(Args a){
 int i=blockIdx.x,j=threadIdx.x;State &s=a.state[i];int t=s.t;
 int seed=a.cfg[2*i],A=a.T==9250?8000:13500,E=a.T==9250?9000:15000;
 bool pure=t>=A&&t<E;
 const F *wx=a.wx+(D+3+N*J)*(seed*a.T+t),*g=a.dna+52*i;
 __shared__ F x[D+N],h[128],l[128],y[D],rr[128],vv[128],z[3],inv,dot,af[16],scale;
 if(!j){
  if(a.stim)for(int k=0;k<D;k++)x[k]=a.stim[t*(D+1)+k];
  else observe(a,i,s,seed,t>=3000&&(t<E||N==6)?a.cfg[2*i+1]:0,wx,x);
  if(!pure)s.count+=1;
 }
 __syncthreads();
 const F*p=layer<D,128>(a.net,x,l);
 p=layer<128,128>(p,l,h);
 p=layer<128,N,false>(p,h,y);
 F lr=pure?0:1.f/s.count;
 s.mu[j]+=lr*(h[j]-s.mu[j]);
 F r=h[j]-s.mu[j];
 for(int k=0;k<3;k++){
  F v=s.count==k+2?r:s.v[k][j];
  vv[j]=v;rr[j]=r;
  __syncthreads();
  if(!j){
   F n=1e-12f,d=0;
   for(int b=0;b<128;b++){n+=vv[b]*vv[b];d+=vv[b]*rr[b];}
   inv=1/sqrtf(n);dot=d*inv;
   s.var[k]+=lr*(dot*dot-s.var[k]);z[k]=clip(dot/sqrtf(s.var[k]+.001f),-3,3);
  }
  __syncthreads();
  F old=r;r-=v*inv*dot;s.v[k][j]=v+lr*(dot*old-v);
  __syncthreads();
 }
 if(!j){
  F top=0,second=0;
  if(t){
   const F*sc=p+(D+N+1)*64+65*64+65*D;
   for(int k=0;k<D;k++){
    s.mag[k]+=g[0]*(fabsf(x[k])-s.mag[k]);
    s.err[k]+=g[0]*(fabsf(s.ex[k]-x[k])-s.err[k]);
    F score=s.err[k]/(g[1]+s.mag[k]+g[2]*sc[k]*sc[D+k]);
    second=fmaxf(second,fminf(top,score));top=fmaxf(top,score);
   }
   for(int k=0;k<N;k++)s.response[k]+=.04f*(fabsf(x[N+k])-s.response[k]);
  }
  F su=soft(.15f*(top+second*g[3])),pr=soft(4*s.mean);
  s.gate=clip(g[4]*su+g[5]+g[6]*pr,0,1);
  s.sigma=expf(clip(g[7]+g[8]*pr+g[9]*su,-5,-.35f));
  s.rho=expf(-expf(clip(g[10]+g[11]*pr+g[12]*su,-5,-.4f)));
  if(s.gate>0){
   F best[5]={-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
   for(int b=0;b<16;b++){
    F L=(b&1?-1:1)*x[D-3]+(b&2?-1:1)*x[D-2];
    F M=(b&4?-1:1)*z[0]+(b&8?-1:1)*z[1]+(__popc(b)&1?-1:1)*z[2];
    F u=af[b]=L+g[13]*M;
    #pragma unroll
    for(int k=0;k<5;k++){F tmp=best[k];best[k]=fmaxf(tmp,u);u=fminf(tmp,u);}
   }
   F sum=.05f;
   for(int b=0;b<16;b++){af[b]=fmaxf(0,af[b]-best[4]);sum+=af[b]*af[b];}
   scale=g[14]/sqrtf(sum);
  }
 }
 __syncthreads();
 if(j<N){
  F base=s.base[j]=tanhf(y[j]),u=base;
  if(s.gate>0){
   F b=0,q=sqrtf(1-s.rho*s.rho);
   for(int k=0;k<18;k++){
    int idx=j*18+k;
    F f=s.pre[idx]=k<16?af[k]*scale:k==16?g[15]:g[16]*base;
    F ou=pure?0:(s.ou[idx]=s.rho*s.ou[idx]+q*wx[D+3+idx]);
    b+=f*(s.cell[idx].w+(pure?0:s.sigma*ou));
   }
   u=tanhf(y[j]+s.gate*b);
  }
  x[D-0+j]=s.prev[j]=u;
 }
 __syncthreads();
 p=layer<D+N,64>(p,x,l);p=layer<64,64>(p,l,h);p=layer<64,D,false>(p,h,y);
 if(j<D)s.ex[j]=x[j]+y[j]*p[j];
}
__device__ F outcome(Args a,int i,State&s,int A,int E){
 F*q=a.q+(7+N)*i,*out=s.out,R[9];matrix(a.quat+4*(N+2)*i+4,R);
 int t=s.t;bool damage=t>=3000&&t<E;
 F dist=hypotf(s.gx-q[0],s.gy-q[1]);bool hit=dist<.22f;
 if(hit)spawn(s,q,a.goals+4096*a.cfg[2*i]);
 F v=(s.dist-dist)*50;bool awake=s.gate>0,diff=false;
 for(int k=0;k<N;k++){
  diff|=__float_as_int(s.prev[k])!=__float_as_int(s.base[k]);
  if(damage&&(a.cfg[2*i+1]>>k&1))out[11]=fmaxf(out[11],fabsf(a.tau[i*(6+N)+6+k]));
 }
 if(!t)out[12]=1;
 out[20]+=!awake&&diff;
 if(t<3000)out[21]+=R[8]<=0;
 if(t<1500){out[0]+=v;out[1]+=awake;out[2]+=diff;out[12]=fminf(out[12],R[8]);}
 else if(t<3000)out[3]+=awake;
 else if(t>=E){if(awake)out[4]=(t-E+1)*20;out[5]+=!awake&&diff;}
 if(t>=A&&t<E){out[6]+=v;out[7]+=hit;out[16]+=awake;}
 if(t>=E-3000&&t<E)out[8]+=v;
 if(t>=4500&&t<6000)out[9]+=v;
 if(R[8]<=0)out[10]=1;
 if(damage){out[13]+=hit;out[14]+=awake;out[17]+=v;}
 if(!isfinite(v)||!isfinite(s.gate))out[18]=1;
 out[19]=t+1;return v;
}
__global__ void update(Args a){
 int i=blockIdx.x,j=threadIdx.x;State&s=a.state[i];const F*g=a.dna+52*i;
 __shared__ F td;__shared__ int tick;
 int A=a.T==9250?8000:13500,E=a.T==9250?9000:15000;
 if(!j){
  tick=s.t;F v=a.stim?a.stim[tick*(D+1)+D]:outcome(a,i,s,A,E);
  td=v-s.mean;
  if(tick<A||tick>=E)s.mean+=g[17]*td;
  s.t++;
 }
 __syncthreads();
 if((tick<A||tick>=E)&&s.gate>0){
  F rate=s.gate*expf(clip(g[18]*soft(4*s.mean)+g[19]*soft(8*s.response[j/18]),-3,2));
  F e=s.elig[j]+=g[20]*(s.ou[j]-s.elig[j]);
  F mod=rate*fminf(1,fabsf(s.pre[j]));
  auto&c=s.cell[j]; F v[4]={td*e,c.w,c.s,c.t},h[4],out[3];
  #pragma unroll
  for(int k=0;k<4;k++){
   F r=0;
   #pragma unroll
   for(int b=0;b<4;b++)r+=g[24+4*k+b]*v[b];
   h[k]=soft(r);
  }
  #pragma unroll
  for(int k=0;k<3;k++){
   F r=0;
   #pragma unroll
   for(int b=0;b<4;b++)r+=g[40+4*k+b]*h[b];
   out[k]=g[21+k]*mod*soft(r);
  }
  c.w=clip(c.w+out[0],-1.5f,1.5f);c.s=clip(c.s+out[1],-1.5f,1.5f);c.t=clip(c.t+out[2],-1.5f,1.5f);
 }
 if(a.record){
  F*r=a.record+(N+1+3*N*J)*tick;if(j<N)r[j]=s.prev[j];if(!j)r[N]=s.gate;
  r[N+1+3*j]=s.cell[j].w;r[N+2+3*j]=s.cell[j].s;r[N+3+3*j]=s.cell[j].t;
 }
 if(tick==a.T-1&&j<22)a.out[22*i+j]=s.out[j];
}
extern "C" int state_bytes(){return sizeof(State);}
extern "C" int before(cudaStream_t st,Args* a){action<<<a->B,128,0,st>>>(*a);return cudaGetLastError();}
extern "C" int after(cudaStream_t st,Args* a){update<<<a->B,N*J,0,st>>>(*a);return cudaGetLastError();}
