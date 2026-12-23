#pragma once
#include <cmath>
#ifdef __CUDACC__
using R=float;
#define FN __device__
#define ONE if(threadIdx.x==0)
#define EACH(i,k) for(int i=threadIdx.x;i<(k);i+=blockDim.x)
#define SYNC __syncthreads()
constexpr int C=24;
#else
using R=double;
#define FN
#define ONE
#define EACH(i,k) for(int i=0;i<(k);i++)
#define SYNC
constexpr int C=24;
#endif
FN inline R sq(R x){return x*x;}
FN inline R clip(R x,R a=3){return x>a?a:x< -a?-a:x;}
FN inline R sorted(R* x,int n){
 for(int i=1;i<n;i++){R v=x[i];int j=i;while(j&&x[j-1]>v){x[j]=x[j-1];--j;}x[j]=v;}
 R r=0;for(int i=0;i<n;i++)r+=x[i];return r;
}
FN inline R rms(R x,R& acc,int t){acc+=x*x;if(acc>0 && acc/R(t)==0)return (x/std::sqrt(acc))*std::sqrt(R(t));return acc>0?x/std::sqrt(acc/R(t)):0;}
FN inline R norm2(const R* a,int n){R r=0;for(int j=0;j<n;j++)r+=sq(a[j]);return r;}
struct Body{
 R p[76],s[2],sum[3+2*C],y[3],lag[C],act[C],obs[C][15],des[C][15],dq[C],load[C],prevLoad[C],posture_b[C],mean[C],m2[C];
 R prop[C][4],fwd[3][C][4],inv[C][15],pred[3],uhat[C],eff[C],iu,io[C],id[C];
 R spin[C][17],e[C][17],adv,base,surp,ema,sigma,eta;
 FN void init(const float* dna){
  EACH(i,76)p[i]=i<40?R(dna[i]):std::tanh(R(dna[i]));
 }
 FN R g(int i){return (1+p[i])*R(.5);}
 FN R cell(R x,R post,R guess,R w){
  R v=0;
  for(int h=0;h<8;h++){
   const R* a=p+4*h;
   R v0=a[0]*x+a[1]*post+a[2]*guess+a[3]*R(.25)*w;
   v+=p[32+h]*(v0/(1+std::exp(-v0)));
  }
  return R(.45)*std::tanh(v);
 }
 FN void step(int n,int tick,bool mirror,bool plastic,bool learn,const R* sense,const float* z,const float* noise){
  ONE {
   R u[C],loss=0;
   for(int j=0;j<3;j++){
    y[j]=rms(sense[j],sum[j],tick+1);
    loss+=sq(y[j]-z[j]);
   }
   adv=-std::sqrt(loss/3)-base;
   if(learn)base+=(R(.02)+R(.3)*g(57))*adv;
   for(int c=0;c<n;c++){
    R a=R(.15)+R(.8)*g(62);
    lag[c]=(1-a)*lag[c]+a*act[c];
    dq[c]=rms(sense[3+c],sum[3+c],tick+1);
    prevLoad[c]=load[c];load[c]=rms(sense[3+n+c],sum[3+n+c],tick+1);
   }
   for(int c=0;c<n;c++){
    R *r=prop[c];r[0]=lag[c];r[1]=s[0]*r[0];r[2]=s[1]*r[0];r[3]=std::tanh(dq[c])*r[0];
    u[c]=norm2(r,4);
   }
   R next[2];
   for(int l=0;l<2;l++){
    R a=0;
    for(int j=0;j<2;j++)a+=R(1.5)*p[40+2*l+j]*s[j];
    for(int j=0;j<3;j++)a+=2*p[44+3*l+j]*y[j];
    next[l]=s[l]+g(50+l)*(std::tanh(a)-s[l]);
   }
   for(int c=0;c<n;c++){
    R q=sense[3+2*n+c],delta=q-mean[c];
    mean[c]+=delta/R(tick+1);
    R dev=q-mean[c];
    m2[c]+=delta*dev;
    R var=m2[c]/R(tick+1);
    R qnow=var>0?dev/std::sqrt(var):(m2[c]>0?(dev/std::sqrt(m2[c]))*std::sqrt(R(tick+1)):0);
    R q_b=std::tanh(qnow),load_b=std::tanh(load[c]),prevLoad_b=std::tanh(prevLoad[c]);
    for(int m=0;m<15;m++){
     obs[c][m]=y[m%3]*(m<3?1:m<9?s[m/3-1]:m<12?prevLoad_b:posture_b[c]);
     des[c][m]=z[m%3]*(m<3?1:m<9?next[m/3-1]:m<12?load_b:q_b);
    }
    posture_b[c]=q_b;
    io[c]=1/std::sqrt(R(.5)+norm2(obs[c],15));
    id[c]=1/std::sqrt(R(.5)+norm2(des[c],15));
   }
   s[0]=next[0];s[1]=next[1];
   if(mirror){
    iu=1/std::sqrt(R(.5)+sorted(u,n));
    R err=0;
    for(int j=0;j<3;j++){
     for(int c=0;c<n;c++){u[c]=0;for(int q=0;q<4;q++)u[c]+=fwd[j][c][q]*prop[c][q];}
     pred[j]=sorted(u,n)*iu;
     err+=sq(y[j]-pred[j]);
    }
    surp=std::sqrt(err/(norm2(y,3)+R(1e-9)));
    ema+=(R(.01)+R(.28)*g(67))*(surp-ema);
   }
   sigma=R(.04)+R(.44)*g(54)+R(.10)*g(68)*clip(ema,2);
   eta=(R(.002)+R(.15)*sq(g(55)))*(1+g(69)*clip(ema,2));
  }
  SYNC;
  if(mirror){
   EACH(c,n){
    R h=0;
    for(int m=0;m<15;m++)h+=inv[c][m]*obs[c][m];
    uhat[c]=h*io[c];
   }
   if(learn){
    EACH(i,n*12){
     int c=i/12,j=i/4%3,q=i%4; R& w=fwd[j][c][q];
     w=clip(w+R(.65)*g(63)*iu*cell(prop[c][q]*iu,y[j],pred[j],w));
    }
    SYNC;
    EACH(c,n)eff[c]=std::tanh(6*g(64)*std::sqrt(norm2(fwd[0][c],4)+norm2(fwd[1][c],4)+norm2(fwd[2][c],4)));
    SYNC;
    EACH(i,15*n){
     int c=i/15,m=i%15; R& w=inv[c][m];
     R rate=R(.40)*g(65)*(1-g(71)*(1-eff[c]));
     rate*=m<9?1:2*g(m<12?74:75);
     w=clip(w+rate*io[c]*cell(obs[c][m]*io[c],lag[c],uhat[c],w));
    }
    SYNC;
   }
  }
  EACH(c,n){
   R x=plastic?noise[c]:0;
   R a=0,h=0;
   for(int m=0;m<15;m++){
    a+=spin[c][m]*des[c][m];
    if(mirror)h+=inv[c][m]*des[c][m];
   }
   R motor=mirror?2*g(66)*h*id[c]:0;
   act[c]=std::tanh(motor+a+spin[c][15]*dq[c]+spin[c][16]*load[c]+sigma*x);
   if(learn){
    for(int m=0;m<17;m++){
     R gain=m<3?2*g(52):m<9?2*g(53):m<15?2*g(m<12?72:73):m==15?R(.25)*g(58):R(.25)*g(59);
     R cap=m<15?R(.35)+2*g(60):R(.8);
     R trace=m<15?R(.25)+R(.74)*g(56):R(.3)+R(.69)*g(61);
     spin[c][m]=clip((1-R(.001)*g(70))*spin[c][m]+eta*gain*adv*e[c][m],cap);
     e[c][m]=trace*e[c][m]+x*(m<15?des[c][m]:m==15?dq[c]:load[c]);
    }
   }
  }
  SYNC;
 }
};
