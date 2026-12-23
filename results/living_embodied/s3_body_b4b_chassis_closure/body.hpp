#pragma once
#include <cmath>
#ifdef __CUDACC__
using R=float;
#define FN __device__
#define ONE if(threadIdx.x==0)
#define EACH(i,k) for(int i=threadIdx.x;i<(k);i+=blockDim.x)
#define SYNC __syncthreads()
constexpr int C=12;
#else
using R=double;
#define FN
#define ONE
#define EACH(i,k) for(int i=0;i<(k);i++)
#define SYNC
constexpr int C=12;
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
 R next[4],p[88],s[4],sum[5+2*C],y[5],ve,he,lag[C],act[C],obs[C][35],des[C][35],dq[C],load[C],prevLoad[C],posture_b[C],mean[C],m2[C];
 R u[C],prop[C][6],fwd[5][C][6],inv[C][35],pred[5],uhat[C],iu,io[C],id[C];
 R spin[C][39],e[C][39],adv,base,surp,ema,sigma,eta;
 FN void init(const float* dna){
  EACH(i,88)p[i]=i<40?R(dna[i]):std::tanh(R(dna[i]));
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
   R rel[5],dot=0,nz=0;
   R tau=R(.002)+R(.048)*g(68);
   R speed=std::sqrt(norm2(sense,3)+sq(sense[4])),height=std::abs(sense[3]);
   ve=ve>0?ve+tau*(speed-ve):speed;
   he=he>0?he+tau*(height-he):height;
   for(int j=0;j<5;j++){
    R env=j==3?he:ve;
    rel[j]=env>0?sense[j]/env:0;
    y[j]=std::tanh(rel[j]);
    dot+=z[j]*rel[j];nz+=sq(z[j]);
   }
   R orth=norm2(rel,5)-sq(dot);
   R drive=dot-nz*g(75)*std::sqrt(orth>0?orth:0)-(1-nz)*std::sqrt(norm2(rel,3)+sq(rel[4]));
   adv=drive-base;
   if(learn)base+=(R(.02)+R(.3)*g(61))*adv;
  }
  SYNC;
  EACH(c,n){
    R a=R(.15)+R(.8)*g(66);
    lag[c]=(1-a)*lag[c]+a*act[c];
    dq[c]=rms(sense[5+c],sum[5+c],tick+1);
    prevLoad[c]=load[c];load[c]=rms(sense[5+n+c],sum[5+n+c],tick+1);
    R *r=prop[c];r[0]=lag[c];r[1]=s[0]*r[0];r[2]=s[1]*r[0];r[3]=s[2]*r[0];r[4]=s[3]*r[0];r[5]=std::tanh(dq[c])*r[0];
    u[c]=norm2(r,6);
   }

   EACH(l,4){
    R a=0;
    for(int j=0;j<2;j++)a+=R(2.5)*p[(l<2?40:80)+2*(l%2)+j]*s[(l/2)*2+j];
    for(int j=0;j<5;j++)a+=2*p[44+5*(l%2)+j]*y[j];
    next[l]=s[l]+g(l<2?54+l:82+l)*(std::tanh(a)-s[l]);
   }
  SYNC;
  EACH(c,n){
    R q=sense[5+2*n+c],delta=q-mean[c];
    mean[c]+=delta/R(tick+1);
    R dev=q-mean[c];
    m2[c]+=delta*dev;
    R var=m2[c]/R(tick+1);
    R qnow=var>0?dev/std::sqrt(var):(m2[c]>0?(dev/std::sqrt(m2[c]))*std::sqrt(R(tick+1)):0);
    R q_b=std::tanh(qnow),load_b=std::tanh(load[c]),prevLoad_b=std::tanh(prevLoad[c]);
    for(int m=0;m<35;m++){
     obs[c][m]=y[m%5]*(m<5?1:m<25?s[m/5-1]:m<30?prevLoad_b:posture_b[c]);
     des[c][m]=z[m%5]*(m<5?1:m<25?next[m/5-1]:m<30?load_b:q_b);
    }
    posture_b[c]=q_b;
    io[c]=1/std::sqrt(R(.5)+norm2(obs[c],35));
    id[c]=1/std::sqrt(R(.5)+norm2(des[c],35));
   }
  SYNC;
  ONE {
   s[0]=next[0];s[1]=next[1];s[2]=next[2];s[3]=next[3];
   if(mirror){
    iu=1/std::sqrt(R(.5)+sorted(u,n));
    R err=0;
    for(int j=0;j<5;j++){
     for(int c=0;c<n;c++){u[c]=0;for(int q=0;q<6;q++)u[c]+=fwd[j][c][q]*prop[c][q];}
     pred[j]=sorted(u,n)*iu;
     err+=sq(y[j]-pred[j]);
    }
    surp=std::sqrt(err/(norm2(y,5)+R(1e-9)));
    ema+=(R(.01)+R(.28)*g(71))*(surp-ema);
   }
   sigma=R(.04)+R(.44)*g(58)+R(.10)*g(72)*clip(ema,2);
   eta=(R(.002)+R(.075)*sq(g(59)))*(1+g(73)*clip(ema,2));
  }
  SYNC;
  if(mirror){
   EACH(c,n){
    R h=0;
    for(int m=0;m<35;m++)h+=inv[c][m]*obs[c][m];
    uhat[c]=h*io[c];
   }
   if(learn){
    EACH(i,n*30){
     int c=i/30,j=i/6%5,q=i%6; R& w=fwd[j][c][q];
     w=clip(w+R(.65)*g(67)*iu*cell(prop[c][q]*iu,y[j],pred[j],w));
    }
    SYNC;
    EACH(i,35*n){
     int c=i/35,m=i%35; R& w=inv[c][m];
     R rate=R(.40)*g(69);
     rate*=m<25?1:2*g(m<30?78:79);
     w=clip(w+rate*io[c]*cell(obs[c][m]*io[c],lag[c],uhat[c],w));
    }
    SYNC;
   }
  }
  EACH(c,n){
   R x=plastic?noise[c]:0;
   R a=0,h=0;
   for(int m=0;m<35;m++){
    a+=spin[c][m]*des[c][m];
    if(mirror)h+=inv[c][m]*des[c][m];
   }
   R motor=mirror?2*g(70)*h*id[c]:0;
   act[c]=std::tanh(motor+a+spin[c][35]*std::tanh(dq[c])+spin[c][36]*std::tanh(load[c])+spin[c][37]*sense[5+3*n]+spin[c][38]*sense[6+3*n]+sigma*x);
   if(learn){
    for(int m=0;m<39;m++){
     R gain=m<5?2*g(56):m<25?2*g(57):m<35?2*g(m<30?76:77):m<37?R(.25)*g(62+m-35):R(.25)*g(86+m-37);
     R cap=m<35?R(.35)+2*g(64):R(.8);
     R trace=m<35?R(.25)+R(.74)*g(60):R(.3)+R(.69)*g(65);
     spin[c][m]=clip((1-R(.001)*g(74))*spin[c][m]+eta*gain*adv*e[c][m],cap);
     e[c][m]=trace*e[c][m]+x*(m<35?des[c][m]:m==35?std::tanh(dq[c]):m==36?std::tanh(load[c]):sense[5+3*n+m-37]);
    }
   }
  }
  SYNC;
 }
};
