#pragma once
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define FN __device__
#define EACH(i,count) for(int i=threadIdx.x;i<(count);i+=blockDim.x)
#define ONE if(threadIdx.x==0)
#define SYNC __syncthreads()
#else
#define SB_USE_DOUBLE
#define FN
#define EACH(i,count) for(int i=0;i<(count);++i)
#define ONE
#define SYNC ((void)0)
#endif
#include "reference.hpp"
using namespace streamblock;
using R=Real;
constexpr int M=128, C=12, D=16, F=32;
FN inline R sq(R a){return a*a;}
FN inline R root(R a){return std::sqrt(a);}
FN inline R normsample(R a,R &sum,int ticks){
 sum+=a*a;
 return sum>0? a/root(sum/R(ticks)):0;
}
struct Brain {
 StreamBlockDNA g;
 R mp[M],hp[M],cmd[3][M],dhat[3],de[3],inv,spin[C][9],es[C][9],dna[24],alpha[M],mo[M],mc[M],v[M],sst[M],h[M],b[M],avg[M],crit[M],ec[M];
 R ff[M][D],pred[D][M],wd[C],ed[C];
 R wt[M][41],den[M],ab[M],pos[M],u2[M],hf[M],hc[M],xh[D],res[D];
 R x[D],s[2],rms[4+C],dq[C],act[C],scale,rel,ref,err,p,motor,reward,baseline,adv,outcome,value;
 int ticks,n,k,arm,rad;
 FN void init(const float* a,const float* start,int width,int joints,int group){
  ONE {
   n=width;k=joints;arm=group;rad=width*16/100;if(rad<3)rad=3;
   g.decode(a,arm==1);
   for(int i=0;i<24;i++)dna[i]=sb_tanh(R(a[i+130]));
  }
  SYNC;
  EACH(i,n){
   R inv=R(1)/R(n-1),c=i*inv;
   alpha[i]=sb_clamp(sb_sig(g.alpha_0+g.alpha_1*c+g.alpha_2*c*c),R(.0015),R(.98));
   mp[i]=sb_sig(5*sb_tanh(R(a[128]))+12*sb_tanh(R(a[129]))*(c-R(.5)));
   mo[i]=sb_sig(g.m_out_0+g.m_out_1*(c-R(.5)));
   mc[i]=sb_sig(g.m_crit_0+g.m_crit_1*(c-R(.5)));
   b[i]=g.thresh0;avg[i]=g.homeo_target;
   for(int j=0;j<D;j++)ff[i][j]=start[i*D+j];
   R sum=0;
   for(int j=-rad;j<=rad;j++){
    R d=c-(i+j)*inv;
    R t=i+j<0||i+j>=n?0:std::exp(-sq(d)*(R(1)/(R(2)*R(.10)*R(.10))));
    wt[i][j+rad]=t;sum+=t;
   }
   den[i]=sum+R(1e-9);
  }
  SYNC;
 }
 FN R pool(int i,const R *src){
  R r=0;
  for(int j=-rad;j<=rad;j++)if(i+j>=0&&i+j<n)r+=wt[i][j+rad]*src[i+j];
  return r/den[i];
 }
 FN R unit(int j){return (1+dna[j])*R(.5);}
 // Input packet: cue, independent local perturbations, grounding target,
 // sparse conditioning context, plasticity, reset, evaluation axis and epoch.
 FN void step(const float* a,const R* y,R units){
  bool learn=a[26]!=0, ground=a[30]==1, bind=a[30]==2, drive=a[30]!=0;
  if(a[27]==1){
   EACH(i,n){v[i]=sst[i]=h[i]=ec[i]=0;}
   EACH(j,k){ed[j]=0;for(int i=0;i<9;i++)es[j][i]=0;}
  }
  ONE {
   if(a[27]!=0){
    baseline=0;ticks=0;s[0]=s[1]=0;
    for(int j=0;j<4+k;j++)rms[j]=0;
   }
   ++ticks;
   for(int j=0;j<10;j++)x[j]=a[j];
   for(int j=0;j<3;j++)x[10+j]=normsample(y[j]*units,rms[j],ticks);
   x[13]=y[3]; x[14]=root(sq(y[4])+sq(y[5]));
   R z[3]={sb_abs(y[6]),sb_abs(y[7]),sb_abs(y[8])};
   for(int i=0;i<2;i++)for(int j=i+1;j<3;j++)if(z[i]>z[j]){R t=z[i];z[i]=z[j];z[j]=t;}
   x[15]=normsample(root(sq(z[0])+sq(z[1])+sq(z[2]))*units,rms[3],ticks);
   for(int j=0;j<k;j++)dq[j]=normsample(y[9+j]*units,rms[4+j],ticks);
   reward=-root((sq(x[10]-a[22])+sq(x[11]-a[23])+sq(x[12]-a[24]))/3);
   adv=reward-baseline;
   if(learn&&ground)baseline+=(R(.02)+R(.3)*unit(17))*adv;
   outcome=0;
   if(learn&&a[25]!=0){
    bool moving=sq(x[10])+sq(x[11])+sq(x[12])>R(.0025);
    outcome=(moving==(a[25]>0))?1:-1;
   }
  }
  SYNC;
  if(!ground){
  EACH(i,n){
   R r=0;for(int j=0;j<D;j++)r+=ff[i][j]*x[j];
   v[i]=sb_clamp((1-alpha[i])*v[i]+(g.beta_in/(1+g.g_shunt*sst[i]))*r,R(-2.5),R(2.5));
   ab[i]=sb_abs(v[i]);pos[i]=sb_max(v[i],0);
  }
  SYNC;
  EACH(i,n){
   sst[i]=R(.8)*sst[i]+R(.2)*pool(i,ab);
   h[i]=sb_max(v[i]-g.inh_gain*pool(i,pos)-b[i],0);
   u2[i]=sq(h[i]);
  }
  SYNC;
  EACH(i,n){h[i]/=root(g.eps0+pool(i,u2));hp[i]=h[i]*mp[i];hf[i]=h[i]*mo[i];hc[i]=h[i]*mc[i];}
  SYNC;
  EACH(j,D){
   R r=0;for(int i=0;i<n;i++)r+=pred[j][i]*hp[i];
   xh[j]=r;res[j]=x[j]-r;
  }
  SYNC;
  ONE {
   R f2=R(.5),o=0,c=0,z=0,q=0;
   for(int i=0;i<n;i++){f2+=sq(hp[i]);o+=sq(hf[i]);c+=sq(hc[i]);z+=crit[i]*hc[i];}
   inv=1/root(R(.5)+o);scale=1/root(f2);err=ref=0;
   for(int j=0;j<D;j++){err+=sq(res[j]);ref+=sq(x[j]);if(j<10)q+=sq(x[j]);}
   rel=root(err/(ref+R(1e-9)));value=sb_tanh(z/root(R(n)));
   R obs[6]={1,sb_tanh(2*root(o)/root(R(n))),sb_tanh(2*root(c)/root(R(n))),sb_tanh(2*root(q)),value,sb_clamp(rel,0,2)};
   g.eval_gate(obs,p,motor);
   if(arm==2){p=0;motor=1;}
  }
  SYNC;
  EACH(j,3){
   R r=0;for(int i=0;i<n;i++)r+=cmd[j][i]*hf[i];
   dhat[j]=sb_tanh(r*inv);
  }
  SYNC;
  } // end cortical step
  ONE {
   if(drive){p=0;motor=1;}
   for(int j=0;j<3;j++)de[j]=drive?a[22+j]:(p>R(.5)?0:dhat[j]);
   R temp[2];
   for(int l=0;l<2;l++){
    R in=0;
    for(int j=0;j<2;j++)in+=R(1.5)*dna[2*l+j]*s[j];
    for(int j=0;j<3;j++)in+=R(2)*dna[4+3*l+j]*x[10+j];
    temp[l]=s[l]+unit(10+l)*(sb_tanh(in)-s[l]);
   }
   for(int l=0;l<2;l++)s[l]=temp[l];
  }
  SYNC;
  EACH(j,k){
   R r=0,f[9];
   for(int l=0;l<9;l++){
    f[l]=de[l%3]*(l<3?1:s[l/3-1]);
    r+=spin[j][l]*f[l];
   }
   R sigma=R(.04)+R(.48)*unit(13);
   R noise=learn&&ground?a[10+j]:0;
   act[j]=p>R(.5)?0:motor*sb_tanh(r+wd[j]*dq[j]+sigma*noise);
   if(learn&&ground){
    R eta=R(.005)+R(.4)*sq(unit(14)),trace=R(.25)+R(.74)*unit(15);
    R cap=R(.35)+R(2)*unit(18);
    for(int l=0;l<9;l++){
     R &e=es[j][l],&u=spin[j][l];
     R gain=l<3?2*unit(12):2*unit(20);
     u=sb_clamp((1-R(.001)*unit(19))*u+eta*adv*e*gain,-cap,cap);
     e=trace*e+noise*f[l];
    }
    wd[j]=sb_clamp(wd[j]+eta*unit(16)*adv*ed[j],R(-.8),R(.8));
    ed[j]=(R(.3)+R(.69)*unit(21))*ed[j]+noise*dq[j];
   }
  }
  if(learn&&bind){
   EACH(t,n*3){
    int j=t/n,i=t%n;
    R &u=cmd[j][i];
    u+=g.out_lr*inv*g.eval_synapse(hf[i]*inv,x[10+j],dhat[j],u);
   }
  }
  if(learn&&!ground&&a[30]!=0&&ref>R(1e-5)){
   EACH(t,n*D){
    int j=t/n,i=t%n;
    R &u=pred[j][i];
    u=sb_clamp(u+g.pred_lr*scale*g.eval_synapse(hp[i]*scale,x[j],xh[j],u),-3,3);
   }
   EACH(i,n){
    if(g.ff_lr>R(1e-5)&&h[i]>R(1e-4)){
     R r=0;for(int j=0;j<D;j++){ff[i][j]+=g.ff_lr*h[i]*res[j];r+=sq(ff[i][j]);}
     R inv=1/root(r+R(1e-9));for(int j=0;j<D;j++)ff[i][j]*=inv;
    }
    avg[i]=R(.98)*avg[i]+R(.02)*(h[i]>R(.05)?1:0);
    b[i]=sb_clamp(b[i]+g.homeo_lr*(avg[i]-g.homeo_target),0,R(.5));
   }
  }
  if(learn&&!drive){
   EACH(i,n){
    ec[i]=(R(.4)+R(.55)*unit(22))*ec[i]+hc[i]/root(R(n));
    crit[i]=sb_clamp(crit[i]+g.crit_lr*unit(23)*outcome*ec[i],-2,2);
   }
  }
  SYNC;
 }
};
