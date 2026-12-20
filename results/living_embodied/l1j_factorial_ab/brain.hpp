#include <algorithm>
#include <cmath>
#include <cstring>
using std::clamp;
using std::abs;
constexpr int D=24;
struct Model{
 float a[128][38],b[128],c[128][128],d[128],e[8][128],f[8];
 float g[64][46],h[64],i[64][64],j[64],k[38][64],l[38],scale[38],err[38];
};
static_assert(sizeof(Model)==129000);
template<int M,int N> void layer(const float(&w)[M][N],const float*b,const float*x,float*y,bool nonlin){
 for(int i=0;i<M;i++){
  float z=0;
  #pragma omp simd reduction(+:z)
  for(int j=0;j<N;j++)z+=w[i][j]*x[j];
  y[i]=nonlin?tanhf(z+b[i]):z+b[i];
 }
}
struct Genes{
 float rate,noise,rho,innov,decay,slow,trace,baseline,sat,anneal,bound,blend,lag,response,ema,causal,gain,atten,shape[5],bias;
 explicit Genes(const float*z){
  auto p=[&](int i,float v,float k=.55f){return v*expf(k*clamp(z[i],-3.f,3.f));};
  auto s=[&](int i){return 1.f/(1.f+expf(-z[i]));};
  rate=p(0,.009);noise=p(1,.145,.4);rho=expf(-p(2,.034));innov=sqrtf(1-rho*rho);
  decay=p(3,.00015,1);slow=p(4,.008);trace=std::min(.95f,p(5,.13));
  baseline=p(6,.007);sat=p(7,.5);anneal=p(8,.65,.8);bound=p(9,.92,.32);
  blend=s(10);lag=s(11);response=p(12,.022);ema=p(13,.014);
  causal=.0015f*tanhf(z[14]+.35f); gain=p(15,80);atten=s(16);
  for(int i=0;i<5;i++)shape[i]=p(17+i,1,.4f);
  bias=p(22,.7,.45)*p(23,1,.25);
 }
};
inline float odd(float td,float e,float gc,float pre,float rate,float sat,float ca){
 return rate*sat*tanhf(td/sat)*e+ca*gc*pre;
}
struct Brain{
 float Q[3][128]{},mu[128]{},var[3]{1,1,1},n{};
 float old[38]{},pred[38]{},sur[38]{},act[38]{},mod{},base{},age{};
 float w[40]{},c[40]{},xi[40]{},elig[40]{},past[40]{},pre[40]{},lagpre[40]{};
 float du[8]{},lagdu[8]{},r[8]{},jx[8]{},jy[8]{},mean[8]{},mv[2]{},ca[8]{};
 Brain(){for(int k=0;k<3;k++)Q[k][k]=1;for(auto &a:act)a=.5f;}
 void oja(float*h,float*z){
  // Streaming deflated Oja. Context for normalization learned only in low surprise.
  float calm=1-mod,lr=calm/(128.f+n),x[128]; n+=calm;
  for(int j=0;j<128;j++){mu[j]+=calm/(n+1)*(h[j]-mu[j]);x[j]=h[j]-mu[j];}
  for(int k=0;k<3;k++){
   float a=0,norm=0;
   for(int j=0;j<128;j++)a+=x[j]*Q[k][j];
   for(int j=0;j<128;j++){
    x[j]-=a*Q[k][j]; Q[k][j]+=lr*a*x[j];norm+=Q[k][j]*Q[k][j];
   }
   for(float &v:Q[k])v/=sqrtf(norm+1e-12f);
   var[k]+=calm/(50+n)*(a*a-var[k]);
   z[k]=clamp(a/sqrtf(.01f+var[k]),-3.f,3.f);
  }
 }
 void tick(const Model&m,const Genes&g,bool dual,bool learn,bool explore,bool pure,
           const float*x,float v,const float*innovation,float*u,float*anchor){
  float err[38],score=0,second=0;
  for(int j=0;j<38;j++){
   float dx=x[j]-old[j];err[j]=dx-pred[j];
   sur[j]+=.25f*(abs(err[j])/m.scale[j]-sur[j]);
   act[j]+=.25f*(abs(dx)/m.scale[j]-act[j]);
   float level=sur[j]/((.06f+act[j])*(.1f+m.err[j])); second=std::max(second,std::min(score,level));score=std::max(score,level);
   old[j]=x[j];
  }
  mod=clamp((sqrtf(score*second)-10.f)/6.f,0.f,1.f);
  float h[128],a[128],y[8],z[3];
  layer(m.a,m.b,x,a,true);layer(m.c,m.d,a,h,true);layer(m.e,m.f,h,y,false);
  if(!pure)oja(h,z);
  else for(int k=0;k<3;k++){
   float b=0;for(int j=0;j<128;j++)b+=(h[j]-mu[j])*Q[k][j];
   z[k]=clamp(b/sqrtf(.01f+var[k]),-3.f,3.f);
  }
  float td=v-base;
  if(!pure){
   base+=g.baseline*td;age+=mod;
   if(dual){
    for(int j=0;j<2;j++)mv[j]+=g.ema*(err[31+j]-mv[j]);
    for(int i=0;i<8;i++){
     mean[i]+=g.ema*(lagdu[i]-mean[i]);float delta=lagdu[i]-mean[i];
     r[i]+=g.response*(delta*(x[8+i]-prevspeed[i])-r[i]);
     jx[i]+=g.ema*(delta*(err[31]-mv[0])-jx[i]);jy[i]+=g.ema*(delta*(err[32]-mv[1])-jy[i]);
     ca[i]=tanhf(g.gain*(jx[i]*x[35]+jy[i]*x[36]));prevspeed[i]=x[8+i];
    }
   }
  }
  for(int i=0;i<8;i++){
   float affect=dual?1-g.atten*expf(-g.gain*abs(r[i])):1;
   anchor[i]=tanhf(y[i]);float signal=0,wiggle=0;
   for(int j=0;j<5;j++){
    int k=i*5+j;
    if(!pure){
     elig[k]+=g.trace*(past[k]-elig[k]);
     float credit=odd(td,elig[k],ca[i],lagpre[k],g.rate,g.sat,g.causal);
     float dw=mod*affect*g.shape[j]*(credit-g.decay*(w[k]-g.lag*c[k]));
     if(learn){w[k]=clamp(w[k]+dw,-g.bound,g.bound);c[k]+=mod*g.slow*(w[k]-c[k]);}
     past[k]=xi[k];xi[k]=g.rho*xi[k]+g.innov*innovation[k];
    }
    lagpre[k]=pre[k];pre[k]=j<3?z[j]:(j==3?1.f:anchor[i]);
    signal+=g.bias*pre[k]*((1-g.blend)*w[k]+g.blend*c[k]);
    wiggle+=pre[k]*xi[k];
   }
   float center=y[i]+mod*signal;
   float pert=explore&&!pure?mod*g.noise*wiggle/(1+g.anneal*age/12000):0;
   u[i]=tanhf(center+pert);
   lagdu[i]=du[i];du[i]=u[i]-tanhf(center);
  }
  float in[46];memcpy(in,x,38*4);memcpy(in+38,u,8*4);
  layer(m.g,m.h,in,a,true);layer(m.i,m.j,a,h,true);layer(m.k,m.l,h,pred,false);
  for(int i=0;i<38;i++)pred[i]*=m.scale[i];
 }
 float prevspeed[8]{};
};
