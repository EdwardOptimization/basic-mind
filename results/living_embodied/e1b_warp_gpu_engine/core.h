#pragma once
#include <cmath>
#ifdef __CUDACC__
#define F __device__ __forceinline__
#else
#define F inline
#endif
constexpr int N=128,K=3,S=4,D=4,J=S*8*D,NR=18, NG=512, STR=41+J;
struct Syn {float w,a,b,ou;};
struct State {
 float mu[N],q[K][N],ev[K],z[K],prev[8],expect[8],err[8],cnt[8];
 Syn u[J];
 float gx,gy,old,score,td,base,mod,feat[D],gain[S],out[NR];
 int active,mask,cap,t,was;
};
struct Config {int seedidx,dead,end,mode;};
F float clip(float x,float l){return fminf(l,fmaxf(-l,x));}
F float sig(float x){return .5f+.5f*tanhf(x*.5f);}
F void neural(const float *p, float x,float a,float b,float pre,float w,float td,float m,float *o){
 // Antisymmetrise the learned map in all signed exploration channels.
 float r0=0,r1=0,r2=0;
 for(int j=0;j<4;j++){
  const float *l=p+j*8;
  float e=l[3]*pre+l[4]*w+l[5]*td+l[6]*m+l[7];
  float odd=l[0]*x+l[1]*a+l[2]*b;
  float y=.5f*(tanhf(e+odd)-tanhf(e-odd));
  r0+=p[32+j]*y;r1+=p[36+j]*y;r2+=p[40+j]*y;
 }
 o[0]=tanhf(r0);o[1]=tanhf(r1);o[2]=tanhf(r2);
}
F void plastic(Syn &s,const float*p,float pre,float td,float mod){
 float o[3];neural(p,s.ou,s.a,s.b,pre,s.w,td,mod,o);
 float rate=.002f+.018f*sig(p[44]+p[45]*mod);
 s.w=clip(s.w+rate*o[0],.9f);
 s.a+=sig(p[46]+p[47]*mod-1.4f)*(o[1]-s.a);
 s.b+=sig(p[48]+p[49]*mod-2.5f)*(o[2]-s.b);
}
F void spawn(State &s,const float*goals,float x,float y){
 s.gx=x+goals[2*(s.cap%NG)];s.gy=y+goals[2*(s.cap%NG)+1];s.cap++;
}
template<class T> F void observe(State&s,const T*q,const T*v,const T*r,const float*env,const float*goals,float*x){
 if(!s.t)spawn(s,goals,q[0],q[1]);
 float w=r[0],a=r[1],b=r[2],c=r[3];
 float xx=1-2*(b*b+c*c),xy=2*(a*b-w*c),xz=2*(a*c+w*b);
 float yx=2*(a*b+w*c),yy=1-2*(a*a+c*c),yz=2*(b*c-w*a);
 float zx=2*(a*c-w*b),zy=2*(b*c+w*a),zz=1-2*(a*a+b*b);
 float dx=s.gx-q[0],dy=s.gy-q[1],l=sqrtf(dx*dx+dy*dy);
 s.old=l;
 float den=fmaxf(1e-8f,l*sqrtf(xx*xx+yx*yx));
 for(int i=0;i<8;i++){x[i]=q[7+i];x[i+8]=v[6+i]*.05f;x[16+i]=s.prev[i];}
 x[24]=zz;x[25]=-zx;x[26]=-zy;x[27]=-zz;
 for(int j=0;j<3;j++)x[28+j]=v[3+j]*.2f;
 x[31]=xx*v[0]+yx*v[1]+zx*v[2];x[32]=xy*v[0]+yy*v[1]+zy*v[2];x[33]=xz*v[0]+yz*v[1]+zz*v[2];
 x[34]=q[2];x[35]=(dx*xx+dy*yx)/den;x[36]=(dy*xx-dx*yx)/den;x[37]=fminf(2,l);
 for(int j=0;j<38;j++)x[j]+=env[j];
}
F bool pure(int t,int end){return t>=end-(end==8500?1250:1500)&&t<end;}
F void detect(State&s,const float*x,Config c){
 int cand=0,release=0;float r=0;
 for(int i=0;i<8;i++){
  float vel=fabsf(x[8+i]),err=fabsf(x[8+i]-s.expect[i]);
  if(vel<.017f){s.cnt[i]++;s.err[i]+=err;}else{s.cnt[i]=s.err[i]=0;}
  if(s.cnt[i]>=10 && s.err[i]>.105f*s.cnt[i])cand|=1<<i;
  if((s.mask>>i&1)&&vel>.08f)release=1;
  r=fmaxf(r,err);
 }
 if(release){s.mask=0;for(int i=0;i<8;i++)s.cnt[i]=s.err[i]=0;}
 else if(!s.mask)s.mask=cand;
 s.active=s.mask!=0 && c.mode!=2;
 s.mod+=.08f*(tanhf(r*3)-s.mod);
 if(s.active){
  if(s.t<1500)s.out[6]++;
  else if(s.t<3000)s.out[7]++;
  else if(s.t>=c.end)s.out[8]=(s.t-c.end+1)*20;
  else s.out[9]++;
 }
}
F void context(State&s){
 float best=-1e9f,next=-1e9f;
 int i0=0,i1=1;
 for(int k=0;k<S;k++){
  float a=(k&1?s.z[0]:-s.z[0])+(k&2?s.z[1]:-s.z[1]);
  if(a>best){next=best;i1=i0;best=a;i0=k;}
  else if(a>next){next=a;i1=k;}
  s.gain[k]=0;
 }
 s.gain[i0]=.5f+.5f*tanhf(.5f*(best-next));s.gain[i1]=1-s.gain[i0];
 for(int j=0;j<K;j++)s.feat[j]=s.z[j];
 s.feat[3]=1;
}
F void action(State&s,Config c,int i,const float*y,const float*env,const float*p,float*x){
 float residual=0;
 if(s.active){
  for(int k=0;k<S;k++){
   if(s.gain[k]<=0)continue;
   for(int j=0;j<D;j++){
    int idx=(k*8+i)*D+j; Syn&z=s.u[idx];
    float noise=0;
    if(!pure(s.t,c.end)){
      float rho=.91f+.085f*sig(p[50]);
      z.ou=rho*z.ou+sqrtf(1-rho*rho)*env[41+idx];
      noise=(.055f+.16f*sig(p[51]))*z.ou;
    }
    residual+=s.gain[k]*s.feat[j]*(z.w+noise);
   }
  }
 }
 x[38+i]=s.prev[i]=tanhf(y[i]+residual);
}
template<class T> F void result(State&s,Config c,const T*q,const float*goals){
 float dx=s.gx-q[0],dy=s.gy-q[1],dist=sqrtf(dx*dx+dy*dy),v=(s.old-dist)*50;
 if(dist<.22f)spawn(s,goals,q[0],q[1]);
 int t=s.t++,dt=t-3000;
 float *o=s.out;
 if(t<1500)o[0]+=v;
 else if(t<3000)o[1]+=v;
 else if(t<c.end){
  if(dt>=1500&&dt<3000)o[2]+=v;
  if(t>=c.end-(c.end==8500?2500:3000))o[3]+=v;
  if(pure(t,c.end))o[4]+=v;
  o[5]+=v;
  if(1-2*(q[4]*q[4]+q[5]*q[5])<=0)o[10]=1;
  o[11]+=1-o[10];
 }else o[12]+=v;
 if(s.active && !pure(t,c.end)&&c.mode==0){
  s.td=v-s.base;s.base+=.005f*s.td;o[13]++;
  if(t<1500)o[14]++;
 }
 o[15]=s.cap;o[16]=s.t;
}
F void update(State&s,Config c,int idx,const float*p){
 if(!s.active||pure(s.t-1,c.end)||c.mode!=0)return;
 float g=s.gain[idx/(8*D)];
 if(g>0)plastic(s.u[idx],p,g*s.feat[idx%D],s.td,s.mod);
}
