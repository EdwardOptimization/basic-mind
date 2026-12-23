#pragma once
#include "body.hpp"
struct Corr {
 R xy,x,y,xx,yy,n;
 FN void sample(R a,R b){xy+=a*b;x+=a;y+=b;xx+=a*a;yy+=b*b;n++;}
 FN R r(){R d=(n*xx-x*x)*(n*yy-y*y);return d>0?(n*xy-x*y)/std::sqrt(d):0;}
};
struct Meter {
 R acc[6][3],stop,up,k[4],atp,fail,count,peak,pre,post,sp,sqpost,dead[2],live[2],fw,iv,high;
 Corr cf,ci;
 FN void add(const Body& b,int t,int n,const float* a,const R* v,R vertical){
  R ok=vertical>0;up+=ok;
  if(!std::isfinite(vertical+v[0]+v[1]+v[2]+b.surp))fail=1;
  if(t>=1800&&t<2550){
   for(int j=0;j<3;j++)if(a[j])for(int l=0;l<3;l++)acc[2*j+(a[j]<0)][l]+=ok*v[l];
   atp+=norm2(b.act,n)/n;
  }
  if(t>=2550&&t<2700)stop+=norm2(v,3);
  if(t>=2700)for(int j=0;j<3;j++)k[(t-2700)/750]+=ok*a[j]*v[j];
  if(t>=900&&t<1800){
   for(int j=0;j<3;j++)cf.sample(b.pred[j],b.y[j]);
   for(int c=0;c<n;c++)ci.sample(b.uhat[c],b.lag[c]);
  }
  if(t>=2650&&t<2700){pre+=b.surp;sp+=b.sigma;}
  if(t>=2701&&t<2751){post+=b.surp;sqpost+=b.sigma;}
  if(t==2699||t==4199){
   int i=t==4199;
   for(int c=0;c<n;c++){
    R f=sq(b.fwd[0][c])+sq(b.fwd[1][c])+sq(b.fwd[2][c]);
    if(c==int(a[31])||c==int(a[31])+1)dead[i]+=std::sqrt(f)/2;
    else live[i]+=std::sqrt(f)/(n-2);
    if(!i){fw+=f;iv+=norm2(b.inv[c],9);}
   }
  }
  for(int c=0;c<n;c++)if(!std::isfinite(b.act[c]))fail=1;
 }
 FN void finish(R* out,int steps){
  R K=0,cs=0,pass=0;
  for(int j=0;j<6;j++){
   R p=(1-2*(j%2))*acc[j][j/2]/125;
   R c=p/(std::sqrt(norm2(acc[j],3))/125+R(1e-12));
   K+=p;cs+=c;pass+=p>R(.01)&&c>R(.5);
   out[10+j]=p;
  }
  out[0]=K/6;out[1]=std::sqrt(stop/150);out[2]=up/steps;
  for(int i=0;i<4;i++)out[3+i]=k[i]/750;
  out[7]=cs/6;out[8]=pass/6;out[9]=atp/750;
  out[16]=cf.r();out[17]=ci.r();out[18]=std::sqrt(fw);out[19]=std::sqrt(iv);
  out[20]=pre/50;out[21]=post/50;out[22]=sp/50;out[23]=sqpost/50;
  out[24]=dead[0];out[25]=dead[1];out[26]=live[0];out[27]=live[1];
  out[28]=fail;out[29]=count;out[30]=peak;out[31]=high;
 }
};
