#pragma once
#include "body.hpp"
FN inline void velocity(bool hand,const R* q,const R* v,R* y){
 if(!hand){y[0]=v[0];y[1]=v[1];y[2]=R(.20)*v[5];return;}
 R r[3];
 for(int j=0;j<3;j++)r[j]=2*(q[4+(j+1)%3]*v[3+(j+2)%3]-q[4+(j+2)%3]*v[3+(j+1)%3]);
 for(int j=0;j<3;j++)y[j]=v[3+j]+q[3]*r[j]+q[4+(j+1)%3]*r[(j+2)%3]-q[4+(j+2)%3]*r[(j+1)%3];
}
struct Corr {
 R xy,x,y,xx,yy,n;
 FN void sample(R a,R b){xy+=a*b;x+=a;y+=b;xx+=a*a;yy+=b*b;n++;}
 FN R r(){R d=(n*xx-x*x)*(n*yy-y*y);return d>0?(n*xy-x*y)/std::sqrt(d):0;}
};
struct Meter {
 R acc[3][6],stop,up,atp,fail,count,peak,pre,post,dead[2],live[2],nc,ne,it;
 Corr cf,ci;
 FN void add(const Body& b,int t,int n,const float* a,const R* q,const R* v){
  bool hand=n>=16;int cut=hand?1800:1950;
  R ok=hand?(sq(q[0])+sq(q[1])<R(.007225)&&q[2]>R(.015)&&q[2]<R(.135)):(1-2*(sq(q[4])+sq(q[5]))>0);
  up+=ok;
  if(!std::isfinite(norm2(v,3)+norm2(q,7)+b.surp+norm2(b.act,n)))fail=1;
  if(t>=1200&&(t<1800||t>=cut)){
    int k=t<cut?0:1+(t-cut)/750;
    int phase=t<cut?(t-1200)%100:(t-cut)%125;
    if(!hand||phase>=10)for(int j=0;j<3;j++)if(a[j])
     acc[k][2*j+(a[j]<0)]+=ok*a[j]*v[j]*(hand?2/(norm2(v,3)+1+R(1e-8)):1);
    if(k==0)atp+=norm2(b.act,n)/n;
  }
  if(t>=1800&&t<cut)stop+=norm2(v,3);
  if(t>=600&&t<1200){
   for(int j=0;j<3;j++)cf.sample(b.pred[j],b.y[j]);
   for(int c=0;c<n;c++)ci.sample(b.uhat[c],b.lag[c]);
  }
  if(t>=cut-50&&t<cut)pre+=b.surp;
  if(t>cut&&t<=cut+50)post+=b.surp;
  if(t==cut-1||t==cut+1499){
   int i=t>=cut,width=hand?4:2;
   for(int c=0;c<n;c++){
    R f=0;for(int j=0;j<3;j++)f+=norm2(b.fwd[j][c],5);
    if(c>=int(a[31])&&c<int(a[31])+width)dead[i]+=std::sqrt(f)/width;
    else live[i]+=std::sqrt(f)/(n-width);
   }
  }
 }
 FN void finish(R* out,int steps,bool hand){
  for(int k=0;k<3;k++){
   R sum=0,prod=1;
   for(int j=0;j<3;j++){
    R d=(k?125:100)-(hand?10:0);
    R x=(acc[k][2*j]+acc[k][2*j+1])/(2*d);
    sum+=x;prod*=x>0?x:0;
    if(!k){out[10+2*j]=acc[k][2*j]/d;out[11+2*j]=acc[k][2*j+1]/d;}
   }
   out[k?k+2:0]=R(.25)*(sum/3)+R(.75)*std::cbrt(prod);
   out[5+k]=sum/3;
  }
  out[1]=std::sqrt(stop/150);out[2]=up/steps;out[9]=atp/600;
  out[16]=cf.r();out[17]=ci.r();out[18]=nc;out[19]=ne;
  out[20]=pre/50;out[21]=post/50;out[22]=it;
  out[24]=dead[0];out[25]=dead[1];out[26]=live[0];out[27]=live[1];
  out[28]=fail;out[29]=count;out[30]=peak;
 }
};
