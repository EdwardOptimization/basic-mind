#pragma once
#include "body.hpp"
struct Corr {
 R xy,x,y,xx,yy,n;
 FN void sample(R a,R b){xy+=a*b;x+=a;y+=b;xx+=a*a;yy+=b*b;n++;}
 FN R r(){R d=(n*xx-x*x)*(n*yy-y*y);return d>0?(n*xy-x*y)/std::sqrt(d):0;}
};
struct Meter {
 R acc[5][6],vec[6][3],rest,tail,stop,up,atp,fail,count,peak,pre,post,nc,ne,it,drop,lift,land,after;
 Corr cf,ci;
 FN void add(const Body& b,int t,int n,const float* a,const R* q,const R* v){
  bool ok=1-2*(sq(q[4])+sq(q[5]))>R(.5);
  up+=ok;
  if(!std::isfinite(norm2(v,7+3*n)+norm2(q,7+n)+b.surp+norm2(b.act,n)))fail=1;
  if(t>=3000&&(t<3750||t>=4200)){
   int k=t<3750?0:1+(t-4200)/750;
   for(int j=0;j<3;j++)if(a[j]){
    int d=2*j+(a[j]<0);
    acc[k][d]+=ok*a[j]*v[j];
    if(!k)for(int l=0;l<3;l++)vec[d][l]+=v[l];
   }
   if(!k)atp+=norm2(b.act,n)/n;
  }
  if(t>=3750&&t<3900)stop+=norm2(v,3)+sq(v[4]);
  if(t>=3800&&t<3900)tail+=norm2(v,3)+sq(v[4]);
  if(t>=3900&&t<4050)drop+=ok*v[3];
  if(t>=4050&&t<4200){
   if(ok&&-v[3]>lift)lift=-v[3];
   if(t>=4175)land+=ok;
  }
  if(t>=1500&&t<3000){
   for(int j=0;j<5;j++)cf.sample(b.pred[j],b.y[j]);
   for(int c=0;c<n;c++)ci.sample(b.uhat[c],b.lag[c]);
  }
  if(t>=4150&&t<4200)pre+=b.surp;
  if(t>4200&&t<=4250)post+=b.surp;
 }
 FN void finish(R* out,int steps){
  for(int k=0;k<5;k++){
   R sum=0,prod=1;
   for(int j=0;j<3;j++){
    R x=(acc[k][2*j]+acc[k][2*j+1])/250;
    sum+=x;prod*=x>0?x:0;
    if(!k){out[10+2*j]=acc[k][2*j]/125;out[11+2*j]=acc[k][2*j+1]/125;}
   }
   out[k?(k<3?k+2:k+21):0]=R(.25)*(sum/3)+R(.75)*std::cbrt(prod);
   if(!k)out[5]=sum/3;
  }
  R cos6=0;
  for(int i=0;i<6;i++){R d=std::sqrt(norm2(vec[i],3));if(d>0)cos6+=(1-2*(i%2))*vec[i][i/2]/d;}
  out[1]=std::sqrt(tail/100);out[27]=std::sqrt(stop/150);out[2]=up/steps;out[9]=atp/750;
  out[6]=1000*drop/150;out[7]=land==25&&after?1000*lift:0;out[8]=cos6/6;
  out[16]=cf.r();out[17]=ci.r();out[18]=nc;out[19]=ne;
  out[20]=pre/50;out[21]=post/50;out[22]=it;out[23]=after;
  out[28]=fail;out[29]=count;out[30]=peak;
 }
};

FN inline void imu(const R* q,const R* g,R* out){
 R w=q[3],x=q[4],y=q[5],z=q[6];
 R gx=-g[0]/R(9.81),gy=-g[1]/R(9.81),gz=-g[2]/R(9.81);
 out[0]=gx*(1-2*(y*y+z*z))+gy*2*(x*y+w*z)+gz*2*(x*z-w*y);
 out[1]=gx*2*(x*y-w*z)+gy*(1-2*(x*x+z*z))+gz*2*(y*z+w*x);
}
