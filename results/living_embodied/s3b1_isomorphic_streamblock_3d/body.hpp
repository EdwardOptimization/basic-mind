#pragma once
#include "brain.hpp"
FN inline void sense(const R* q,const R* vel,int k,R* y){
 R w=q[3],a=q[4],b=q[5],c=q[6];
 y[0]=vel[0];y[1]=vel[1];y[2]=vel[5];
 y[3]=1-2*(a*a+b*b);y[4]=2*(a*c-b*w);y[5]=2*(b*c+a*w);
 for(int i=0;i<k+3;i++)y[6+i]=vel[3+i];
}
struct Meter{
 R walk,replay,up,sum[8][3],power[8],quiet[6],peak,veto,e[2],ref[2],gap[2],error;
 FN void add(const float* a,Brain &b,const R* q,const R* vel){
  R y[21];sense(q,vel,b.k,y);
  R upright=y[3]>0?1:0;up+=upright;
  int j=int(a[28]),phase=int(a[29]);
  R ac=0,high=0;
  for(int i=0;i<b.k;i++){
    ac+=sq(b.act[i]); high=sb_max(high,sb_abs(b.act[i]));
    if(!std::isfinite(b.act[i])||!std::isfinite(vel[6+i]))error=1;
  }
  ac/=b.k;
  if(!std::isfinite(b.rel+y[0]+y[1]+y[2]+y[3]))error=1;
  if(b.p>R(.5))veto=sb_max(veto,high);
  for(int i=0;i<3;i++){
    R proj=upright*y[i]*a[22+i];
    if(a[31])walk+=proj;
    if(a[30]==2)replay+=proj;
  }
  if(phase==1){quiet[j]+=ac;peak=sb_max(peak,high);}
  if((phase==1||phase==3)&&b.ticks<=25){int l=phase/2;e[l]+=b.err;ref[l]+=b.ref;gap[l]+=b.rel;}
  if(phase==2||phase==4){
   power[j]+=ac;
   for(int i=0;i<3;i++)sum[j][i]+=upright*y[i];
  }
 }
 FN void finish(R* out,int steps,int delay){
  R G=0,K=0,S=0,P=0,H=0,cosine=0,pass=0;
  for(int j=0;j<6;j++){
   R k=sum[j][j/2]*(1-2*(j%2))/175;
   R c=k/(root(sq(sum[j][0])+sq(sum[j][1])+sq(sum[j][2]))/175+R(1e-12));
   G+=power[j];K+=k;S+=quiet[j];cosine+=c;
   pass+=(k>R(.01)&&c>R(.5)&&root(quiet[j]/(25+delay))<R(.05));
   out[14+j]=k;
  }
  out[20]=replay/600;out[21]=root(G/1050);out[22]=walk/600;
  for(int j=6;j<8;j++){P+=power[j];R o=root(power[j]/175);H+=o<R(.05)&&out[21]>=R(.10)&&out[21]>=2*o;}
  out[23]=out[21]/(root(P/350)+R(1e-12));
  out[0]=K/6;out[1]=root(S/(6*(25+delay)));out[2]=H/2;out[3]=root(P/350);out[4]=up/steps;
  out[5]=cosine/6;out[6]=pass/6;out[7]=peak;out[8]=veto;
  out[9]=1-e[0]/ref[0];out[10]=1-e[1]/ref[1];out[11]=gap[0]/150;out[12]=gap[1]/50;out[13]=error;
 }
};
