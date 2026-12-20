#include "brain.hpp"
#include <random>
#include <cstdio>
#include <cstdint>
int main(){
 std::mt19937 rng(4501);std::normal_distribution<float> norm;
 float asym=0,zero=0;int neq=0;
 for(int i=0;i<100000;i++){
  float z[D];for(float&v:z)v=norm(rng);
  Genes g(z);
  float t=norm(rng),e=norm(rng),c=norm(rng),p=norm(rng);
  float a=odd(t,e,c,p,g.rate,g.sat,g.causal);
  float b=odd(-t,e,-c,p,g.rate,g.sat,g.causal);
  float d=odd(0,e,0,p,g.rate,g.sat,g.causal);
  asym=std::max(asym,abs(a+b));zero=std::max(zero,abs(d));
  if(!std::isfinite(a+b+d))return 1;
 }
 Model m;FILE*f=fopen("raw/model.bin","rb");if(!f||fread(&m,sizeof(m),1,f)!=1)return 1;fclose(f);
 Brain a,b;float z[D]={};Genes g(z);
 for(int i=0;i<100000;i++){
  struct Input{float x[38],torque[8];} one,two;
  float u[8],v[8],base[8],noise[40];
  for(float&x:one.x)x=norm(rng); for(float&x:noise)x=norm(rng);
  for(float&t:one.torque)t=norm(rng);
  memcpy(&two,&one,sizeof(one));for(float&t:two.torque)t=100*norm(rng);
  float speed=norm(rng);
  a.tick(m,g,true,true,true,false,one.x,speed,noise,u,base);
  b.tick(m,g,true,true,true,false,two.x,speed,noise,v,base);
  neq+=memcmp(u,v,sizeof(u))!=0;
 }
 printf("{\"n\":100000,\"odd\":%g,\"zero\":%g,\"counterfactual_diff\":%d}\n",asym,zero,neq);
 return neq||asym>=1e-6f||zero>=1e-6f;
}
