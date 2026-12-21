#include "infant.hpp"
#include <random>
#include <cstdio>
using namespace infant;
int main(){
  constexpr int n=8;
  float dna[G]{};
  Brain b(n,dna,2);
  std::mt19937_64 rng(152021);
  std::normal_distribution<double> z;
  double out[n]{}, noise[n];
  for(int t=0;t<500;t++){
    float x[3*n+14];
    for(auto &v:x)v=.08*z(rng);
    auto y=x+3*n; y[0]=1;y[3]=-1;y[10]+=.21;y[11]+=1;y[13]+=.9;
    for(auto &v:noise)v=z(rng);
    b.tick(x,noise,out,true,true);
    assert(b.feat[16]==0 && b.feat[19]==0);
    if(t==49||t==499){
      int nact=0,rh=0,tr=0;
      for(auto &c:b.a)for(int j=0;j<J;j++){
        auto &s=c.syn[j];
        assert(!s.w&&!s.s1&&!s.s2);
        if(s.m>0){nact++;rh+=j<16;tr+=j>=16&&j<30;}
      }
      if(t==499)assert(nact>=5*n&&nact<=20*n&&rh>0&&tr>0);
      printf("seconds=%d active/channel=%.3f rhythm/channel=%.3f trunk/channel=%.3f\n",(t+1)/50,nact/double(n),rh/double(n),tr/double(n));
    }
  }
}
