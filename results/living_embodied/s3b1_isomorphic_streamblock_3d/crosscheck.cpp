#include "brain.hpp"
#include <cstring>
#include <algorithm>
// Side by side with the untouched reference, including plastic weights.
extern "C" double compare(const float *dna,int arm,const float *f,const float *packet,const float *y,int k,int n){
 Brain b{};b.init(dna,f,n,k,arm);
 StreamBlock<16,128> ref{};
 Rng rng(881);ref.init(b.g,n,rng);
 for(int i=0;i<n;i++)ref.m_out[i]=b.mp[i];
 for(int i=0;i<n;i++)for(int j=0;j<16;j++)ref.W_ff[i][j]=f[16*i+j];
 double error=0;
 auto check=[&](double x,double z){error=std::max(error,std::abs(x-z));};
 for(int t=0;t<500;t++){
    R s[21];
    for(int j=0;j<21;j++)s[j]=y[t*21+j];
    auto a=packet+32*t;
    if(a[27]==1)ref.reset_state();
    b.step(a,s,1);
    if(a[30]==1)continue;
    auto rel=ref.step(b.g,b.x,nullptr,a[26]!=0&&a[30]!=0);
    check(b.rel,rel);
    for(int i=0;i<n;i++){
      check(b.v[i],ref.v[i]);check(b.sst[i],ref.s_sst[i]);check(b.h[i],ref.h[i]);check(b.b[i],ref.b[i]);
      for(int j=0;j<16;j++){check(b.ff[i][j],ref.W_ff[i][j]);check(b.pred[j][i],ref.W_pred[j][i]);}
    }
 }
 return error;
}
