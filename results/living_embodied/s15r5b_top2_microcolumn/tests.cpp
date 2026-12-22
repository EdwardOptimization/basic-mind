#include "brain.hpp"
#include <cassert>
#include <cstring>
#include <random>
using namespace infant;
extern "C" void checkmath(int a, const float *dna) {
  Gene g(dna, a);
  std::mt19937 rng(817 + a);
  std::normal_distribution<double> R;

  for (int t = 0; t < 100000; t++) {
    double x = R(rng), y = R(rng), z = R(rng), u = R(rng), c = R(rng),
           tau = t & 1 ? 1 : g.bal;
    auto p = g.change(x, y, z, u, c, tau), m = g.change(-x, -y, -z, -u, c, tau),
         d = g.change(0, 0, 0, 0, c, tau);
    for (int j = 0; j < 3; j++)
      assert(p[j] == -m[j] && d[j] == 0);

    assert(soft(x) == -soft(-x));
  }
}
extern "C" void tracebrain(int a, int n, int T, const float *dna,
                           const double *data, double *out) {
  Brain b(n, dna, a);
  for (auto &c : b.a)
    for (auto &s : c.syn)
      assert(!s.w && !s.s1 && !s.s2 && !s.e && !s.lag);

  if(b.g.grow) assert(!b.active && !b.nov && !b.cooldown);
  auto isolated=[&](){
    for(int k=b.active;k<b.cap;k++){
      assert(!b.beta[k] && !b.h[k][0] && !b.h[k][1]);
      for(double z:b.center[k]) assert(!z);
      for(int j=2*k;j<2*k+2;j++){
        assert(!b.feat[j]);
        for(auto &c:b.a){
          auto s=c.syn[j];
          assert(!s.w&&!s.s1&&!s.s2&&!s.e&&!s.lag);
        }
      }
    }
  };
  isolated();
  if(b.g.general) for(auto &h:b.h) assert(!h[0]&&!h[1]);
  for (int t = 0; t < T; t++, data += 68, out += 52) {
    Z z{data[62], data[63], data[64]};
    auto before=b;
    out[12]=b.tick(data,data+50,out,data[66],data[67],z,data[65]);
    out[13]=b.active; out[14]=b.nov; out[15]=b.cooldown;
    isolated();
    if(!data[66]){
      assert(b.active==before.active && b.nov==before.nov && b.cooldown==before.cooldown);
      assert(!memcmp(b.center,before.center,sizeof(b.center))&&!memcmp(b.beta,before.beta,sizeof(b.beta)));
    }
    if(!data[67]) for(int j=0;j<n;j++)
      assert(!memcmp(b.a[j].syn,before.a[j].syn,sizeof(b.a[j].syn)));
    // Independent ranking from pre-update state, including new columns.
    std::vector<std::pair<double,int>> rank;
    for(int k=0;k<b.active;k++) {
      double dist=0;
      if(k<before.active) for(int j=0;j<11;j++){
        double delta=b.last[j]-before.center[k][j];
        dist+=delta*delta;
      }
      rank.emplace_back(before.beta[k]*dist,k);
    }
    std::sort(rank.begin(),rank.end());
    int winners=0;
    double ps=0, ss=0, mx=0;
    for(int k=0;k<b.active;k++){
      double p=out[16+k]=b.mu[k];
      assert((p>0)==(k==rank[0].second || (b.active>1 && k==rank[1].second)));
      winners+=p>0; ss+=p*p; ps+=p; mx=std::max(mx,p);
      if(!p) {
        assert(b.center[k]==before.center[k] && b.beta[k]==before.beta[k]);
        assert(!b.feat[2*k] && !b.feat[2*k+1]);
      }
      for(int j=2*k;j<2*k+2;j++) for(int i=0;i<n;i++){
        auto &s=b.a[i].syn[j]; auto &r=before.a[i].syn[j];
        if(!p) assert(s.w==r.w && s.s1==r.s1 && s.s2==r.s2);
        if(data[67]){
          assert(s.e==b.g.trace*r.e+r.lag);
          if(!p) assert(s.lag==0);
        }
      }
    }
    assert(winners==std::min(2,b.active) && std::abs(ps-1)<1e-12);
    assert(ss>=.5-1e-6 && mx>=.5);
  }
}
extern "C" void tiecheck(int arm,const float *dna){
  Brain b(6,dna,arm);
  b.active=8;
  double x[50]{}, eps[6]{}, o[6]{};
  for(int k=0;k<8;k++){b.center[k]={}; b.beta[k]=1;}
  b.tick(x,eps,o,true,true,{},0);
  assert(b.mu[0]==.5 && b.mu[1]==.5);
  for(int k=2;k<8;k++) assert(!b.mu[k]);
}
