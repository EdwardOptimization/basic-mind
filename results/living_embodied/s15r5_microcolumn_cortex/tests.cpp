#include "brain.hpp"
#include <cassert>
#include <cstring>
#include <random>
#define infant oldr4b
#include "r4b_reference.hpp"
#undef infant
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
  oldr4b::Brain old(n,dna,0);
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
    if(a==0){
      double ref[12];
      double var=old.tick(data,data+50,ref,data[66],data[67],z,data[65]);
      assert(var==out[12]&&!memcmp(out,ref,n*sizeof(double)));
      for(int j=0;j<n;j++) assert(!memcmp(b.a[j].syn,old.a[j].syn,21*sizeof(Syn)));
    }
  }
}
