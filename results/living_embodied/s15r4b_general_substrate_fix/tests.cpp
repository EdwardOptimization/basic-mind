#include "brain.hpp"
#include <cassert>
#include <cstring>
#include <random>
using namespace infant;
extern "C" void checkmath(int a, const float *dna) {
  Gene g(dna, a);
  std::mt19937 rng(817 + a);
  std::normal_distribution<double> R;
  Sensor pos{}, neg{};
  for (int t = 0; t < 100000; t++) {
    double x = R(rng), y = R(rng), z = R(rng), u = R(rng), c = R(rng),
           tau = t & 1 ? 1 : g.bal;
    auto p = g.change(x, y, z, u, c, tau), m = g.change(-x, -y, -z, -u, c, tau),
         d = g.change(0, 0, 0, 0, c, tau);
    for (int j = 0; j < 3; j++)
      assert(p[j] == -m[j] && d[j] == 0);
    assert(pos.read(x, t == 0, true) == -neg.read(-x, t == 0, true));
    assert(soft(x) == -soft(-x));
  }
}
extern "C" void tracebrain(int a, int n, int T, const float *dna,
                           const double *data, double *out) {
  Brain b(n, dna, a);
  for (auto &c : b.a)
    for (auto &s : c.syn)
      assert(!s.w && !s.s1 && !s.s2 && !s.e && !s.lag);
  for (auto v : b.state)
    assert(v == 0);
  for (int t = 0; t < T; t++, data += 68, out += 52) {
    Z z{data[62], data[63], data[64]};
    out[12] = b.tick(data, data + 50, out, data[66], data[67], z, data[65]);
    std::copy_n(b.last.data() + 3, 8, out + 13);
    std::copy_n(b.feat, b.g.general ? 13 : 19, out + 21);
    if(b.g.scale) for(int j=0;j<n;j++) { auto &s=b.a[j].dq; double v=(data[n+j]-s.mu)/(sqrt(s.var)+1e-5); out[40+j]=.20*copysign(log1p(std::abs(v)),v); }
  }
}
extern "C" void relative_trace(int n, int T, const float *x, double *out) {
  Sensor s[20]{};
  for(int t=0;t<T;t++)
    for(int j=0;j<n;j++) *out++ = s[j].read(*x++,t==0,t<T-16);
}
