#include "life.hpp"
#include <numeric>
#include <random>
extern "C" void tests(const float *genes, double *result) {
  mt19937_64 rng(153002);
  normal_distribution<double> dist(0, 1);
  auto rnd = [&]() { return dist(rng); };
  double delta = 0, odd = 0, drift = 0, pose = 0, signal = 1;
  auto cmp = [&](double x, double y) {
    assert(isfinite(x) && isfinite(y));
    delta = max(delta, abs(x - y));
  };
  for (int test = 0; test < 48; test++) {
    int n = 6 + 2 * (test % 4);
    auto g = genes + 60 * (test % 3);
    Brain b(n, g), c = b;
    vector<int> p(n);
    iota(p.begin(), p.end(), 0);
    shuffle(p.begin(), p.end(), rng);
    for (int step = 0; step < 100; step++) {
      F x[64]{}, y[64]{};
      double eps[12], eta[12], a[12], d[12];
      for (int k = 0; k < 3 * n + 11; k++)
        y[k] = x[k] = rnd() * .1;
      for (int i = 0; i < n; i++)
        eps[i] = rnd();
      for (int i = 0; i < n; i++) {
        for (int j = 0; j < 3; j++)
          y[j * n + i] = x[j * n + p[i]];
        eta[i] = eps[p[i]];
      }
      Z z{rnd(), rnd(), rnd(), rnd()};
      double u = .4, loss = .75;
      cmp(b.tick(x, eps, a, true, true, z, u, loss),
          c.tick(y, eta, d, true, true, z, u, loss));
      for (int i = 0; i < n; i++) {
        cmp(a[p[i]], d[i]);
        for (int k = 0; k < 21; k++) {
          auto &r = b.a[p[i]].syn[k], &s = c.a[i].syn[k];
          cmp(r.w, s.w);
          cmp(r.s1, s.s1);
          cmp(r.s2, s.s2);
          cmp(r.e, s.e);
          cmp(r.lag, s.lag);
        }
      }
    }
  }
  for (int a = 0; a < 3; a++) {
    for (int j = 0; j < 4; j++) {
      Brain b(8, genes + 60 * a), c = b;
      double eps[8]{}, u[8]{};
      F x[64]{};
      int ix = 24 + (j < 2 ? 1 + j : 2 + j);
      x[ix] = .4;
      b.tick(x, eps, u, false, false, {}, 0, 1);
      x[ix] = -.4;
      c.tick(x, eps, u, false, false, {}, 0, 1);
      double value = 0;
      for (int k = 0; k < 8; k++) {
        pose = max(pose, abs(b.mu[k] - c.mu[(k + 4) % 8]));
        value += abs(b.mu[k] - c.mu[k]);
      }
      signal = min(signal, value);
    }
  }
  for (int k = 0; k < 100000; k++) {
    Gene g(genes + 60 * (k % 3));
    double w = rnd(), s = rnd(), t = rnd(), e = rnd(), ctx = abs(rnd()),
           tau = abs(rnd());
    auto x = g.change(w, s, t, e, ctx, tau),
         y = g.change(-w, -s, -t, -e, ctx, tau),
         z = g.change(0, 0, 0, 0, ctx, tau);
    for (int i = 0; i < 3; i++) {
      odd = max(odd, abs(x[i] + y[i]));
      drift = max(drift, abs(z[i]));
    }
  }
  Atlas m;
  assert(m.size == 1 && m.V == 0 && m.R == 0);
  m.update({.45, 0, 0, 0}, {}, true);
  assert(m.size == 1 && m.V == 0);
  m.update({1, 0, 0, 0}, {}, false);
  assert(m.size == 1);
  m.update({1, 0, 0, 0}, {}, true);
  assert(m.size == 2 && abs(m.V - .5 * log2(1 + 1 / (2 * rr))) < 1e-14);
  for (int i = 0; i < 1000; i++)
    m.update({rnd(), rnd(), rnd(), rnd()}, {}, true);
  assert(m.size == 24);
  result[0] = delta;
  result[1] = pose;
  result[2] = signal;
  result[3] = odd;
  result[4] = drift;
}
