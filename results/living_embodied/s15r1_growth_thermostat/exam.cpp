#include "life.hpp"
#include <numeric>
#include <random>

// Pure read retains oscillator dynamics and the delayed motor pipeline.
// The source life is never stepped by a probe.
void probe270(const Life &source, const double *noise, const double *wind,
              const double *goals, double *result) {
  Life l(source);
  auto &w = l.w;
  auto &b = l.b;
  bool nav = goals != nullptr;
  if (nav) {
    w.goals = goals;
    w.spawn();
  }
  double progress = 0;
  int captures = 0;
  F x[50], u[12];
  double act[12];
  for (int k = 0; k < (nav ? 1 : 6); k++) {
    Z cmd{}, observed{};
    cmd[k / 2] = k % 2 ? -1 : 1;
    w.sublow = 1;
    for (int sec = 270 + (nav ? 0 : 4 * k); sec < (nav ? 330 : 274 + 4 * k);
         sec++) {
      if (sec == 300)
        l.injury(sec);
      Z sum{};
      for (int j = 0; j < 50; j++) {
        auto row = noise + (50 * sec + j) * 62;
        w.obs(x, row);
        auto y = x + 3 * w.N;
        if (nav) {
          double th = atan2(double(y[12]), double(y[11]));
          cmd = {cos(th), sin(th), tanh(2 * th)};
        }
        Z z = instant(y);
        for (int i = 0; i < 3; i++)
          sum[i] += z[i];
        double var = b.tick(x, row + 50, act, false, false, cmd, 0., 0.);
        assert(var == 0.);
        copy_n(act, w.N, u);
        bool cap;
        progress += w.step(u, l.mask, wind + sec * 3, cap, l.torque);
        captures += int(cap);
      }
      auto z = finish(sum);
      for (int i = 0; i < 3; i++)
        observed[i] += z[i] / 4;
    }
    if (!nav) {
      auto p = result + 7 * k;
      copy_n(observed.data(), 3, p);
      p[3] = w.sublow > 0;
      double len = sqrt(sq(observed));
      p[4] = len ? cmd[k / 2] * observed[k / 2] / len : 0.;
      p[5] = sqrt(sq(cmd, observed));
      p[6] = p[3] && p[5] <= .45;
    }
  }
  if (nav) {
    result[0] = progress / 3.; // sum of 3000 tick speeds in m/s -> mean mm/s
    result[1] = captures;
    result[2] = w.sublow > 0;
    result[3] = result[2] && result[0] >= 40;
  }
  assert(l.torque == 0);
  for (int i = 0; i < w.N; i++)
    assert(!memcmp(&b.a[i], &source.b.a[i], sizeof(Channel)));
  assert(!memcmp(b.center, source.b.center, sizeof(b.center)));
  assert(!memcmp(b.beta, source.b.beta, sizeof(b.beta)));
}
extern "C" void exams(int ns, int winner, const F *g, const double *noise,
                      const double *wind, const double *goals, double *uk,
                      Record *logs, double *recall, double *nav,
                      double *times) {
  model(3);
  model(4);
#pragma omp parallel for num_threads(32) schedule(dynamic, 1)
  for (int i = 0; i < ns * 25; i++) {
    int s = i / 25, a = i / 5 % 5, f = i % 5;
    auto n = noise + s * 16500 * 62;
    auto w = wind + s * 990;
    double scores[3];
    vector<Record> other(330);
    vector<double> timing(16500);
    int arm = a == 4 ? winner : a;
    auto exam = [&](bool second) {
      auto fork = [&](const Life &source) {
        probe270(source, n, w, second ? goals + s * 4096 : nullptr,
                 second ? nav + i * 4 : recall + i * 42);
      };
      runlife<true>(arm, f, g + arm * 61, 330, n, w,
                    second ? scores : uk + 3 * i,
                    second ? other.data() : logs + 330 * i, fork, a == 4,
                    second ? timing.data() : times + i * 16500);
    };
    exam(false);
    exam(true);
    assert(!memcmp(scores, uk + 3 * i, sizeof(scores)));
    assert(!memcmp(other.data(), logs + 330 * i, 330 * sizeof(Record)));
  }
}

extern "C" void mathcheck(double *out) {
  mt19937_64 rand(314159);
  normal_distribution<double> norm;
  auto draw = [&]() { return norm(rand); };
  F g[61];
  auto filldna = [&]() {
    for (auto &x : g)
      x = draw();
  };
  double perm = 0, odd = 0, zero = 0, mirror = 0, response = 1e9;
  for (int test = 0; test < 100000; test++) {
    filldna();
    Gene gene(g);
    double w = draw(), s = draw(), t = draw(), e = draw(), ctx = draw(),
           tau = draw();
    auto u = gene.change(w, s, t, e, ctx, tau),
         v = gene.change(-w, -s, -t, -e, ctx, tau),
         z = gene.change(0, 0, 0, 0, ctx, tau);
    for (int j = 0; j < 3; j++) {
      odd = max(odd, abs(u[j] + v[j]));
      zero = max(zero, abs(z[j]));
    }
  }
  for (int trial = 0; trial < 48; trial++) {
    filldna();
    int n = 6 + 2 * (trial % 4);
    vector<int> p(n);
    iota(p.begin(), p.end(), 0);
    shuffle(p.begin(), p.end(), rand);
    Brain a(n, g), b(n, g);
    for (int t = 0; t < 96; t++) {
      F x[50], y[50];
      double z[12], zp[12], u[12], v[12];
      for (int i = 0; i < 3 * n + 14; i++)
        x[i] = y[i] = draw();
      for (int i = 0; i < n; i++)
        z[i] = draw();
      for (int i = 0; i < n; i++) {
        zp[i] = z[p[i]];
        for (int j = 0; j < 3; j++)
          y[j * n + i] = x[j * n + p[i]];
      }
      Z cmd{draw(), draw(), draw()};
      double reward = draw();
      double first = a.tick(x, z, u, true, t < 60, cmd, reward, .7);
      double second = b.tick(y, zp, v, true, t < 60, cmd, reward, .7);
      perm = max(perm, abs(first - second));
      for (int i = 0; i < n; i++)
        perm = max(perm, abs(u[p[i]] - v[i]));
      if (t == 59) {
        Brain saved = a;
        for (int j = 0; j < 24; j++)
          saved.tick(x, z, u, true, false, cmd, reward, 1.);
        for (int i = 0; i < n; i++)
          assert(!memcmp(saved.a[i].syn, a.a[i].syn, sizeof(a.a[i].syn)));
        assert(memcmp(saved.center, a.center, sizeof(a.center)));
      }
    }
  }
  F x[50]{};
  double z[12]{}, u[12]{};
  filldna();
  Brain ref(8, g);
  ref.tick(x, z, u, false, false, {}, 0, 0);
  const int axis[] = {1, 2, 4, 5};
  for (int j = 0; j < 4; j++) {
    Brain a(8, g), b(8, g);
    x[24 + axis[j]] = .3f;
    a.tick(x, z, u, false, false, {}, 0, 0);
    x[24 + axis[j]] = -.3f;
    b.tick(x, z, u, false, false, {}, 0, 0);
    x[24 + axis[j]] = 0;
    double delta = 0;
    for (int k = 0; k < 8; k++) {
      mirror = max(mirror, abs(a.mu[k] - b.mu[(k + 4) % 8]));
      delta = max(delta, abs(a.mu[k] - ref.mu[k]));
    }
    response = min(response, delta);
    out[5 + j] = delta;
  }
  Atlas a;
  a.size = 24;
  a.volume();
  assert(a.V == 0);
  for (auto &v : a.c)
    v = Z{.2, .3, -1.1};
  a.volume();
  assert(a.V == 0);
  Atlas one;
  one.choose(1, false);
  one.update({1., 0, 0}, false);
  assert(!one.q[0] && one.size == 1);
  one.update({1., 0, 0}, true);
  assert(one.size == 2 && abs(one.V - .5 * log2(1. + .25 / rr)) < 1e-14);
  one.q[0] = .9;
  one.q[1] = .95;
  one.R = .925;
  one.remaining = 0;
  one.choose(.84, false);
  assert(one.front);
  one.update({0., 1., 0}, true);
  assert(one.size == 3 && one.q[0] == .9 && one.q[1] == .95 && one.forced);
  one.choose(.84, false);
  assert(!one.front && one.idx == 2);
  out[0] = perm;
  out[1] = odd;
  out[2] = zero;
  out[3] = mirror;
  out[4] = response;
  assert(perm < 1e-12 && odd == 0 && zero == 0 && mirror < 1e-12 &&
         response > 0);
}
