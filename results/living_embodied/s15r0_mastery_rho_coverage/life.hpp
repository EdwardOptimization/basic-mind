#pragma once
#include "brain.hpp"
#include "world.hpp"
using namespace infant;
static_assert(mjVERSION_HEADER == 4002000);
#ifdef NDEBUG
#error assertions required
#endif
constexpr double rr = .45 * .45;
double sq(const Z &a, const Z &b = {}) {
  double x = 0;
  for (int k = 0; k < 4; k++)
    x += (a[k] - b[k]) * (a[k] - b[k]);
  return x;
}
struct Window {
  Z z{}, target{};
  double lo = 1e6, hi = -1e6;
  double see(const F *y) {
    z[0] += 4. * y[7];
    z[1] += 4. * y[8];
    z[2] += 5. * y[6];
    lo = min(lo, double(y[10]));
    hi = max(hi, double(y[10]));
    return z[3] = (hi - lo) / .06;
  }
  void finish() {
    for (int j = 0; j < 3; j++)
      z[j] /= 50;
    double d = sqrt(sq(z));
    if (d > 4)
      for (auto &x : z)
        x *= 4 / d;
  }
};
struct Atlas {
  Z c[24]{};
  double q[24]{}, R = 0, V = 0;
  int size = 1, idx = 0;
  int nearest(const Z &z) const {
    int k = 0;
    for (int j = 1; j < size; j++)
      if (sq(z, c[j]) < sq(z, c[k]))
        k = j;
    return k;
  }
  void volume() {
    double L[4][4]{};
    V = 0;
    for (int i = 0; i < 4; i++)
      for (int j = 0; j <= i; j++) {
        double x = 0;
        for (int k = 0; k < size; k++)
          x += c[k][i] * c[k][j];
        x = x / (size * rr) + (i == j);
        for (int k = 0; k < j; k++)
          x -= L[i][k] * L[j][k];
        if (i == j) {
          assert(x > 0);
          L[i][j] = sqrt(x);
          V += log2(L[i][j]);
        } else
          L[i][j] = x / L[j][j];
      }
  }
  void update(const Z &z, const Z &target, bool up) {
    double s = up ? exp(-sq(z, target) / (2 * rr)) : 0;
    q[idx] = .6 * q[idx] + .4 * s;
    if (up && size < 24 && sq(c[nearest(z)], z) > rr) {
      c[size++] = z;
      volume();
    }
    R = 0;
    for (int j = 0; j < size; j++)
      R += q[j];
    R /= size;
    assert(R >= 0 && R <= 1 && V >= 0);
  }
};
constexpr int masks[] = {10, 160, 0, 40, 170};
mjModel *load(const char *path, int n) {
  char e[2048]{};
  mjModel *m = mj_loadXML(path, nullptr, e, sizeof e);
  if (!m)
    fprintf(stderr, "%s\n", e);
  assert(m && m->nu == n && m->opt.timestep == .005 &&
         mj_version() == mjVERSION_HEADER);
  return m;
}
struct Life {
  World w;
  Brain b;
  Atlas atlas;
  int arm, field, mask = 0;
  double torque = 0;
  Life(mjModel *m, const float *g, int a, int f, const double *goals = nullptr)
      : w(mj_copyModel(nullptr, m), goals), b(w.N, g), arm(a), field(f) {
    for (auto &ch : b.a)
      for (auto &s : ch.syn)
        assert(!s.w && !s.s1 && !s.s2 && !s.lag && !s.e);
  }
  void injury(int sec) {
    bool injured = sec >= 60 && sec < 300;
    mask = injured ? masks[field] : 0;
    for (int i = 0; i < w.N; i++) {
      double kp = injured && field == 2 && (i & 1) ? 16 * .30 : 16;
      w.m->actuator_gainprm[mjNGAIN * i] = kp;
      w.m->actuator_biasprm[mjNBIAS * i + 1] = -kp;
    }
  }
  double loss() const {
    return arm == 1
               ? 1
               : clamp(1. - atlas.R + .5 * (1. - atlas.q[atlas.idx]), 0., 1.5);
  }
  void choose(int s) {
    if (s && s % 2 == 0)
      atlas.idx = (atlas.idx + 1) % atlas.size;
  }
};
