#pragma once
#include "brain.hpp"
#include "world.hpp"
using namespace infant;
static_assert(mjVERSION_HEADER == 4002000 && sizeof(float) == 4);
#ifdef NDEBUG
#error assertions required
#endif
constexpr double rr = .1225;
double sq(const Z &a, const Z &b = {}) {
  double d = 0;
  for (int k = 0; k < 3; k++)
    d += (a[k] - b[k]) * (a[k] - b[k]);
  return d;
}
Z instant(const F *y) { return {y[7] / .20, y[8] / .20, y[6] / .80}; }
Z finish(Z z) {
  for (auto &x : z)
    x /= 50;
  double r = sqrt(sq(z));
  if (r > 3)
    for (auto &x : z)
      x *= 3 / r;
  return z;
}
struct Atlas {
  Z c[24]{};
  double q[24]{}, R = 0, V = 0;
  int size = 1, idx = 0, last = -1, remaining = 0, bout = 0;
  bool front = false, forced = false;
  double nearest(const Z &z) const {
    double x = sq(z, c[0]);
    for (int j = 1; j < size; j++)
      x = min(x, sq(z, c[j]));
    return x;
  }
  void volume() {
    Z mean{};
    for (int k = 0; k < size; k++)
      for (int i = 0; i < 3; i++)
        mean[i] += c[k][i];
    for (auto &x : mean)
      x /= size;
    double L[3][3]{};
    V = 0;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j <= i; j++) {
        double x = 0;
        for (int k = 0; k < size; k++)
          x += (c[k][i] - mean[i]) * (c[k][j] - mean[j]);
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
  double choose(double star, bool open) {
    if (!remaining) {
      front = !forced && (open ? bout % 5 == 0 : R > star);
      if (!front) {
        idx = (last + 1) % size;
        int start = idx;
        for (int j = 1; j < size; j++) {
          int k = (start + j) % size;
          if (q[k] < q[idx])
            idx = k;
        }
        if (forced)
          idx = size - 1;
        last = idx;
      }
      remaining = 6;
      bout++;
      forced = false;
    }
    remaining--;
    return open ? 1.
           : front
               ? clamp(.35 + 1.15 * (R - star) / (1. - star + .05), .35, 1.5)
               : clamp(1. - q[idx], 0., 1.2);
  }
  void update(const Z &z, bool up) {
    if (!front)
      q[idx] = .6 * q[idx] + .4 * (up ? exp(-sq(z, c[idx]) / (2 * rr)) : 0.);
    if (up && size < 24 && nearest(z) > rr) {
      c[size++] = z;
      volume();
      if (front) {
        forced = true;
        remaining = 0;
      }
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
};
const char *paths[] = {"../e3_scale500k_multimorph/raw/quad.xml",
                       "../e3_scale500k_multimorph/raw/crawler.xml",
                       "../e2_formal_three_arenas/raw/hex12.xml"};
mjModel *model(int f) {
  static mjModel *q = load(paths[0], 8), *c = load(paths[1], 6);
  if (f < 4)
    return f == 3 ? c : q;
  static mjModel *h = load(paths[2], 12);
  return h;
}
double threshold(int arm, const F *g) {
  return arm == 0   ? 1.
         : arm == 1 ? .841344746
         : arm == 2 ? .20 + .78 * gate(2 * tanh(.5 * g[60]))
                    : -1.;
}
struct Record {
  double z[3], up, rho, V, M, var, front, idx, drive;
};
static_assert(sizeof(Record) == 11 * 8);
template <bool exam, class Probe>
void runlife(int arm, int f, const F *g, int L, const double *noise,
             const double *wind, double *out, Record *log, Probe probe,
             bool freeze, double *timing) {
  Life l(model(f), g, arm, f);
  auto &w = l.w;
  auto &a = l.atlas;
  auto &b = l.b;
  double star = threshold(arm, g), known = 0;
  int upright = 0;
  F x[50], u[12];
  double act[12];
  for (int sec = 0; sec < L; sec++) {
    if (sec == 0 || sec == 60 || sec == 300)
      l.injury(sec);
    w.sublow = 1;
    Z sum{};
    double var = 0;
    double drive = a.choose(star, arm == 3);
    Z cmd = a.front ? Z{} : a.c[a.idx];
    for (int t = 0; t < 50; t++, noise += 62) {
      w.obs(x, noise);
      double begin = exam ? now() : 0;
      Z z = instant(x + 3 * w.N);
      for (int j = 0; j < 3; j++)
        sum[j] += z[j];
      double v = a.front ? min(3., sqrt(a.nearest(z))) : -sqrt(sq(z, cmd));
      var += b.tick(x, noise + 50, act, true, !(freeze && sec >= 60), cmd, v,
                    drive);
      copy_n(act, w.N, u);
      if constexpr (exam)
        timing[sec * 50 + t] = (now() - begin) * 1000;
      bool cap;
      w.step(u, l.mask, wind + sec * 3, cap, l.torque);
    }
    auto z = finish(sum);
    bool up = w.sublow > 0;
    upright += up;
    a.update(z, up);
    if (sec >= L / 2)
      known += a.R * a.V;
    if constexpr (exam) {
      log[sec] = {{z[0], z[1], z[2]},
                  double(up),
                  a.R,
                  a.V,
                  double(a.size),
                  var / 50,
                  double(a.front),
                  double(a.front ? -1 : a.idx),
                  drive};
      if (sec == 269)
        probe(l);
    }
  }
  out[0] = double(upright) / L + (upright == L);
  out[1] = known / (L - L / 2);
  out[2] = l.torque;
  assert(isfinite(out[1]) && l.torque == 0);
}
