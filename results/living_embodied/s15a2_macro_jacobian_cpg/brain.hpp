#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
using namespace std;
constexpr int B = 32, K = 3;
template <int L> using Vec = array<double, L>;
template <int R, int C> using Mat = array<Vec<C>, R>;
using Y = Vec<6>;
using A = Vec<K>;
using Commands = Vec<B>;
constexpr double pi = 3.141592653589793;
template <int L> Vec<L> solve(Mat<L, L> h, Vec<L> b) {
  for (int i = 0; i < L; i++) {
    assert(h[i][i] > 0);
    for (int j = i + 1; j < L; j++) {
      double f = h[j][i] / h[i][i];
      for (int l = i + 1; l < L; l++)
        h[j][l] -= f * h[i][l];
      b[j] -= f * b[i];
    }
  }
  for (int i = L - 1; i >= 0; i--) {
    for (int j = i + 1; j < L; j++)
      b[i] -= h[i][j] * b[j];
    b[i] /= h[i][i];
  }
  return b;
}
template <int L, int R> struct RLS {
  Mat<L, L> P{};
  Mat<R, L> beta{};
  RLS(double s) {
    for (int i = 0; i < L; i++)
      P[i][i] = s;
  }
  Vec<R> update(Vec<L> x, Vec<R> v, double lambda) {
    Vec<L> g{};
    double den = lambda;
    for (int i = 0; i < L; i++) {
      for (int j = 0; j < L; j++)
        g[i] += P[i][j] * x[j];
      den += x[i] * g[i];
    }
    for (int i = 0; i < L; i++)
      for (int j = i; j < L; j++)
        P[j][i] = P[i][j] = (P[i][j] - g[i] * g[j] / den) / lambda;
    for (int r = 0; r < R; r++) {
      for (int j = 0; j < L; j++)
        v[r] -= beta[r][j] * x[j];
      for (int j = 0; j < L; j++)
        beta[r][j] += v[r] * g[j] / den;
    }
    return v;
  }
};
struct Pulse {
  int i = -1;
  double du = 0, phase = 0;
};
struct Brain {
  int n, arm, t = 0, seq = 0, ct = 0, cycles = 0;
  array<int, B> order{};
  const double *p;
  RLS<5, 6> fourier{2};
  RLS<K + 1, 3> macro{20};
  Mat<6, B> J{}, raw{}, retained{};
  Commands info{}, activity{}, u{};
  Y prev{};
  Pulse recent, applied;
  A alpha{}, jitter{}, sums{};

  int microWrites = 0, macroWrites = 0;
  Brain(int N, int a, const int *perm, const double *param)
      : n(N), arm(a), p(param) {
    assert(n <= B && n > 1);
    for (auto &a : retained)
      a.fill(1);
    copy_n(perm, n, order.begin());
    macro.beta[0][1] = .09;
    macro.beta[1][2] = .07;
    macro.beta[2][3] = .12;
  }
  bool read() const { return t >= 13499 && t < 15000; }
  bool learnJ() const {
    return !read() && (t < 3000 || (arm != 1 && arm != 3));
  }
  bool learnM() const {
    return !read() && (t < 3000 || (arm != 2 && arm != 3));
  }
  // Measurements at t include the effect of the command generated at t-2.
  void identify(const double *x, Y y) {
    if (learnJ() && t >= 2) {
      Y dy;
      for (int j = 0; j < 6; j++)
        dy[j] = y[j] - prev[j];
      double a = applied.phase;
      auto res = fourier.update({1, cos(a), sin(a), cos(2 * a), sin(2 * a)}, dy,
                                p[12]);
      int i = applied.i;
      if (i >= 0) {
        double du = applied.du;
        assert(abs(du) > 1e-14 || info[i] > 0);
        info[i] = info[i] * (t < 190 ? 1 : p[10]) + du * du;
        for (int j = 0; j < 6; j++) {
          raw[j][i] += du * (res[j] - raw[j][i] * du) / info[i];
          double e = res[j] - J[j][i] * du;
          if (t >= 190) {
            double b = p[13] * (j < 3 ? 1 : 2);
            double weight = abs(e) > b ? b / abs(e) : 1;
            retained[j][i] *= 1 - weight * du * du / info[i];
            e = clamp(e, -b, b);
          }
          J[j][i] += du * e / info[i];
        }
        microWrites++;
      }
      for (int l = 0; l < n; l++) {
        int q = order[l];
        activity[q] = .98 * activity[q] + .02 * x[n + q] * x[n + q];
      }
    }
    prev = y;
  }
  void cycle(Y y) {
    if (read()) {
      ct = 0;
      sums = {};
      jitter = {};
      return;
    }
    sums[0] += y[0];
    sums[1] += y[1];
    sums[2] += y[5];
    if (++ct == 2 * int(p[0])) {
      for (auto &v : sums)
        v /= ct;
      if (learnM())
        macro.update({1, alpha[0] + jitter[0], alpha[1] + jitter[1],
                      alpha[2] + jitter[2]},
                     sums, p[14]);
      ct = 0;
      sums = {};
      cycles++;
      if (learnM())
        macroWrites++;
      // Orthogonal, zero mean over each 4-block sequence.
      int h = cycles % 4;
      jitter = {p[15] * (h < 2 ? 1 : -1), p[15] * (h % 2 ? 1 : -1),
                p[15] * (h == 1 || h == 2 ? 1 : -1)};
    }
  }
  A inverse(double theta) {
    Mat<K, K> G{};
    A b{};
    A des{p[16] * cos(theta), p[16] * sin(theta), p[17] * theta};
    auto &M = macro.beta;
    for (int i = 0; i < K; i++) {
      G[i][i] = p[19];
      for (int r = 0; r < 3; r++) {
        double z = M[r][1 + i] * (r == 2 ? p[18] * p[18] : 1);
        b[i] += z * (des[r] - M[r][0]);
        for (int j = 0; j < K; j++)
          G[i][j] += z * M[r][1 + j];
      }
    }
    auto q = solve<K>(G, b);
    for (auto &v : q)
      v = clamp(v, -1., 1.);
    return q;
  }
  void tick(const double *x) {
    auto s = x + 3 * n;
    Y y{s[7], s[8], s[9], 5 * s[4], 5 * s[5], 5 * s[6]};
    identify(x, y);
    double phase = 2 * pi * ((t + int(p[0]) * 10 - 190) % int(p[0])) / p[0],
           c = cos(phase), z = sin(phase);
    double theta = atan2(s[12], s[11]);
    if (t >= 190) {
      if (t > 190 && t != 15000)
        cycle(y);
      if (t == 190 || t == 15000 || (ct == 0 && !read()) ||
          (read() && (t - 13499) % (2 * int(p[0])) == 0) || t == 13499) {
        alpha = inverse(theta);

        for (int j = 0; j < K; j++)
          alpha[j] = clamp(alpha[j], -1. + p[15], 1. - p[15]);
      }
    }
    double f = alpha[0] + jitter[0], turn = alpha[1] + jitter[1],
           bound = alpha[2] + jitter[2];
    double ramp = clamp((t - 190) / 25., 0., 1.);
    Y ref{p[4] * (bound + .12 * f) * z,
          p[6] * turn * z,
          0,
          p[1] * (1 + p[20] * f) * c,
          p[3] * (bound + .12 * f) * c,
          p[2] * f * z + p[5] * turn + p[7] * turn * c};
    ref[3] += p[8] * s[2] - p[9] * y[3];
    ref[4] -= p[8] * s[1] + p[9] * y[4];
    Mat<6, 6> G{};
    Mat<6, B> L{};
    Y w{4.5, 1.5, .5, 1, .4, 1.15};
    for (int j = 0; j < 6; j++) {
      G[j][j] = p[11];
      ref[j] *= w[j] * ramp;
    }
    for (int l = 0; l < n; l++) {
      int i = order[l], src = arm == 4 ? order[(l + 1) % n] : i;
      double conf = activity[src] / (activity[src] + p[21] + 1e-20);
      for (int j = 0; j < 6; j++) {
        L[j][i] = J[j][src] * w[j] * conf;
        for (int k = 0; k <= j; k++)
          G[j][k] += L[j][i] * L[k][i];
      }
    }
    for (int j = 0; j < 6; j++)
      for (int k = 0; k < j; k++)
        G[k][j] = G[j][k];
    auto h = solve<6>(G, ref);
    for (int l = 0; l < n; l++) {
      int i = order[l];
      u[i] = -ramp * p[22] * x[n + i];
      for (int j = 0; j < 6; j++)
        u[i] += L[j][i] * h[j];
    }
    applied = recent;
    recent = {-1, 0, phase};
    int spacing = int(p[23]);
    if (!read() && t >= 30 &&
        (t < 190 ? t % 10 == 0 : (t - 190) % spacing == 0)) {
      int idx = t < 190 ? seq : (t - 190) / spacing;
      int i = order[idx % n];
      double a = (t < 190 ? .16 : p[24]) * ((idx / n) % 2 ? -1 : 1);
      recent = {i, tanh(u[i] + a) - tanh(u[i]), phase};
      u[i] += a;
      seq++;
    }
    for (int l = 0; l < n; l++) {
      int i = order[l];
      u[i] = tanh(u[i]);
    }
    if (read())
      assert(recent.i < 0 && jitter == A{} && !learnJ() && !learnM());
    ++t;
  }
};
