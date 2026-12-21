#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace b0b {
constexpr int K = 8, S = 10;
using Pair = std::array<double, 2>;
using Field = std::array<double, S>;
struct Channel {
  double g = 1, q = 0, u = 0, energy = .0004, cross = .0004;
  double W[2 * K + 5]{}, e[2 * K + 5]{}, lag[2 * K + 5]{};
};
struct Circuit {
  int n;
  double mu[K]{}, rate, damping;
  std::vector<Channel> a;
  Field center[K]{};
  Pair h[K]{};
  double beta[K]{}, usage[K]{}, baseline = 0, smooth = 0, oldv = 0, shock = 0;
  explicit Circuit(int count, const double *fixed, const double *hp)
      : n(count), rate(hp[0]), damping(hp[1]), a(n) {
    for (int k = 0; k < K; k++) {
      double angle = 2 * M_PI * (k + .5) / K;
      // Four orthogonal patterns on one half-circle, reflected with opposite
      // signs.
      constexpr double basis[4][4] = {
          {1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}};
      for (int j = 0; j < 4; j++) {
        double b =
            basis[j][std::min(k, K - 1 - k)] * std::copysign(1., sin(angle));
        center[k][2 + j] = .105 * b;
        center[k][6 + j] = .055 * cos((j + 1) * angle);
      }
      center[k][0] = cos(angle);
      center[k][1] = sin(angle);
      h[k][0] = .56;
      beta[k] = .48;
      if (fixed) {
        beta[k] = fixed[0];
        center[k][0] *= fixed[1];
        center[k][1] *= fixed[1];
      }
    }
    if (fixed)
      for (int i = 0; i < n; i++)
        std::copy_n(fixed + 2 + (2 * K + 5) * i, 2 * K + 5, a[i].W);
  }
  // Flags are externally prescribed interventions only.
  void tick(const float *x, const double *xi, double *out, bool adapt,
            bool refine, bool compete, bool plastic) {
    auto y = x + 3 * n;
    Field s{y[11], y[12], .35 * y[1], .35 * y[2]};
    for (int j = 0; j < 6; j++)
      s[j + 4] = .2 * y[4 + j];
    double v = y[7] * s[0] + y[8] * s[1],
           delta = tanh(6 * (v - baseline) + .6 * (y[0] - 1));
    double mean = 0, err = 0;
    for (int i = 0; i < n; i++) {
      auto &z = a[i];
      if (adapt) {
        double drive = .68 * z.u - z.q, move = x[i] - z.q;
        z.energy = .944 * z.energy + .056 * drive * drive;
        z.cross = .944 * z.cross + .056 * drive * move;
        double response = z.cross / (z.energy + .000025);
        z.g += .085 * (.505 + .495 * tanh(10 * (response - .175)) - z.g);
        double r = (move - .43 * drive);
        err += r * r / (.0025 + drive * drive);
        z.u = x[2 * n + i];
        z.q = x[i];
      }
      mean += z.g;
    }
    if (adapt) {
      double diff = v - oldv;
      shock = .87 * shock + .13 * (err / n + diff * diff +
                                   3 * (1. - y[0]) * (1. - y[0]));
      oldv = v;
      baseline += .027 * (v - baseline);
      smooth += .05 * (v - smooth);
    }
    double alarm = .5 + .5 * tanh(15 * (shock - .165));
    double stable = (1 - alarm) * (.68 + .32 * tanh(10 * smooth));
    double total = 0, top = -1e200;
    for (int k = 0; k < K; k++) {
      double d = 0;
      for (int j = 0; j < S; j++) {
        double f = s[j] - center[k][j];
        d += f * f;
      }
      mu[k] = -beta[k] * d;
      top = std::max(top, mu[k]);
    }
    for (double &t : mu) {
      t = exp(t - top);
      total += t;
    }
    for (int k = 0; k < K; k++) {
      double p = mu[k] /= total;
      double e = h[k][0], b = h[k][1], c = 1.18 * cos(.45), r = 1.18 * sin(.45);
      h[k][0] = .13 * e + .87 * tanh(c * e - r * b + .002 * p + .002 * y[1]);
      h[k][1] = .13 * b + .87 * tanh(r * e + c * b - .002 * p + .002 * y[2]);
      if (refine) {
        usage[k] += .005 * (p - usage[k]);
        double recruit = alarm / (1 + 20 * usage[k]);
        for (int j = 0; j < S; j++)
          center[k][j] +=
              (.0018 * p * stable + .0005 * recruit) * (s[j] - center[k][j]);
        beta[k] += .012 * p * stable * (2.8 - beta[k]) +
                   .052 * alarm * (p + .12) * (.35 - beta[k]);
      }
    }
    double feat[2 * K + 5];
    for (int k = 0; k < K; k++)
      for (int j = 0; j < 2; j++)
        feat[2 * k + j] = mu[k] * h[k][j];
    feat[2 * K] = y[1];
    feat[2 * K + 1] = y[2];
    for (int j = 0; j < 3; j++)
      feat[2 * K + 2 + j] = .2 * y[4 + j];
    for (int i = 0; i < n; i++) {
      auto &z = a[i];
      double g = compete ? z.g / (.001 + mean / n) : 1., u = 0;
      for (int j = 0; j < 2 * K + 5; j++) {
        double &w = z.W[j];
        u += feat[j] * w;
        if (plastic) {
          z.e[j] = .87 * z.e[j] + z.lag[j];
          z.lag[j] = feat[j] * g * xi[i];
          w += rate * delta * z.e[j] - .000018 * w * (1 + w * w);
        }
      }
      out[i] = tanh(g * u - damping * x[n + i] + xi[i]);
    }
  }
};
} // namespace b0b
