#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace infant {
constexpr int G = 208, K = 8, J = 22;
using Vec = std::array<double, 3>;
using Z = Vec;
using Field = std::array<double, 11>;
inline double soft(double x) { return x / std::sqrt(1 + x * x); }
inline double gate(double x) { return .5 + .5 * std::tanh(x); }
struct Gene {
  bool scale, general;
  double rec[8][8]{}, in[8][11]{}, alpha[8]{};
  double b[60]{}, leak, fast, slow, bal, trace, rate, rho, white,
      initial = 0, pull = 0, sharpen = 0, cs = 0, sn = 0, mix = 0, link = 0,
      base, damp;
  explicit Gene(const float *g, int arm) : scale(arm & 1), general(arm >= 2) {
    int pos = 0;
    for (int j = 0; j < 60; j++) {
      if (general && (j == 33 || (j >= 46 && j <= 55) || j == 57))
        continue;
      b[j] = 2 * std::tanh(.5 * g[pos++]);
    }
    if (general) {
      for (auto &row : rec)
        for (double &z : row)
          z = 2.0 * std::tanh(.5 * g[pos++]);
      for (auto &row : in)
        for (double &z : row)
          z = 2.0 * std::tanh(.5 * g[pos++]);
      for (double &z : alpha)
        z = .04 + .94 * gate(2 * std::tanh(.5 * g[pos++]));
    }
    leak = .00001 + .00044 * gate(b[28] - .6);
    fast = .01 + .28 * gate(b[29]);
    slow = .0004 + .022 * gate(b[30]);
    bal = .015 + 1.8 * gate(b[31] - .85);
    trace = .48 + .51 * gate(.64 + b[34]);
    rate = .01 + .17 * gate(b[44] - .45);
    rho = .96 * gate(.72 + b[45]);
    white = std::sqrt(1 - rho * rho);
    if (!general) {
      initial = .18 + 1.64 * gate(b[46] - .45);
      pull = .006 * gate(b[47] - .55);
      sharpen = .002 + .056 * gate(b[48]);
      double radius = 1.035 + .39 * gate(b[52] - .26),
             angle = .19 + .65 * gate(b[53] - .15);
      cs = radius * std::cos(angle);
      sn = radius * std::sin(angle);
      mix = .53 + .465 * gate(.54 + b[54]);
      link = .036 * b[55];
    }
    base = .004 + .09 * gate(b[58] - .45);
    damp = scale ? 0. : .6 * gate(b[59] - .64);
  }
  // A single bias-free odd recurrent cell. Context holds even variables only.
  inline Vec change(double w, double s1, double s2, double ue, double ctx,
                    double tau) const {
    double z[4];
    for (int i = 0; i < 4; i++) {
      auto a = b + 4 * i;
      z[i] = soft(.003 * a[0] * w + .075 * a[1] * s1 + .16 * a[2] * s2 +
                  12 * a[3] * ue);
    }
    auto read = [&](int k) {
      return soft(b[k] * z[0] + b[k + 1] * z[1] + b[k + 2] * z[2] +
                  b[k + 3] * z[3]);
    };
    return {tau * (ctx * .038 * read(16) - leak * w),
            tau * fast * (read(20) - s1), tau * slow * (read(24) - s2)};
  }
};
struct Syn {
  double w = 0, s1 = 0, s2 = 0, e = 0, lag = 0;
};
struct Sensor {
  double mu = 0, var = 0;
  double read(double s, bool first, bool adapt) {
    if (first) { var = 0;
      mu = s; }
    if (adapt) {
      double d = s - mu;
      mu += .0005 * d;
      var += .005 * (d * d - var);
    }
    double t = (s - mu) / (std::sqrt(var) + 1e-5);
    return 0.20 * std::copysign(std::log1p(std::abs(t)), t);
  }
};
struct Channel {
  Sensor dq;
  Syn syn[J]{};
  double q = 0, prev = 0, power = .0004, cross = .0004, r = 0, color = 0;
};
struct Brain {
  Gene g;
  int n;
  std::vector<Channel> a;
  Sensor imu[8]{};
  bool first = true;
  double state[8]{};
  Field last{};
  Field center[K]{};
  double beta[K]{}, baseline = 0, smooth = 0, mu[K]{}, h[K][2]{}, feat[J]{};
  explicit Brain(int count, const float *dna, int arm)
      : g(dna, arm), n(count), a(n) {
    if (g.general)
      return;
    constexpr double basis[4][4] = {
        {1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}};
    for (int k = 0; k < K; k++) {

      double sign = k < 4 ? 1 : -1;
      for (int j = 0; j < 3; j++)
        center[k][j] = sign *
                       basis[j == 0   ? 2
                             : j == 1 ? 1
                                      : 3][k % 4] /
                       std::sqrt(3.);
      for (int j = 0; j < 4; j++)
        center[k][3 + j] = .105 * basis[j][k % 4] * sign;
      h[k][0] = .56;
      beta[k] = g.initial;
    }
  }
  // The two booleans are external interventions only.
  double drive = 0;
  template<class Input> double tick(const Input *x, const double *noise, double *out, bool adapt,
              bool plastic, const Z &z, double v) {
    constexpr double loss = 1.;
    const auto y = x + 3 * n;
    auto b = g.b;

    int dyn = g.general ? 8 : 16;
    Field f{z[0], z[1], z[2]};
    for (int j = 0; j < 8; j++) {
      double raw = y[j + (j < 2 ? 1 : 2)];
      f[3 + j] =
          g.scale ? imu[j].read(raw, first, adapt) : raw * (j < 2 ? .35 : .2);
      if (j < 5)
        feat[dyn + j] = (j < 2 && !g.scale) ? raw : f[3 + j];
    }
    last = f;
    double variance = 0;
    double mod = std::tanh(b[56] * (v - baseline));
    double pooled = 0, randomSum = 0;
    for (int i = 0; i < n; i++) {
      auto &c = a[i];
      if (adapt) {
        double u = c.prev - c.q, d = x[i] - c.q;
        c.power += g.rate * (u * u - c.power);
        c.cross += g.rate * (u * d - c.cross);
        c.r = soft(3 * c.cross / (c.power + .000025));
        c.q = x[i];
        c.prev = x[2 * n + i];
        c.color = g.rho * c.color + g.white * noise[i];
      }
      pooled += c.r;
      randomSum += c.color;
    }
    double mean = double(pooled / n);
    if (adapt) {
      baseline += g.base * (v - baseline);
      smooth += g.rate * (v - smooth);
    }
    double speed = soft(smooth);
    drive = loss;
    double ctx = loss * 2 * gate(b[32] * speed);
    if (g.general) {
      double eta =
          adapt ? .08 * gate(b[39]) * soft(randomSum / std::sqrt(double(n)))
                : 0.;
      for (int k = 0; k < 8; k++) {
        double r = 0;
        for (int j = 0; j < 8; j++)
          r += g.rec[k][j] * state[j];
        for (int j = 0; j < 11; j++)
          r += g.in[k][j] * f[j];
        feat[k] = (1 - g.alpha[k]) * state[k] +
                  g.alpha[k] * std::tanh(r + (k & 1 ? eta : -eta));
      }
      std::copy_n(feat, 8, state);
    } else {
      double target = .18 + 3.9 * gate(b[49] + b[50] * speed);
      double top = -1e100, total = 0;
      for (int k = 0; k < K; k++) {
        double d = 0;
        for (int j = 0; j < 11; j++) {
          double e = f[j] - center[k][j];
          d += e * e;
        }
        mu[k] = -beta[k] * d;
        top = std::max(top, mu[k]);
      }
      for (auto &p : mu) {
        p = std::exp(p - top);
        total += p;
      }
      for (int k = 0; k < K; k++) {
        double p = mu[k] /= total;
        double e = h[k][0], i = h[k][1];
        // Shared rhythm modulation, no channel-specific oscillator or input
        // index.
        double jitter = adapt ? .04 * gate(b[39]) * loss *
                                    soft(randomSum / std::sqrt(double(n)))
                              : 0;
        h[k][0] += g.mix * (std::tanh(g.cs * e - (g.sn + jitter) * i +
                                      g.link * (p + feat[16])) -
                            e);
        h[k][1] += g.mix * (std::tanh((g.sn + jitter) * e + g.cs * i +
                                      g.link * (feat[17] - p)) -
                            i);
        if (adapt) {
          beta[k] += g.sharpen * p * (target - beta[k]);
          for (int j = 0; j < 11; j++)
            center[k][j] += g.pull * p * (f[j] - center[k][j]);
        }
        feat[2 * k] = p * h[k][0];
        feat[2 * k + 1] = p * h[k][1];
      }
    }
    for (int i = 0; i < n; i++) {
      auto &c = a[i];
      auto ch = [&](int j) {
        return gate(b[j] + b[j + 1] * c.r + b[j + 2] * mean);
      };
      double m = .12 + 2.48 * ch(35),
             sigma = adapt ? (.012 + .203 * ch(38)) : 0,
             p = .02 + 1.98 * ch(41);
      variance += sigma * sigma;
      double xi = adapt ? sigma * c.color : 0., u = 0;
      if (g.scale)
        feat[dyn + 5] = c.dq.read(x[n + i], first, adapt);
      for (int j = 0; j < dyn + 5 + int(g.scale); j++) {
        auto &s = c.syn[j];
        u += s.w * feat[j];
        if (plastic) {
          s.e = g.trace * s.e + s.lag;
          s.lag = feat[j] * xi;
          Vec d = g.change(s.w, s.s1, s.s2, mod * p * s.e, ctx,
                           j < dyn ? 1. : g.bal);
          s.w += d[0];
          s.s1 += d[1];
          s.s2 += d[2];
        }
      }
      out[i] = std::tanh((g.scale ? m * u : m * u - g.damp * x[n + i]) + xi);
    }
    first = false;
    return variance / n;
  }
};
} // namespace infant
