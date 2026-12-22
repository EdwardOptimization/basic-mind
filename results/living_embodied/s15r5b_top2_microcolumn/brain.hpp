#pragma once
#include <algorithm>
#include <cassert>
#include <array>
#include <cmath>
#include <vector>
namespace infant {
constexpr int G = 72, K = 32, J = 69;
using Vec = std::array<double, 3>;
using Z = Vec;
using Field = std::array<double, 11>;
inline double soft(double x) { return x / std::sqrt(1 + x * x); }
inline double gate(double x) { return .5 + .5 * std::tanh(x); }
struct Gene {
  bool grow, general;
  double W[2][2]{}, U[2][3]{}, alpha[2]{}, theta=0;
  double b[60]{}, leak, fast, slow, bal, trace, rate, rho, white,
      initial = 0, pull = 0, sharpen = 0, cs = 0, sn = 0, mix = 0, link = 0,
      base, damp;
  explicit Gene(const float *g, int arm) : grow(arm & 1), general(arm >= 2) {
    int pos = 0;
    for (int j = 0; j < 60; j++) {
      if (general && (j >= 52 && j <= 55))
        continue;
      b[j] = 2 * std::tanh(.5 * g[pos++]);
    }
    if (general) {
      for (auto &row : W)
        for (double &z : row)
          z = 2.0 * std::tanh(.5 * g[pos++]);
      for (auto &row : U)
        for (double &z : row)
          z = std::tanh(.5 * g[pos++]);
      for (double &z : alpha)
        z = .04 + .94 * gate(2 * std::tanh(.5 * g[pos++]));
    }
    if(grow) theta=.15+3.85*gate(2*std::tanh(.5*g[pos++]));
    leak = .00001 + .00044 * gate(b[28] - .6);
    fast = .01 + .28 * gate(b[29]);
    slow = .0004 + .022 * gate(b[30]);
    bal = .015 + 1.8 * gate(b[31] - .85);
    trace = .48 + .51 * gate(.64 + b[34]);
    rate = .01 + .17 * gate(b[44] - .45);
    rho = .96 * gate(.72 + b[45]);
    white = std::sqrt(1 - rho * rho);
    initial = .18 + 1.64 * gate(b[46] - .45);
      pull = .006 * gate(b[47] - .55);
      sharpen = .002 + .056 * gate(b[48]);
    if (!general) {
      double radius = 1.035 + .39 * gate(b[52] - .26),
             angle = .19 + .65 * gate(b[53] - .15);
      cs = radius * std::cos(angle);
      sn = radius * std::sin(angle);
      mix = .53 + .465 * gate(.54 + b[54]);
      link = .036 * b[55];
    }
    base = .004 + .09 * gate(b[58] - .45);
    damp = .6 * gate(b[59] - .64);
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
struct Channel {
  Syn syn[J]{};
  double q = 0, prev = 0, power = .0004, cross = .0004, r = 0, color = 0;
};
struct Brain {
  Gene g;
  int n;
  std::vector<Channel> a;
  int cap, active=0, cooldown=0;
  double nov=0;
  Field last{};
  Field center[K]{};
  double beta[K]{}, baseline = 0, smooth = 0, mu[K]{}, h[K][2]{}, feat[J]{};
  explicit Brain(int count, const float *dna, int arm, int capacity=16)
      : g(dna, arm), n(count), a(n), cap(g.grow?capacity:8) {
    if (g.grow) return;
    active=8;
    constexpr double basis[4][4] = {
        {1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}};
    for (int k = 0; k < active; k++) {

      double sign = k < 4 ? 1 : -1;
      for (int j = 0; j < 3; j++)
        center[k][j] = sign *
                       basis[j == 0   ? 2
                             : j == 1 ? 1
                                      : 3][k % 4] /
                       std::sqrt(3.);
      for (int j = 0; j < 4; j++)
        center[k][3 + j] = .105 * basis[j][k % 4] * sign;
      h[k][0] = g.general ? 0. : .56;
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

    int dyn = 2*cap;
    Field f{z[0], z[1], z[2]};
    for (int j = 0; j < 8; j++) {
      double raw = y[j + (j < 2 ? 1 : 2)];
      f[3 + j] =
          raw * (j < 2 ? .35 : .2);
      if (j < 5)
        feat[dyn + j] = (j < 2) ? raw : f[3 + j];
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
    {
      if(g.grow && adapt) {
        if(active) {
          double nearest=1e100;
          for(int k=0;k<active;k++) {
            double d=0;
            for(int j=0;j<11;j++) {
              double q=f[j]-center[k][j];
              d+=q*q;
            }
            nearest=std::min(nearest,d);
          }
          nov=.95*nov+.05*nearest;
          if(cooldown>0) --cooldown;
        }
        if(!active || (active<cap && !cooldown && nov>g.theta)) {
          int k=active++;
          center[k]=f;
          beta[k]=g.initial;
          h[k][0]=g.general?0.:.56;
          h[k][1]=0.;
          nov=0; cooldown=50;
        }
      }
      double target = .18 + 3.9 * gate(b[49] + b[50] * speed);
      int first=-1, second=-1;
      for (int k = 0; k < active; k++) {
        double d = 0;
        for (int j = 0; j < 11; j++) {
          double e = f[j] - center[k][j];
          d += e * e;
        }
        mu[k] = -beta[k] * d;
        if(first<0 || mu[k]>mu[first]) {
          second=first; first=k;
        } else if(second<0 || mu[k]>mu[second]) second=k;
      }
      double w2=second<0?0.:std::exp(mu[second]-mu[first]);
      double p1=1./(1.+w2), p2=w2/(1.+w2);
      for (int k = 0; k < active; k++) {
        double p = mu[k] = k==first ? p1 : (k==second ? p2 : 0.);
        double e = h[k][0], i = h[k][1];
        // Shared rhythm modulation, no channel-specific oscillator or input
        // index.
        double jitter = adapt ? .04 * gate(b[39]) * loss *
                                    soft(randomSum / std::sqrt(double(n)))
                              : 0;
        if (g.general) {
          double r0=g.W[0][0]*e+g.W[0][1]*i+g.U[0][0]*p+g.U[0][1]*feat[dyn]+g.U[0][2]*feat[dyn+1]+jitter;
          double r1=g.W[1][0]*e+g.W[1][1]*i+g.U[1][0]*p+g.U[1][1]*feat[dyn]+g.U[1][2]*feat[dyn+1]-jitter;
          h[k][0]=(1-g.alpha[0])*e+g.alpha[0]*std::tanh(r0);
          h[k][1]=(1-g.alpha[1])*i+g.alpha[1]*std::tanh(r1);
        } else {
        h[k][0] += g.mix * (std::tanh(g.cs * e - (g.sn + jitter) * i +
                                      g.link * (p + feat[dyn])) -
                            e);
        h[k][1] += g.mix * (std::tanh((g.sn + jitter) * e + g.cs * i +
                                      g.link * (feat[dyn+1] - p)) -
                            i);
        }
        if (adapt && p>0) {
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
      for (int t=0;t<2*active+5;t++) {
        int j=t<2*active?t:dyn+t-2*active;
        auto &s = c.syn[j];
        u += s.w * feat[j];
        if (plastic) {
          s.e = g.trace * s.e + s.lag;
          s.lag = feat[j] * xi;
          if(j < dyn && mu[j/2] == 0.) continue;
          Vec d = g.change(s.w, s.s1, s.s2, mod * p * s.e, ctx,
                           j < dyn ? 1. : g.bal);
          s.w += d[0];
          s.s1 += d[1];
          s.s2 += d[2];
        }
      }
      out[i] = std::tanh((m * u - g.damp * x[n + i]) + xi);
    }

    return variance / n;
  }
};
} // namespace infant
