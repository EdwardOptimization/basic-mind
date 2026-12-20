#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
using std::clamp;
using std::max;
inline float sq(float x) { return x * x; }
inline float sig(float x) { return 0.5f + 0.5f * tanhf(0.5f * x); }
template <int A, int B>
const float *layer(const float *wt, const float *x, float *out,
                   bool nonlin = true) {
  std::copy(wt + A * B, wt + A * B + B, out);
  for (int i = 0; i < A; i++)
    for (int j = 0; j < B; j++)
      out[j] += x[i] * wt[i * B + j];
  if (nonlin)
    for (int j = 0; j < B; j++)
      out[j] = tanhf(out[j]);
  return wt + B * (A + 1);
}
struct Mod {
  float g, sigma, tau, eta, slow, pull;
};
struct Delta {
  float w, c;
};
struct DNA {
  float p[44];
  Mod mod(float surprise, float trend, float diff, bool dual) const {
    float s = tanhf(surprise - 1.65f), t = tanhf(trend * 8),
          d = tanhf(diff * 8);
    auto lin = [&](int k) {
      return p[k] + p[k + 1] * s + p[k + 2] * t + p[k + 3] * d;
    };
    float g = clamp(lin(0), 0.f, 1.f);
    return {g,
            g * .5f * sig(lin(4)),
            1 + 60 * sig(lin(8)),
            g * .05f * sig(lin(12)),
            dual * g * .08f * sig(lin(16)),
            dual * g * .05f * sig(lin(20))};
  }
  Delta plastic(float e, float td, float w, float c, Mod m) const {
    float odd = e * (tanhf(p[24] * td) + p[25] * fabsf(td)) /
                (1 + sq(p[26] * w) + sq(p[27] * c) + sq(p[28] * e));
    return {m.eta * odd + m.pull * (c - w), m.slow * (w - c)};
  }
};
struct Brain {
  float w[40]{}, c[40]{}, e[40]{}, ou[8]{}, base[8]{}, q[3][128]{},
      center[128]{}, feat[8][5]{};
  float lag[40]{}, post[8]{};
  float prior[38]{}, pred[38]{}, res2[9][38]{}, obs2[9][38]{};
  float trend = 0, brief = 0, baseline = 0, surprise = 0, td = 0;
  int slot = 0;
  bool fresh = true;
  Mod m{};
  Brain() {
    for (int k = 0; k < 3; k++)
      q[k][k] = 1;
  }
  void sense(const float *x, const float *scale, const float *err) {
    float first = -100, second = -100;
    for (int j = 0; j < 38; j++) {
      float dx = fresh ? 0 : (x[j] - prior[j]) / scale[j];
      prior[j] = x[j];
      res2[slot][j] = sq(dx - pred[j]) / (1 + sq(dx - pred[j]) * .5f);
      obs2[slot][j] = sq(dx);
      float a = 9 * (sq(.015f / scale[j]) + sq(err[j])), b = a;
      for (int i = 0; i < 9; i++) {
        a += res2[i][j];
        b += obs2[i][j];
      }
      float ratio = a / b;
      second = max(second, std::min(first, ratio));
      first = max(first, ratio);
    }
    surprise = .5f * logf(first * second);
    slot = (slot + 1) % 9;
    fresh = false;
  }
  void oja(float *h, float *z, float rate, float cent) {
    float r[128];
    for (int j = 0; j < 128; j++) {
      center[j] += cent * (h[j] - center[j]);
      r[j] = h[j] - center[j];
    }
    for (int k = 0; k < 3; k++) {
      float v = 0, n = 1e-12f;
      for (int j = 0; j < 128; j++)
        v += r[j] * q[k][j];
      z[k] = tanhf(v * .65f);
      for (int j = 0; j < 128; j++) {
        r[j] -= v * q[k][j];
        q[k][j] += rate * v * r[j];
        n += sq(q[k][j]);
      }
      float f = 1 / sqrtf(n);
      if (rate != 0)
        for (float &x : q[k])
          x *= f;
    }
  }
  void step(const float *net, const DNA &dna, const float *x, float progress,
            const float *noise, bool dual, bool learn, bool probe, bool frozen,
            float *action) {
    const float *p = dna.p;
    float a[128], h[128], z[3], input[46];
    auto wt = layer<38, 128>(net + 76, x, a);
    wt = layer<128, 128>(wt, a, h);
    wt = layer<128, 8>(wt, h, base);
    sense(x, net, net + 38);
    float active = float(!probe);
    trend += active * (.0005f + .014f * sig(p[29])) * (progress - trend);
    brief += active * (.02f + .3f * sig(p[30])) * (progress - brief);
    td = tanhf((progress - p[43] * baseline) * (1 + 15 * sig(p[31])));
    baseline += active * (.005f + .2f * sig(p[32])) * (progress - baseline);
    m = dna.mod(surprise, trend, brief - trend, dual);
    oja(h, z, active * .003f * sig(p[33]), active * .04f * sig(p[34]));
    float rho = expf(-1 / m.tau), alpha = .02f + .9f * sig(p[35]);
    for (int i = 0; i < 8; i++) {
      float f[5] = {z[0] * p[36], z[1] * p[36], z[2] * p[36], p[37],
                    p[38] * base[i]};
      float y = 0;
      for (int j = 0; j < 5; j++) {
        int k = i * 5 + j;
        if (!probe && learn) {
          e[k] += alpha * (lag[k] - e[k]);
          lag[k] = post[i] * feat[i][j];
          Delta delta = dna.plastic(e[k], td, w[k], c[k], m);
          w[k] = clamp(w[k] + delta.w, -2.f, 2.f);
          c[k] += delta.c;
        }
        feat[i][j] = f[j];
        y += w[k] * f[j];
      }
      ou[i] = active * (rho * ou[i] + sqrtf(1 - rho * rho) * noise[i]);
      float residual = m.g * p[39] * tanhf(y) + active * m.sigma * ou[i];
      action[i] = frozen ? base[i] : clamp(base[i] + residual, -1.f, 1.f);
      post[i] = p[40] * ou[i] + p[41] * base[i] + p[42] * (action[i] - base[i]);
    }
    std::copy(x, x + 38, input);
    std::copy(action, action + 8, input + 38);
    wt = layer<46, 64>(wt, input, a);
    wt = layer<64, 64>(wt, a, h);
    layer<64, 38>(wt, h, pred, false);
  }
};
