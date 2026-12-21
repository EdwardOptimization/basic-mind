#pragma once
#include <algorithm>
#include <cassert>
#include <vector>
#include <cmath>
using namespace std;
using F=float;
#include <array>
#include <numeric>
#include <random>
using Vec = array<double, 6>;
using Mat = array<Vec, 6>;
double dot(const Vec &a, const Vec &b) {
  return inner_product(a.begin(), a.end(), b.begin(), 0.);
}
Vec solve(Mat m, Vec v) {
  for (int k = 0; k < 6; k++) {
    double d = m[k][k];
    assert(d > 0);
    for (int j = k; j < 6; j++)
      m[k][j] /= d;
    v[k] /= d;
    for (int i = 0; i < 6; i++)
      if (i != k) {
        double c = m[i][k];
        for (int j = k; j < 6; j++)
          m[i][j] -= c * m[k][j];
        v[i] -= c * v[k];
      }
  }
  return v;
}
// Offline calibration constants. No morphology or per-channel parameters.
inline constexpr double p[] = {
    2.4981277889266087,   2.0213379098120612,    1.9174568698132175,
    -0.64253920694817823, -0.020909381889311018, -0.42692946011908345,
    -1.0942113777694296,  -0.13195762935676178,  0.23060443260599139,
    0.15914410803697338,  -0.098788982355038274, 1.7609888389366006,
    0.15658097979031199,  0.097305459751254028,  0.032658696195838784};
struct Body {
  int n, t = 0;
  vector<Vec> J, prior, mobile;
  vector<double> mass, weight, motion;
  Vec last{}, delta{};
  double excitation = 0;
  int pending = -1, queued = -1;
  double queued_amp = 0;
  double phase = 0, score = 0, mix = 0, best = -100, center = 0;
  double ema = .13, angle = 0, meanAngle = 0;
  int group = 0, cycles = 0, updates = 0;
  Body(int n)
      : n(n), J(n), prior(n), mobile(n), mass(n), weight(n), motion(n, .01) {}
  // Sparse one-coordinate regressor. Slots are random probe order, not motor
  // ids.
  vector<int> order, map;
  // Random probe schedule and ablation switches fixed before birth.
  bool frozen = false, noMacro = false;
  void step(const F *x, F *u) {
    bool learn = !frozen || t < 3000, adapt = !noMacro;
    // Flush the delayed command in advance of the 270 s window.
    bool pure = t >= 13499 && t < 15000;
    auto y = x + 3 * n;
    Vec state = {y[7], y[8], y[9], 5. * y[4], 5. * y[5], 5. * y[6]};
    constexpr int start = 15, birth = 190;
    if (learn && !pure && pending >= 0) {
      int i = pending;
      bool warm = t < birth;
      auto &dst = warm ? prior[i] : mobile[i];
      auto &a = warm ? mass[i] : weight[i];
      double g = warm ? 1. : .85;
      a = a * g + excitation * excitation;
      for (int j = 0; j < 6; j++) {
        double r = state[j] - last[j] - (warm ? .5 : .35) * delta[j];
        dst[j] = g * dst[j] + excitation * (warm ? r : clamp(r, -.25, .25));
      }
      updates++;
    }
    if (learn && !pure)
      for (int i = 0; i < n; i++) {
        double v = x[n + order[i]];
        motion[i] = .98 * motion[i] + .02 * v * v;
        double response = motion[i] / (motion[i] + .00022);
        double beta = t < birth ? 0 : p[12];
        for (int j = 0; j < 6; j++)
          J[i][j] = response * ((1 - beta) * prior[i][j] / (mass[i] + .0001) +
                                beta * mobile[i][j] / (weight[i] + .04));
      }
    for (int j = 0; j < 6; j++)
      delta[j] = state[j] - last[j];
    last = state;
    double z = cos(phase), s = sin(phase),
           theta = atan2(y[12], y[11]) + (pure ? meanAngle : angle),
           dir = cos(theta), turn = tanh(2. * atan2(sin(theta), dir));
    double active = pure ? center : mix;
    double pace = 1 + active, bound = 1 - active;
    double ramp = clamp((t - birth) / 20., 0., 1.);
    double yaw = p[2] * pace * dir, push = p[3] * bound * turn;
    Vec des = {push * s + p[5] * dir,
               p[7] * turn * z,
               0,
               p[1] * pace * z + p[8] * y[2] - p[9] * y[4],
               p[4] * bound * z - p[8] * y[1] - p[9] * y[5],
               yaw * s + p[6] * turn + p[10] * turn * z};
    Vec scale = {3, 1, 1, 1, .45, .7};
    Mat gram{};
    for (int i = 0; i < 6; i++) {
      gram[i][i] = p[11];
      des[i] *= scale[i];
    }
    for (auto &v : J)
      for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++)
          gram[i][j] += v[i] * v[j] * scale[i] * scale[j];
    Vec a = solve(gram, des);
    for (int i = 0; i < 6; i++)
      a[i] *= scale[i];
    int d = t + 2 - start;
    pending = queued;
    excitation = queued_amp;
    queued = -1;
    if (!pure && d >= 0) {
      if (t + 2 < birth && d % 10 == 0)
        queued = (d / 10) % n;
      if (t >= birth && t % 5 == 0)
        queued = ((t - birth) / 5) % n;
    }
    for (int i = 0; i < n; i++) {
      int h = order[i];
      double q = ramp * (dot(J[map[i]], a) - p[13] * x[n + h]);
      if (i == queued) {
        double amp = t < birth ? .16 : .065;
        int block = t < birth ? d / (10 * n) : (t - birth) / (5 * n);
        double v = amp * ((block % 2) ? -1 : 1);
        queued_amp = double(F(tanh(q + v))) - double(F(tanh(q)));
        q += v;
      }
      u[h] = tanh(q);
    }
    // One tick pipeline to match the world's delayed command.
    if (t >= birth) {
      phase += .12566370614359173 * p[0];
      if (adapt && !pure)
        score += y[7] * y[11] + y[8] * y[12] - .5 * (1 - y[0]);
      if (phase >= 2 * M_PI) {
        phase -= 2 * M_PI;
        if (adapt && !pure && ++group >= ceil(p[0])) {
          group = 0;
          double reward = score * p[0] / (ceil(p[0]) * 50.);
          ema = .82 * ema + .18 * reward;
          if (reward > best) {
            center = mix;
            meanAngle = remainder(angle, 2 * M_PI);
            best = reward;
          }
          best = .92 * best - .003;
          double width = 1. / (1. + exp(90 * (ema - .016)));
          angle = meanAngle + width * 1.55 * sin(1.51 * (cycles + 1));
          meanAngle *= .995;
          center *= .94;
          mix = clamp(center + p[14] * sin(2.4 * ++cycles), -.55, .55);
          score = 0;
        }
      }
    }
    t++;
  }
};
