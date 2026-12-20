#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <mujoco/mujoco.h>
using namespace std;
using Clock = chrono::steady_clock;
template <int I, int O>
const float *layer(const float *p, const float *x, float *y, bool act = true) {
  for (int j = 0; j < O; j++) {
    __m512 z = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= I; i += 16)
      z = _mm512_fmadd_ps(_mm512_loadu_ps(x + i),
                          _mm512_loadu_ps(p + j * I + i), z);
    float a = _mm512_reduce_add_ps(z) + p[O * I + j];
    for (; i < I; i++)
      a += p[j * I + i] * x[i];
    y[j] = act ? tanhf(a) : a;
  }
  return p + (I + 1) * O;
}
inline float sat(float x) { return clamp(x, 0.f, 1.f); }
extern "C" float kernel(const float *g, float pre, float e, float err) {
  float f = g[21] + g[22] * abs(pre) + g[23] * abs(e) + g[24] * abs(err);
  return g[16] * e * err * (1 + g[25] * tanhf(f)) /
         (1 + g[17] * abs(e) + g[18] * abs(err));
}
struct Syn {
  float w, fast, slow, pre;
};
struct Brain {
  const float *g, *net;
  float mean[8] = {}, smooth[8] = {};
  Syn w[8][11] = {};
  float z[8] = {}, last[38], pred[38], s = 0, b = 0, vbar = 0, awake = 0,
        sig = 0, tau = 0, drive[8], delta = 0;
  bool ready = false;
  float mod[8] = {};
  void modulation() {
    float h[4];
    for (int j = 0; j < 4; j++) {
      auto a = g + 37 + 3 * j;
      h[j] = tanhf(a[0] + a[1] * g[5] * s + a[2] * g[6] * vbar);
    }
    for (int k = 0; k < 8; k++) {
      float v = 0;
      for (int j = 0; j < 4; j++)
        v += h[j] * g[49 + 4 * k + j];
      mod[k] = tanhf(v);
    }
  }
  void act(const float *x, const double *noise, float *u, float *base,
           bool pure, bool fixed) {
    float a[128], h[128], y[8], in[46], r[64], t[64];
    auto p = layer<38, 128>(net, x, a);
    p = layer<128, 128>(p, a, h);
    p = layer<128, 8>(p, h, y, false);
    for (int i = 0; i < 8; i++)
      base[i] = tanhf(y[i]);
    if (ready) {
      float surprise = 0;
      for (int j = 0; j < 38; j++) {
        float d = x[j] - last[j];
        surprise = max(surprise, abs(pred[j] - d) * g[0] / (g[0] + abs(d)));
      }
      s += g[1] * (min(surprise, g[2]) - s);
    }
    modulation();
    awake = fixed ? 0 : sat((s - g[3] + g[26] * vbar + mod[0] * g[4]) / g[4]);
    float effort = tanhf(g[5] * s - g[6] * vbar + g[7]);
    tau = g[8] * expf(g[9] * effort + mod[1]);
    float rho = expf(-1 / tau);
    sig = pure ? 0 : awake * g[10] * expf(g[11] * effort + mod[2]);
    for (int i = 0; i < 8; i++) {
      z[i] = rho * z[i] + sqrtf(1 - rho * rho) * noise[i];
      drive[i] =
          z[i] * (g[12] + g[13] * base[i] + g[34] * (base[i] - smooth[i]));
      float f = 0;
      for (int j = 0; j < 11; j++) {
        auto &l = w[i][j];
        l.pre = j == 0
                    ? g[36]
                    : (j == 1 ? g[27] * base[i]
                              : (j == 2 ? g[33] * (base[i] - smooth[i])
                                        : g[28] * (base[j - 3] - mean[j - 3])));
        f += l.w * l.pre;
      }
      u[i] = awake == 0 ? base[i] : tanhf(y[i] + awake * f + sig * drive[i]);
    }
    for (int j = 0; j < 8; j++) {
      mean[j] += g[31] * (base[j] - mean[j]);
      smooth[j] += g[32] * (base[j] - smooth[j]);
    }
    memcpy(in, x, 38 * 4);
    memcpy(in + 38, u, 8 * 4);
    p = layer<46, 64>(p, in, r);
    p = layer<64, 64>(p, r, t);
    p = layer<64, 38>(p, t, pred, false);
    for (int j = 0; j < 38; j++) {
      last[j] = x[j];
      pred[j] *= p[j];
    }
    ready = true;
  }
  void learn(float v, bool freeze) {
    delta = 0;
    float err = v - b;
    b += g[14] * (1 + mod[3]) * err;
    vbar += g[15] * (v - vbar);
    if (freeze || awake == 0)
      return;
    float rate = awake * g[35] * expf(mod[4] - g[6] * vbar * (1 - g[35]));
    for (int i = 0; i < 8; i++)
      for (auto &l : w[i]) {
        float e = l.pre * drive[i];
        l.fast += g[19] * (1 + mod[5]) * (e - l.fast);
        l.slow += g[20] * (1 + mod[6]) * (e - l.slow);
        float trace = l.slow + (g[29] + mod[7]) * (l.fast - l.slow);
        float step = rate * kernel(g, l.pre, trace, err);
        float nw = clamp(l.w + step, -g[30], g[30]);
        delta += abs(nw - l.w);
        l.w = nw;
      }
  }
};
inline double dist(const mjData *d, const double *goal) {
  double x = goal[0] - d->qpos[0], y = goal[1] - d->qpos[1];
  return sqrt(x * x + y * y);
}
void observe(mjData *d, double *goal, float *prev, float *x) {
  auto R = d->xmat + 9;
  for (int i = 0; i < 8; i++) {
    x[i] = d->qpos[i + 7];
    x[i + 8] = d->qvel[6 + i] * .05;
    x[i + 16] = prev[i];
  }
  x[24] = R[8];
  for (int i = 0; i < 3; i++) {
    x[25 + i] = -R[6 + i];
    x[28 + i] = d->qvel[3 + i] * .2;
    x[31 + i] =
        R[i] * d->qvel[0] + R[i + 3] * d->qvel[1] + R[i + 6] * d->qvel[2];
  }
  double angle =
      atan2(goal[1] - d->qpos[1], goal[0] - d->qpos[0]) - atan2(R[3], R[0]);
  x[34] = d->qpos[2];
  x[35] = cos(angle);
  x[36] = sin(angle);
  x[37] = min(2., dist(d, goal));
}
extern "C" int life(mjModel *m, mjData *d, const float *net, const float *g,
                    const float *obs, const double *wind, const double *noise,
                    const double *targets, int n, int onset, int end, int probe,
                    int mask, int mode, double *out) {
  Brain brain{g, net};
  float prev[8] = {}, x[38], u[8], base[8];
  double goal[2] = {targets[0], targets[1]};
  int k = 0;
  for (int i = 0; i < n; i++, out += 50) {
    bool dead = i >= onset && i < end, pure = i >= probe && i < end;
    for (int j = 0; j < 8; j++) {
      bool bad = dead && (mask & (1 << j));
      m->actuator_gear[j * 6] = bad ? 0 : 1;
      m->dof_damping[j + 6] = bad ? 10 : .36;
      d->ctrl[j] = prev[j] * .68f;
    }
    for (int j = 0; j < 3; j++)
      d->xfrc_applied[6 + j] = wind[3 * i + j];
    observe(d, goal, prev, x);
    for (int j = 0; j < 38; j++)
      x[j] += obs[38 * i + j];
    auto t0 = Clock::now();
    brain.act(x, noise + 8 * i, u, base, pure, mode == 2);
    auto t1 = Clock::now();
    double old = dist(d, goal), torque = 0;
    for (int a = 0; a < 4; a++) {
      mj_step(m, d);
      if (dead)
        for (int j = 0; j < 8; j++)
          if (mask & (1 << j))
            torque = max(torque, abs(d->qfrc_actuator[6 + j]));
    }
    double now = dist(d, goal), v = (old - now) * 50;
    auto t2 = Clock::now();
    brain.learn(v, pure || mode != 0);
    auto t3 = Clock::now();
    out[0] = v * 1000;
    out[1] = now < .22;
    out[2] = d->xmat[17];
    out[3] = brain.awake;
    out[4] = brain.delta;
    out[5] = brain.s;
    out[6] = brain.sig;
    out[7] = brain.tau;
    out[8] = torque;
    out[9] = chrono::duration<double, milli>(t1 - t0 + t3 - t2).count();
    out[10] = memcmp(base, u, 32) != 0;
    for (int j = 0; j < 8; j++)
      out[11 + j] = prev[j] = u[j];
    for (int j = 0; j < 15; j++)
      out[19 + j] = d->qpos[j];
    for (int j = 0; j < 14; j++)
      out[34 + j] = d->qvel[j];
    out[48] = goal[0];
    out[49] = goal[1];
    if (now < .22) {
      if (++k >= n)
        return -1;
      for (int j = 0; j < 2; j++)
        goal[j] = d->qpos[j] + targets[2 * k + j];
    }
  }
  return k;
}
