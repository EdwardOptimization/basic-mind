#include "brain.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mujoco/mujoco.h>
#include <vector>
static_assert(sizeof(mjtNum) == 8);
struct Arena {
  mjModel *m;
  mjData *d;
  double prev[B]{};
  double gx = 0, gy = 0;
  const double *goals;
  int n, cap = 0, mask = 0;
  long checks = 0;
  double low = 1;
  Arena(mjModel *base, const double *g)
      : m(mj_copyModel(nullptr, base)), d(mj_makeData(m)), goals(g), n(m->nu) {
    mj_setConst(m, d);
    mj_resetData(m, d);
    mj_forward(m, d);
    spawn();
    assert(m->opt.timestep == .005);
  }
  ~Arena() {
    mj_deleteData(d);
    mj_deleteModel(m);
  }
  void spawn() {
    assert(cap < 2048);
    gx = d->qpos[0] + goals[2 * cap];
    gy = d->qpos[1] + goals[2 * cap + 1];
    cap++;
  }
  double dist() { return hypot(gx - d->qpos[0], gy - d->qpos[1]); }
  static Y velocity(mjData *q) {
    auto R = q->xmat + 9, v = q->qvel;
    Y y{};
    for (int i = 0; i < 3; i++) {
      y[i] = R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2];
      y[3 + i] = v[3 + i];
    }
    return y;
  }
  void observe(double *x, const double *noise) {
    for (int i = 0; i < n; i++) {
      x[i] = d->qpos[7 + i];
      x[n + i] = .05 * d->qvel[6 + i];
      x[2 * n + i] = prev[i];
    }
    auto R = d->xmat + 9, s = x + 3 * n;
    auto y = velocity(d);
    s[0] = R[8];
    for (int i = 0; i < 3; i++) {
      s[i + 1] = -R[6 + i];
      s[i + 4] = .2 * y[3 + i];
      s[i + 7] = y[i];
    }
    double a = atan2(gy - d->qpos[1], gx - d->qpos[0]) - atan2(R[3], R[0]);
    s[10] = d->qpos[2];
    s[11] = cos(a);
    s[12] = sin(a);
    s[13] = min(2., dist());
    for (int i = 0; i < 3 * n + 14; i++)
      x[i] = float(x[i]) + float(noise[i]);
  }
  void configure(int sc, bool hurt) {
    mask = hurt ? array<int, 5>{10, 160, 0, 40, 32}[sc] : 0;
    for (int i = 0; i < n; i++) {
      bool off = (mask >> i) & 1;
      m->actuator_gear[6 * i] = off ? 0 : 1;
      m->dof_damping[6 + i] = off ? 10 : .36;
      double kp = hurt && sc == 2 && (i % 2) ? 4.8 : 16;
      m->actuator_gainprm[mjNGAIN * i] = kp;
      m->actuator_biasprm[mjNBIAS * i + 1] = -kp;
    }
  }
  void integrate(mjData *q) {
    for (int k = 0; k < 4; k++) {
      mj_step(m, q);
      if (q == d)
        low = min(low, q->xmat[17]);
      for (int i = 0; i < n; i++)
        if ((mask >> i) & 1) {
          assert(q->qfrc_actuator[6 + i] == 0.);
          checks += q == d;
        }
    }
  }
  void diagnostic(Brain &b, double *out) {
    auto q = mj_makeData(m);
    for (int i = 0; i < n; i++) {
      Y v{};
      for (int sign : {-1, 1}) {
        mj_copyData(q, m, d);
        q->ctrl[i] = (prev[i] + sign * .025) * .68;
        integrate(q);
        auto w = velocity(q);
        for (int j = 0; j < 6; j++)
          v[j] += sign * w[j] / .05;
      }
      for (int j = 0; j < 6; j++) {
        out[j * 8 + i] = b.J[j][i];
        out[48 + j * 8 + i] = v[j];
        out[108 + j * 8 + i] = b.raw[j][i];
        out[156 + j * 8 + i] = b.retained[j][i];
      }
    }
    mj_deleteData(q);
    int pos = 96;
    for (auto &r : b.macro.beta)
      for (double v : r)
        out[pos++] = v;
  }
};
extern "C" void simulate(int count, int threads, int duration, int details,
                         int *tasks, double *param, double *weather,
                         double *goals, int *orders, double *rows,
                         double *extra, double *trace, int num, int *ts,
                         double *diag) {
  assert(mj_version() == 4002000);
  mjModel *models[2];
  char err[1024];
  int k = 0;
  for (auto f : {"../e3_scale500k_multimorph/raw/quad.xml",
                 "../e3_scale500k_multimorph/raw/crawler.xml"}) {
    models[k] = mj_loadXML(f, nullptr, err, 1024);
    if (!models[k++]) {
      puts(err);
      abort();
    }
  }
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
  for (int job = 0; job < count; job++) {
    int *task = tasks + 4 * job, sc = task[1], idx = task[0] + 8 * (sc >= 3);
    assert(sc >= 0 && sc < 5 && task[2] >= 0 && task[2] < 5);
    assert(task[0] >= 0 && task[0] < 8);
    Arena world(models[sc >= 3], goals + 4096 * task[0]);
    Brain b(world.n, task[2], orders + 8 * idx, param + task[3] * 25);
    auto d = world.d;
    auto out = rows + job * duration * 12;
    double x[3 * B + 14];
    vector<double> latency(50 * duration);
    int point = 0;
    uint64_t fp = 0;
    for (int t = 0; t < duration * 50; t++) {
      auto noise = weather + (idx * 16500 + t) * 41;
      if (t == 0 || t == 3000 || t == 15000)
        world.configure(sc, t == 3000);
      world.observe(x, noise);
      copy_n(noise + 3 * b.n + 14, 3, d->xfrc_applied + 6);
      for (int i = 0; i < b.n; i++)
        d->ctrl[i] = float(world.prev[i]) * .68f;
      if (point < num && ts[point] * 50 == t) {
        double *dd = diag + (job * num + point) * 206;
        dd[204] = b.microWrites;
        dd[205] = b.macroWrites;
        world.diagnostic(b, dd);
        point++;
      }
      if (t >= 13500 && t < 15000)
        assert(b.recent.i < 0 && b.jitter == A{});
      auto start = chrono::steady_clock::now();
      b.tick(x);
      if (details)
        latency[t] =
            chrono::duration<double, milli>(chrono::steady_clock::now() - start)
                .count();
      for (int i = 0; i < b.n; i++) {
        world.prev[i] = float(b.u[i]);
        uint64_t bits;
        memcpy(&bits, &b.u[i], 8);
        fp = fp * 1099511628211ULL + bits;
      }
      double old = world.dist();
      world.integrate(d);
      double l = world.dist();
      bool cap = l < .22;
      if (cap)
        world.spawn();
      auto r = out + (t / 50) * 12;
      if (t % 50 == 0)
        r[2] = 1;
      r[0] += (old - l) * 1000;
      r[1] += cap;
      r[2] = min(r[2], d->xmat[17]);
      r[3] += hypot(d->qvel[0], d->qvel[1]) * 20;
      auto y = Arena::velocity(d);
      r[4] += 20 * y[0];
      r[5] += 20 * y[1];
      r[6] += .02 * y[5];
      for (int j = 0; j < K; j++)
        r[7 + j] += .02 * (b.alpha[j] + b.jitter[j]);
      r[10] += .02 * x[3 * b.n + 11];
      r[11] += .02 * abs(y[5]);
      if (details && t % 50 == 49) {
        memcpy(trace + job * duration + t / 50, &fp, 8);
      }
    }
    auto a = extra + job * 5;
    int q = latency.size() * 99 / 100;
    nth_element(latency.begin(), latency.begin() + q, latency.end());
    a[0] = latency[q];
    a[1] = world.low;
    a[2] = world.checks;
    a[3] = b.microWrites;
    a[4] = b.macroWrites;
    for (int i = 0; i < mjNWARNING; i++)
      assert(!d->warning[i].number);
  }
  for (auto m : models)
    mj_deleteModel(m);
}
extern "C" void sequence(int n, int arm, int *perm, double *p, double *x,
                         double *out) {
  Brain b(n, arm, perm, p);
  for (int t = 0; t < 16500; t++) {
    b.tick(x + t * (3 * n + 14));
    copy_n(b.u.begin(), n, out + t * n);
  }
}
