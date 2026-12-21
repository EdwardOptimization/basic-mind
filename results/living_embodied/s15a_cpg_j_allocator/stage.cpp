#include "controller.hpp"
#include "world.hpp"
#include <fstream>
#include <iomanip>
#include <sstream>
static mjModel *models[2];
extern "C" void init() {
  char err[1024];
  int i = 0;
  for (auto path : {"../e3_scale500k_multimorph/raw/quad.xml",
                    "../e3_scale500k_multimorph/raw/crawler.xml"}) {
    auto m = mj_loadXML(path, nullptr, err, 1024);
    assert(m && mj_version() == 4002000 && m->opt.timestep == .005 &&
           m->opt.cone == mjCONE_ELLIPTIC);
    models[i++] = m;
  }
}
void schedule(Body &b, int seed, int arm) {
  b.order.resize(b.n);
  iota(b.order.begin(), b.order.end(), 0);
  b.map = b.order;
  mt19937 rng(seed + 40000);
  shuffle(b.order.begin(), b.order.end(), rng);
  if (arm == 2) {
    bool bad;
    do {
      shuffle(b.map.begin(), b.map.end(), rng);
      bad = false;
      for (int j = 0; j < b.n; j++)
        bad |= b.map[j] == j;
    } while (bad);
  }
  b.frozen = arm == 1;
  b.noMacro = arm == 3;
}
// Test hook: run the real kernel on an arbitrary observation stream and matched
// pulses.
extern "C" void sequence(int n, int length, int arm, const int *order,
                         const F *x, F *u) {
  Body b(n);
  schedule(b, 8001, arm);
  copy_n(order, n, b.order.begin());
  for (int i = 0; i < length; i++)
    b.step(x + i * (3 * n + 14), u + i * n);
}
Vec response(const World &w) {
  auto R = w.d->xmat + 9, v = w.d->qvel;
  Vec a{};
  for (int k = 0; k < 3; k++) {
    a[k] = R[k] * v[0] + R[k + 3] * v[1] + R[k + 6] * v[2];
    a[k + 3] = v[k + 3];
  }
  return a;
}
// Perturb the command already in the delay line. Neither clone reaches the
// learner.
void diagnose(World &w, const Body &b, int mask, const double *force,
              const F *u, double *r) {
  for (int i = 0; i < w.N; i++) {
    int j = b.order[i];
    Vec v{};
    for (double sign : {-1., 1.}) {
      World c(w);
      c.prev[j] += sign * .025;
      bool hit;
      double torque = 0;
      c.step(u, mask, force, hit, torque);
      Vec h = response(c);
      for (int k = 0; k < 6; k++)
        v[k] += sign * h[k] / .05;
    }
    for (int k = 0; k < 6; k++) {
      r[6 * j + k] = b.J[i][k];
      r[48 + 6 * j + k] = v[k];
    }
  }
  r[96] = b.center;
  r[97] = b.meanAngle;
}
double percentile(vector<double> &v) {
  auto j = v.begin() + size_t(.99 * v.size());
  nth_element(v.begin(), j, v.end());
  return *j;
}
extern "C" void evaluate(int jobs, const int *tasks, const double *wx,
                         const double *goals, double *blocks, double *diag,
                         const int *times, int count, double *stats) {
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < jobs; i++) {
    int seed = tasks[3 * i], test = tasks[3 * i + 1], arm = tasks[3 * i + 2];
    assert(seed >= 8001 && seed <= 8008 && test >= 0 && test < 5 && arm >= 0 &&
           arm < 4);
    int index = (test >= 3) * 8 + seed - 8001;
    World w(mj_copyModel(nullptr, models[test >= 3]), goals + 4096 * index);
    int n = w.N, D = w.D;
    Body b(n);
    schedule(b, seed, arm);
    vector<double> latency, active;
    double torque = 0, clock = 0;
    int masks[] = {10, 160, 0, 40, 32}, next = 0;
    auto metrics = stats + 4 * i;
    for (int sec = 0; sec < 330; sec++) {
      bool damage = sec >= 60 && sec < 300;
      int mask = damage ? masks[test] : 0;
      for (int j = 0; j < n; j++) {
        double k = damage && test == 2 && (j & 1) ? 16 * .30 : 16;
        w.m->actuator_gainprm[mjNGAIN * j] = k;
        w.m->actuator_biasprm[mjNBIAS * j + 1] = -k;
      }
      auto r = blocks + (330 * i + sec) * 15;
      r[2] = w.sublow = 1;
      uint32_t hash = 2166136261u;
      for (int t = sec * 50; t < (sec + 1) * 50; t++) {
        auto noise = wx + (index * 16500 + t) * 41;
        F x[64], u[32];
        w.obs(x, noise);
        bool pure = t >= 13499 && t < 15000,
             hold = pure || (arm == 1 && t >= 3000);
        auto J = b.J;
        int updates = b.updates, cycles = b.cycles;
        double mix = b.center, angle = b.meanAngle;
        double begin = now();
        b.step(x, u);
        double elapsed = (now() - begin) * 1000;
        latency.push_back(elapsed);
        if (damage && !pure)
          active.push_back(elapsed);
        if (hold)
          assert(J == b.J && updates == b.updates);
        if (pure || arm == 3)
          assert(cycles == b.cycles && mix == b.center && angle == b.meanAngle);
        if (pure)
          assert(b.queued < 0);
        for (int j = 0; j < n; j++) {
          assert(isfinite(u[j]) && abs(u[j]) <= 1);
          uint32_t bits;
          memcpy(&bits, u + j, 4);
          hash = (hash ^ bits) * 16777619u;
          r[9] += (abs(u[j]) > .95) / (50. * n);
          if (mask >> j & 1)
            r[10] = max(r[10], abs(double(w.d->qpos[7 + j])));
        }
        if (!arm && next < count && times[next] == t) {
          diagnose(w, b, mask, noise + D, u, diag + (count * i + next) * 98);
          next++;
        }
        bool hit;
        double v = w.step(u, mask, noise + D, hit, torque);
        clock = max(clock, abs(w.d->time - .02 * (t + 1)));
        assert(isfinite(v) && isfinite(w.d->xmat[17]) && clock < 1e-6);
        r[0] += v;
        r[1] += hit;
        r[2] = min(r[2], w.d->xmat[17]);
        r[3] = w.sublow;
        r[4] += 4 * __builtin_popcount(mask);
        r[5] += b.updates - updates;
        r[6] += b.cycles - cycles;
        r[7] += b.queued >= 0;
        r[8] += hypot(w.d->qvel[0], w.d->qvel[1]) / 50.;
        r[11] += x[3 * n + 11] / 50.;
        r[12] += x[3 * n + 12] / 50.;
        r[13] += w.d->xmat[17] / 50.;
      }
      r[14] = hash;
    }
    assert(arm || next == count);
    metrics[0] = torque;
    metrics[1] = clock;
    metrics[2] = percentile(latency);
    metrics[3] = percentile(active);
  }
}
