#include "infant.hpp"
#include "world.hpp"
#include <openssl/sha.h>
using namespace infant;
static_assert(mjVERSION_HEADER == 4002000);
#ifdef NDEBUG
#error assertions required
#endif
constexpr int C = 7;
constexpr int XR = 18 * 36 * 8;
struct Life {
  World w;
  Brain b;
  int t = 0, mask = 0;
  Life(mjModel *m, const double *goals, const float *g, int a)
      : w(mj_copyModel(nullptr, m), goals), b(w.N, g, min(a, 2)) {}
  void set(int injury, bool gain) {
    mask = injury;
    for (int i = 0; i < w.N; i++) {
      double kp = (gain && (i & 1)) ? 16 * .30 : 16;
      w.m->actuator_gainprm[mjNGAIN * i] = kp;
      w.m->actuator_biasprm[mjNBIAS * i + 1] = -kp;
      w.m->actuator_gear[6 * i] = (mask >> i & 1) ? 0 : 1;
      w.m->dof_damping[6 + i] = (mask >> i & 1) ? 10 : .36;
    }
  }
};
static void simulate(mjModel *m, int arm, int f, const float *g,
                     const double *wx, const double *goals, const double *eps,
                     double *rows, unsigned char *digest, double *timing,
                     double *xr, double *sensory, uint64_t *bits, double *weights, double *usage) {
  int masks[] = {10, 160, 0, 40, 32, 170, 10};
  int n = m->nu, D = 3 * n + 14;
  bool aba = f == 6;
  int duration = aba ? 510 : 330, offset = duration;
  Life live(m, goals, g, arm);
  vector<double> ms, active;
  SHA256_CTX hash;
  SHA256_Init(&hash);
  bool old[12][36]{}, opened[12][36]{};
  int since[12][36]{};
  auto snapshot = [&](int sec) {
    if (arm != 2)
      return;
    for (int i = 0; i < n; i++)
      for (int j = 0; j < 36; j++) {
        auto &s = live.b.a[i].syn[j];
        auto r = xr + (sec / 30 * 36 + j) * 8;
        r[0] += s.m > 0;
        r[1] += s.m;
        r[2] += abs(s.m * s.w);
        weights[(sec/30*12+i)*36+j]=s.m*s.w;
        r[5] += opened[i][j];
        r[6] += sec >= 60 && s.m > 0 && since[i][j] <= 3000;
        r[7] += sec >= 270 && s.m > 0 && since[i][j] <= 13500;
        if (s.m > 0)
          bits[(sec / 30) * 12 + i] |= uint64_t(1) << j;
        assert(isfinite(s.aff) && s.aff >= 0 && s.m >= 0 && s.m <= 1);
        if (!sec)
          assert(s.aff == 0 && s.m == 0 && s.w == 0);
      }
  };
  auto block = [&](Life &l, int base, bool pure) {
    auto &w = l.w;
    w.sublow = 1;
    Brain before = l.b;
    double torque = 0, sum = 0;
    for (int k = 0; k < 1500; k++) {
      int t = l.t++;
      auto r = rows + C * (base + k / 50);
      if (k % 50 == 0)
        r[2] = 1;
      auto p = wx + t * (D + 3);
      F x[64], u[12];
      double a[12];
      w.obs(x, p);
      auto st = now();
      l.b.tick(x, eps + t * n, a, !pure, !pure && (arm != 3 || t < 3000));
      for (int i = 0; i < n; i++)
        u[i] = a[i];
      ms.push_back((now() - st) * 1000);
      // Record raw and normalized receptor streams outside the timed region.
      if (!pure && t < 250 && (arm == 1 || arm == 2)) {
        auto &b = l.b;
        auto raw = sensory + t * 138, norm = raw + 69;
        for (int j = 0; j < 16; j++)
          raw[j] = b.mu[j / 2] * b.h[j / 2][j % 2];
        for (int j = 0; j < 14; j++)
          raw[16 + j] = x[3 * n + j];
        for (int i = 0; i < n; i++) {
          raw[30] += x[i];
          raw[31] += abs(x[i]);
          raw[32] += x[n + i];
          for (int j = 0; j < 3; j++) {
            auto &r = b.a[i].local[j];
            int k = 33 + 3 * i + j;
            raw[k] = x[n * j + i];
            norm[k] = .25 * (raw[k] - r.mean) / sqrt(r.var + .05 * .05);
            if (i == n - 1)
              assert(norm[k] == b.feat[30 + j]);
          }
        }
        for (int j = 30; j < 33; j++)
          raw[j] /= n;
        for (int j = 0; j < 33; j++)
          norm[j] = b.feat[j < 30 ? j : j + 3];
      }
      if (!pure && t >= 3000 && (aba || t < 15000) && (l.mask || f == 2))
        active.push_back(ms.back());
      for (int i = 0; i < n; i++) {
        assert(isfinite(u[i]));
        if (!pure && arm == 2)
          for (int j = 0; j < 36; j++) {
            bool on = l.b.a[i].syn[j].m > 0;
            auto stat=usage+((base/30+1)*12+i)*4;
            stat[0]+=l.b.a[i].syn[j].m;
            stat[1]+=on;
            stat[2]+=on && !old[i][j];
            stat[3]+=!on && old[i][j];
            if (on && !old[i][j]) {
              opened[i][j] = true;
              since[i][j] = t + 1;
            }
            if (on != old[i][j])
              xr[((base / 30 + 1) * 36 + j) * 8 + (on ? 3 : 4)]++;
            old[i][j] = on;
          }
        if (pure || (arm == 3 && t >= 3000))
          assert(
              !memcmp(l.b.a[i].syn, before.a[i].syn, sizeof before.a[i].syn));
      }
      bool cap;
      double v = w.step(u, l.mask, p + D, cap, torque);
      assert(isfinite(v) && isfinite(w.d->xmat[17]) && torque == 0 &&
             abs(w.d->time - .02 * (t + 1)) < 1e-6);
      r[0] += v;
      r[1] += cap;
      r[2] = min(r[2], w.d->xmat[17]);
      r[3] = w.sublow;
      r[4] += 4 * __builtin_popcount(l.mask);
      r[5] = torque;
      r[6] = sum += v;
      SHA256_Update(&hash, x, D * sizeof(F));
      SHA256_Update(&hash, u, n * sizeof(F));
      SHA256_Update(&hash, w.d->qpos, w.m->nq * sizeof(double));
      SHA256_Update(&hash, w.d->qvel, w.m->nv * sizeof(double));
      SHA256_Update(&hash, &v, sizeof v);
    }
    auto &b = l.b;
    if (pure)
      assert(!memcmp(before.a.data(), b.a.data(), n * sizeof(Channel)) &&
             !memcmp(before.shared, b.shared, sizeof b.shared) &&
             !memcmp(before.center, b.center, sizeof b.center) &&
             !memcmp(before.beta, b.beta, sizeof b.beta) &&
             before.baseline == b.baseline && before.smooth == b.smooth);
  };
  auto probe = [&]() {
    Life clone(live);
    auto &w = live.w, &c = clone.w;
    assert(c.m != w.m && c.d != w.d && c.prev == w.prev && c.gx == w.gx &&
           c.gy == w.gy && c.spawned == w.spawned);
    int size = mj_stateSize(w.m, mjSTATE_INTEGRATION);
    vector<double> x(size), y(size);
    mj_getState(w.m, w.d, x.data(), mjSTATE_INTEGRATION);
    mj_getState(c.m, c.d, y.data(), mjSTATE_INTEGRATION);
    assert(x == y);
    block(clone, offset, true);
    offset += 30;
  };
  snapshot(0);
  for (int t = 0; t < duration; t += 30) {
    if (aba && (t == 240 || t == 450))
      probe();
    bool damaged =
        t >= 60 &&
        (aba ? (t < 240 || (t >= 270 && t < 450) || t >= 480) : t < 300);
    live.set(damaged ? (aba && t >= 270 && t < 450 ? 160 : masks[f]) : 0,
             damaged && f == 2);
    if (aba ? t == 480 : t == 270)
      probe();
    block(live, t, false);
    snapshot(t + 30);
  }
  assert(offset == (aba ? 600 : 360));
  SHA256_Final(digest, &hash);
  auto p99 = [](vector<double> &v) {
    sort(v.begin(), v.end());
    return v.at(size_t(.99 * v.size()));
  };
  timing[0] = p99(ms);
  timing[1] = p99(active);
  timing[2] = active.size();
}
extern "C" void exam(const char *path, int n, int count, int T, const int *jobs,
                     const float *genes, const double *wx, const double *goals,
                     const double *eps, double *rows, unsigned char *hash,
                     double *ms, double *xr, double *sensory, uint64_t *bits, double *weights, double *usage) {
  assert(omp_get_max_threads()==32);
  char err[2048]{};
  auto m = mj_loadXML(path, nullptr, err, sizeof err);
  assert(m && m->nu == n && m->opt.timestep == .005 &&
         mj_version() == mjVERSION_HEADER);
#pragma omp parallel for schedule(dynamic, 1)
  for (int i = 0; i < count; i++) {
    int s = jobs[i * 3], a = jobs[i * 3 + 1], f = jobs[i * 3 + 2];
    simulate(m, a, f, genes + 66 * min(a, 2), wx + s * T * (3 * n + 17),
             goals + s * 4096, eps + s * T * n, rows + i * 600 * C,
             hash + i * 32, ms + i * 3, xr + i * XR, sensory + i * 250 * 2 * 69,
             bits + i * 18 * 12, weights+i*18*12*36, usage+i*18*12*4);
  }
  mj_deleteModel(m);
}
