#include "../s15a_cpg_j_allocator/world.hpp"
#include "circuit.hpp"
#include <openssl/sha.h>
using namespace b0;
static_assert(mjVERSION_HEADER == 4002000);
static mjModel *models[2];
extern "C" int init() {
  const char *path[] = {"../e3_scale500k_multimorph/raw/quad.xml",
                        "../e3_scale500k_multimorph/raw/crawler.xml"};
  for (int i = 0; i < 2; i++) {
    char err[2048]{};
    models[i] = mj_loadXML(path[i], nullptr, err, sizeof err);
    if (!models[i]) {
      fprintf(stderr, "%s\n", err);
      abort();
    }
    assert(models[i]->opt.timestep == .005);
  }
  assert(mj_version() == mjVERSION_HEADER);
  return mj_version();
}
struct Life {
  World w;
  Circuit brain;
  int field, arm;
  const double *wx, *probe;
  Life(int body, int f, int a, const double *goals, const double *weather,
       const double *xp, const double *theta)
      : w(mj_copyModel(nullptr, models[body]), goals), brain(w.N, theta),
        field(f), arm(a), wx(weather), probe(xp) {}
  void run(int seconds, double *rows, unsigned char *digest, double *p99) {
    int masks[] = {10, 160, 0, 40, 32, 0, 0};
    int n = w.N;
    bool oracle = arm < 0;
    vector<double> ms;
    ms.reserve(seconds * 50);
    double torque = 0;
    SHA256_CTX hash;
    if (digest)
      SHA256_Init(&hash);
    for (int sec = 0; sec < seconds; sec++) {
      bool damage = oracle || (sec >= 60 && sec < 300);
      int mask = damage ? masks[field] : 0;
      for (int i = 0; i < n; i++) {
        // A's gain injury is environmental, never exposed to the circuit.
        double kp = (field == 2 && damage && (i & 1)) ? 16 * .30 : 16;
        w.m->actuator_gainprm[mjNGAIN * i] = kp;
        w.m->actuator_biasprm[mjNBIAS * i + 1] = -kp;
      }
      auto r = rows + sec * 48;
      r[2] = w.sublow = 1;
      for (int t = sec * 50; t < sec * 50 + 50; t++) {
        float x[64], u[32];
        double act[32], zero[32]{};
        auto noise = wx + t * 41;
        w.obs(x, noise);
        bool adapt = !oracle && (t < 13499 || t >= 15000);
        bool refine = adapt && (arm != 1 || sec < 60),
             plastic = adapt && (arm != 3 || sec < 60);
        auto xi = adapt ? probe + t * n : zero;
        double start = p99 ? now() : 0.;
        brain.tick(x, xi, act, adapt, refine, arm != 2, plastic);
        if (p99)
          ms.push_back(1000 * (now() - start));
        for (int i = 0; i < n; i++) {
          assert(isfinite(act[i]));
          u[i] = act[i];
        }
        bool cap;
        double v = w.step(u, mask, noise + w.D, cap, torque);
        double up = w.d->xmat[17];
        assert(isfinite(v) && isfinite(up) &&
               abs(w.d->time - .02 * (t + 1)) < 1e-6);
        r[0] += v;
        r[1] += cap;
        r[2] = min(r[2], up);
        r[3] = w.sublow;
        r[4] += 4 * __builtin_popcount(mask);
        r[5] += adapt;
        r[6] += refine;
        r[7] += plastic;
        r[8] += hypot(w.d->qvel[0], w.d->qvel[1]) / 50.;
        r[9] += up / 50.;
        r[10] = torque;
        if (digest) {
          SHA256_Update(&hash, x, w.D * sizeof(float));
          SHA256_Update(&hash, act, n * sizeof(double));
          SHA256_Update(&hash, w.d->qpos, w.m->nq * sizeof(double));
          SHA256_Update(&hash, w.d->qvel, w.m->nv * sizeof(double));
          SHA256_Update(&hash, &v, sizeof v);
          SHA256_Update(&hash, brain.h, sizeof brain.h);
          SHA256_Update(&hash, brain.center, sizeof brain.center);
          SHA256_Update(&hash, brain.beta, sizeof brain.beta);
          SHA256_Update(&hash, brain.a.data(), n * sizeof(Channel));
          auto y = x + 3 * n;
          int bin = int((atan2(y[12], y[11]) + M_PI) * 4 / M_PI);
          bin = min(7, max(0, bin));
          r[28 + bin] += v;
          r[36 + bin] += 1;
          for (int k = 0; k < K; k++)
            r[12 + k] += brain.beta[k] / 50.;
          for (int i = 0; i < n; i++) {
            r[11] += xi[i] * xi[i];
            r[20 + i] += brain.a[i].g / 50.;
            for (auto &p : brain.a[i].W)
              r[44] += (p[0] * p[0] + p[1] * p[1]) / 50.;
          }
          r[45] += brain.shock / 50.;
        }
      }
    }
    if (digest)
      SHA256_Final(digest, &hash);
    if (p99) {
      sort(ms.begin(), ms.end());
      *p99 = ms[size_t(.99 * ms.size())];
    }
  }
};
extern "C" void evaluate(int count, const int *jobs, const double *weather,
                         const double *goals, const double *xp,
                         const double *weights, int secs, double *rows,
                         unsigned char *sha, double *times) {
#pragma omp parallel for schedule(dynamic, 1)
  for (int j = 0; j < count; j++) {
    auto p = jobs + 4 * j;
    int field = p[0], seed = p[1], arm = p[2],
        body = field == 3 || field == 4 || field == 6;
    assert(seed >= 8001 && seed <= 8008 && field >= 0 && field < 7 &&
           arm >= -1 && arm < 4);
    int idx = 8 * body + seed - 8001;
    Life life(body, field, arm, goals + idx * 4096, weather + idx * 16500 * 41,
              xp + idx * 16500 * 8, arm < 0 ? weights + p[3] * 130 : nullptr);
    life.run(secs, rows + j * secs * 48, sha ? sha + j * 32 : nullptr,
             times ? times + j : nullptr);
  }
}
extern "C" void perm_test(int n, int ticks, int arm, const float *obs,
                          const double *xp, const double *fixed,
                          double *actions) {
  Circuit c(n, arm < 0 ? fixed : nullptr);
  vector<double> zero(n);
  for (int t = 0; t < ticks; t++) {
    bool adapt = arm >= 0 && (t < 13499 || t >= 15000);
    c.tick(obs + t * (3 * n + 14), adapt ? xp + t * n : zero.data(),
           actions + t * n, adapt, adapt && (arm != 1 || t < 3000), arm != 2,
           adapt && (arm != 3 || t < 3000));
  }
}
