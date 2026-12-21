#include "life.hpp"
#include <openssl/sha.h>
constexpr int C = 22;
static Z command(int k) {
  Z z{};
  z[k / 2] = k % 2 ? -1 : 1;
  return z;
}
static void cloneCheck(const Life &a, const Life &b) {
  auto m = a.w.m;
  int n = mj_stateSize(m, mjSTATE_INTEGRATION);
  vector<double> x(n), y(n);
  mj_getState(m, a.w.d, x.data(), mjSTATE_INTEGRATION);
  mj_getState(b.w.m, b.w.d, y.data(), mjSTATE_INTEGRATION);
  assert(x == y && a.w.m != b.w.m && a.w.d != b.w.d && a.w.prev == b.w.prev &&
         a.w.gx == b.w.gx && a.w.gy == b.w.gy && a.w.spawned == b.w.spawned);
}
static void simulate(mjModel *m, int arm, int f, const float *g,
                     const double *wx, const double *eps, const double *goals,
                     double *rows, unsigned char *digest, double *p99) {
  Life live(m, g, arm, f, goals);
  vector<double> ms[3];
  SHA256_CTX hash;
  SHA256_Init(&hash);
  auto sec = [&](Life &h, int s, bool pure) {
    auto &w = h.w;
    auto &b = h.b;
    auto &atlas = h.atlas;
    int n = w.N;
    auto r = rows + C * (pure ? s + 60 : s);
    Brain before = b;
    w.sublow = 1;
    h.injury(s);
    if (!pure && !goals)
      h.choose(s);
    Window win;
    bool plastic = !pure && (arm != 3 || s < 60);
    r[17] = 1;
    for (int t = 50 * s; t < 50 * s + 50; t++) {
      F x[64]{}, u[12];
      double a[12];
      auto p = wx + t * (w.D + 3);
      w.obs(x, p);
      auto y = x + 3 * n;
      double t0 = now();
      Z z = atlas.c[atlas.idx];
      if (goals) {
        double theta = atan2(double(y[12]), double(y[11]));
        z = {cos(theta), sin(theta), tanh(2 * theta), 0};
        if (!pure)
          atlas.idx = atlas.nearest(z);
      } else if (pure)
        z = command(min(6, (s - 270) / 4));
      for (int i = 0; i < 4; i++)
        win.target[i] += z[i] / 50;
      double loss = h.loss();
      double var =
          b.tick(x, eps + n * t, a, !pure, plastic, z, win.see(y), loss);
      for (int i = 0; i < n; i++) {
        assert(isfinite(a[i]));
        u[i] = a[i];
      }
      double dt = (now() - t0) * 1000;
      ms[0].push_back(dt);
      ms[pure ? 2 : 1].push_back(dt);
      r[4] += var / 50;
      r[5] += loss / 50;
      if (pure)
        assert(var == 0);
      if (!plastic)
        for (int i = 0; i < n; i++)
          assert(!memcmp(before.a[i].syn, b.a[i].syn, sizeof b.a[i].syn));
      bool cap;
      double v = w.step(u, h.mask, p + w.D, cap, h.torque);
      r[6] += v;
      r[7] += cap;
      r[17] = min(r[17], w.d->xmat[17]);
      assert(abs(w.d->time - .02 * (t + 1)) < 1e-6 && h.torque == 0 &&
             isfinite(w.d->xmat[17]) && isfinite(v));
      SHA256_Update(&hash, x, w.D * sizeof(F));
      SHA256_Update(&hash, u, n * sizeof(F));
      SHA256_Update(&hash, w.d->qpos, w.m->nq * sizeof(double));
      SHA256_Update(&hash, w.d->qvel, w.m->nv * sizeof(double));
    }
    win.finish();
    if (!pure) {
      if (goals)
        atlas.idx = atlas.nearest(win.target);
      else
        win.target = atlas.c[atlas.idx];
      atlas.update(win.z, win.target, w.sublow > 0);
    } else {
      assert(!memcmp(before.a.data(), b.a.data(), n * sizeof(Channel)) &&
             !memcmp(before.center, b.center, sizeof b.center) &&
             !memcmp(before.beta, b.beta, sizeof b.beta) &&
             b.baseline == before.baseline && b.smooth == before.smooth);
      if (!goals)
        win.target = command(min(6, (s - 270) / 4));
    }
    r[0] = atlas.R;
    r[1] = atlas.V;
    r[2] = atlas.V * atlas.R;
    r[3] = atlas.size;
    r[8] = w.sublow;
    copy_n(win.z.data(), 4, r + 9);
    copy_n(win.target.data(), 4, r + 13);
    r[18] = 200 * __builtin_popcount(h.mask);
    r[19] = h.torque;
    r[20] = atlas.idx;
    r[21] = atlas.q[atlas.idx];
  };
  for (int s = 0; s < 330; s++) {
    if (s == 270) {
      Life clone(live);
      cloneCheck(live, clone);
      for (int j = 270; j < 300; j++)
        sec(clone, j, true);
    }
    sec(live, s, false);
  }
  SHA256_Final(digest, &hash);
  for (int j = 0; j < 3; j++) {
    auto &v = ms[j];
    sort(v.begin(), v.end());
    p99[j] = v.at(size_t(.99 * v.size()));
  }
}
extern "C" void exam(const char *path, int n, int count, const int *jobs,
                     const float *g, const double *wx, const double *eps,
                     const double *goals, double *rows, unsigned char *digest,
                     double *timing) {
  auto m = load(path, n);
#pragma omp parallel for schedule(dynamic, 1) num_threads(32)
  for (int i = 0; i < count; i++) {
    assert(omp_get_num_threads() == 32);
    auto j = jobs + 4 * i;
    int a = j[0], f = j[1], s = j[2], mode = j[3];
    simulate(m, a, f, g + 60 * min(2, a), wx + s * 16500 * (3 * n + 17),
             eps + s * 16500 * n, mode ? goals + s * 4096 : nullptr,
             rows + i * 360 * C, digest + i * 32, timing + 3 * i);
  }
  mj_deleteModel(m);
}
