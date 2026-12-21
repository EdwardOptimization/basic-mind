#include "life.hpp"
static mjModel *models[2];
extern "C" int init() {
  models[0] = load("../e3_scale500k_multimorph/raw/quad.xml", 8);
  models[1] = load("../e3_scale500k_multimorph/raw/crawler.xml", 6);
  return omp_get_max_threads();
}
extern "C" void run(int count, int secs, const int *jobs, const float *g,
                    const double *weather, double *out) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(32)
  for (int l = 0; l < count; l++) {
    assert(omp_get_num_threads() == 32);
    auto j = jobs + 4 * l;
    int a = j[0], f = j[1], i = j[2], seed = j[3];
    assert(a >= 0 && a < 3 && f >= 0 && f < 4);
    Life h(models[f == 3], g + 60 * i, a, f);
    auto &w = h.w;
    auto &m = h.atlas;
    auto row = out + 8 * l;
    bool alive = true;
    for (int s = 0; s < secs; s++) {
      h.injury(s);
      h.choose(s);
      w.sublow = 1;
      Window win;
      double var = 0;
      for (int t = s * 50; t < (s + 1) * 50; t++) {
        const double *p = weather + (seed * 16500 + t) * 49;
        F x[64], u[12];
        double act[12];
        w.obs(x, p);
        var += h.b.tick(x, p + 41, act, true, true, m.c[m.idx],
                        win.see(x + 3 * w.N), h.loss());
        for (int k = 0; k < w.N; k++) {
          assert(isfinite(act[k]));
          u[k] = act[k];
        }
        bool cap;
        w.step(u, h.mask, p + w.D, cap, h.torque);
      }
      win.finish();
      m.update(win.z, m.c[m.idx], w.sublow > 0);
      alive &= w.sublow > 0;
      row[0] += alive;
      if (s >= secs / 2) {
        row[2] += m.R;
        row[3] += m.V;
        row[4] += m.R * m.V;
        row[5] += m.R * m.R * exp(-var / 50 / .0025);
      }
      row[6] += 200 * __builtin_popcount(h.mask);
    }
    row[0] /= secs;
    row[1] = alive;
    for (int k = 2; k < 6; k++)
      row[k] /= secs / 2;
    row[7] = h.torque;
    assert(h.torque == 0 && abs(w.d->time - secs) < 1e-6);
  }
}
