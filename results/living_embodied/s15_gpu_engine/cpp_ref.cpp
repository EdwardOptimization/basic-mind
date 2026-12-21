// Single-threaded, native double precision. Only the authorized world and
// brain.
#include "../s15b2_exam_formal_showdown/infant.hpp"
#include "../s15c2_agc_abc_synaptogenesis/world.hpp"
using namespace infant;
static_assert(mjVERSION_HEADER == 4002000);
#ifdef NDEBUG
#error Assertions required
#endif

static mjModel *load(int n) {
  char err[2048]{};
  const char *path = n == 8 ? "../e3_scale500k_multimorph/raw/quad.xml"
                            : "../e3_scale500k_multimorph/raw/crawler.xml";
  mjModel *m = mj_loadXML(path, nullptr, err, sizeof(err));
  assert(m && m->nu == n && m->opt.timestep == .005 && mj_version() == 4002000);
  return m;
}

extern "C" void trace(int n, int count, const F *g, const F *x,
                      const double *eps, double *actions, double *syn) {
  Brain b(n, g);
  for (int t = 0; t < count; t++) {
    b.tick(x + t * (3 * n + 14), eps + t * n, actions + t * n, true, true);
    for (auto &a : b.a)
      for (auto &s : a.syn) {
        *syn++ = s.w;
        *syn++ = s.s1;
        *syn++ = s.s2;
        *syn++ = s.e;
        *syn++ = s.lag;
      }
  }
}
extern "C" void evaluate(int f, int arm, int clone, const F *g,
                         const double *wx, const double *goals, double *r,
                         F *obs) {
  const int masks[] = {10, 160, 0, 40};
  int n = f == 3 ? 6 : 8;
  World w(load(n), goals);
  Brain b(n, g);
  double torque = 0;
  int first = 330, checks = 0;
  auto tick = [&](World &sim, Brain &brain, int t, bool pure) {
    bool hurt = t >= 3000 && t < 15000;
    int mask = hurt ? masks[f] : 0;
    F x[38], u[8];
    double act[8];
    auto p = wx + t * 49;
    sim.obs(x, p);
    if (obs && t < 500)
      copy_n(x, sim.D, obs + t * sim.D);
    brain.tick(x, p + 41, act, !pure, !pure && (!arm || t < 3000));
    for (int i = 0; i < n; i++) {
      assert(isfinite(act[i]));
      u[i] = act[i];
      double kp = hurt && f == 2 && (i & 1) ? 16 * .30 : 16;
      sim.m->actuator_gainprm[i * mjNGAIN] = kp;
      sim.m->actuator_biasprm[i * mjNBIAS + 1] = -kp;
    }
    bool cap;
    double v = sim.step(u, mask, p + sim.D, cap, torque);
    assert(torque == 0 && isfinite(v) && isfinite(sim.d->xmat[17]) &&
           abs(sim.d->time - (t + 1) * .02) < 1e-6);
    checks += 4 * __builtin_popcount(mask);
    if (sim.d->xmat[17] <= 0)
      first = min(first, t / 50);
    return v;
  };
  for (int t = 0; t < (obs ? 500 : 16500); t++) {
    if (t == 13500 && clone) {
      World copy(w);
      Brain shadow = b;
      for (int s = t; s < 15000; s++)
        r[3] += tick(copy, shadow, s, true);
      assert(!memcmp(shadow.a.data(), b.a.data(), n * sizeof(Channel)));
    }
    double v = tick(w, b, t, !clone && t >= 13499 && t < 15000);
    int phase = (t >= 1500) + (t >= 3000) + (t >= 13500) + (t >= 15000);
    if (t >= 500 && (!clone || phase != 3))
      r[phase] += v;
  }
  int seconds[] = {20, 30, 210, 30, 30};
  for (int j = 0; j < 5; j++)
    r[j] *= 20. / seconds[j];
  r[5] = first >= 60;
  r[6] = first / 330.;
  r[7] = first == 330;
  r[8] = r[7] && r[3] >= 40;
  r[9] = checks;
}
