#include "world.hpp"
#include "model.hpp"
static_assert(sizeof(mjtNum) == 8 && sizeof(F) == 4);
const char *names[] = {"front", "rear", "gain", "crawler"};
struct Stats {
  uint64_t stream = 1469598103934665603ULL;
  int candidates = 0;
  double normerr = 0;
  int fits = 0, pulses = 0, shortest = 99999, lastOpen = 0, reopen = 0,
      restart = 0;
  bool shut = false, quiet = false;
  double sum = 0, low = 1, torque = 0, silent = 0, ev = 0, fast = 0;
  int hits = 0, active = 0, writes = 0, diff = 0, last = 0, checks = 0,
      opened = 0, changes = 0;
};
struct Life {
  World w;
  F2 b;
  double value = 0;
  int mask = 0, t = 0, previous = -99999;
  const double *wx;
  const F *z;
  Life(const double *g, int a, int profile, int width, const int *perm,
       const double *x, const double *goals, const F *noise, bool diag)
      : w(mj_copyModel(nullptr, orig), goals), b(g, a, profile, perm), wx(x),
        z(noise) {}
  Life(const Life &) = default;
  ~Life() { mj_deleteModel(w.m); }
  void set(int injury, bool gain) {
    mask = injury;
    for (int i = 0; i < N; i++) {
      double k = gain && (i & 1) ? 16 * .30 : 16;
      w.m->actuator_gainprm[mjNGAIN * i] = k;
      w.m->actuator_biasprm[mjNBIAS * i + 1] = -k;
    }
  }
  void tick(bool pure, int i, Stats &s, vector<double> *act) {
    auto p = wx + t * (D + 3);
    F x[D], u[N], base[N];
    w.obs(x, p);
    Bank old[4];
    Cerebellum cb[4];
    memcpy(old, b.slot, sizeof old);
    memcpy(cb, b.cb, sizeof cb);
    double st = now();
    b.act(net, x, z + t * N * J, pure, u, base);
    double dt = now() - st;
    bool hit;
    double v = w.step(u, mask, p + D, hit, s.torque);
    if (!pure && b.mode <= Original) {
      st = now();
      b.update(v);
      dt += now() - st;
    }
    bool awake = b.gate > 0, diff = memcmp(u, base, sizeof u);
    for (int j = 0; j < 4; j++) {
      if (pure || j != b.id || (!awake && b.mode))
        assert(!memcmp(old + j, b.slot + j, sizeof(Bank)));
      if (!b.writing || j != b.id)
        assert(!memcmp(cb + j, b.cb + j, sizeof(Cerebellum)));
      bool changed = memcmp(old[j].cell, b.slot[j].cell, sizeof old[j].cell);
      if (!awake || pure || b.mode == Explore)
        assert(!changed);
      s.changes += changed;
    }
    assert(!s.torque && (awake || !diff));
    if (!awake)
      for (int j = 0; j < N; j++)
        s.silent = max(s.silent, abs(double(u[j]) - base[j]));
    if (awake) {
      if (act)
        act->push_back(1000 * dt);
      s.last = (i + 1) * 20;
    }
    if (b.fitted) {
      assert(b.writing && t - previous == 1 + 1);
      s.fits++;
    }
    if (b.mode >= CerebBG && b.mode <= Explore) {
      assert(b.due == (t % (1 + 1) == 0));
      assert(b.fired == (b.due && awake && !pure));
      if (b.due) {
        s.candidates++;
        for (int j = 0; j < N; j++) {
          uint32_t bits = 0;
          memcpy(&bits, z + t * N * J + j * J, sizeof bits);
          s.stream = (s.stream ^ bits) * 1099511628211ULL;
        }
      }
    }
    if (b.fired) {
      assert(!pure && awake && t - previous > 1);
      s.shortest = min(s.shortest, t - previous);
      previous = t;
      s.pulses++;
      s.normerr = max(s.normerr, abs(double(sqrtf(b.norm2) - b.p.amp)));
      assert(s.normerr < 1e-6);
    }
    if (b.comp.open) {
      s.lastOpen = (i + 1) * 20;
      s.reopen += s.shut;
      s.shut = false;
    } else
      s.shut = true;
    if (awake) {
      s.restart += s.quiet;
      s.quiet = false;
    } else
      s.quiet = true;
    s.sum += v;
    value = v;
    if (!pure && b.mode >= CerebBG)
      b.reward = F(v);
    s.hits += hit;
    s.active += awake;
    s.diff += diff;
    s.opened += b.comp.open;
    s.ev = max(s.ev, double(b.comp.second));
    s.fast = max(s.fast, double(b.comp.fast));
    s.writes += b.mode <= Original ? (!pure && awake) : b.td;
    s.low = min(s.low, w.d->xmat[17]);
    s.checks += 4 * __builtin_popcount(mask);
    ++t;
    for (F f : u)
      assert(isfinite(f));
    assert(isfinite(v) && isfinite(w.d->xmat[17]) &&
           abs(w.d->time - .02 * t) < 1e-6);
  }
};
vector<double> state(const Life &a) {
  auto &w = a.w;
  vector<double> x(mj_stateSize(w.m, mjSTATE_INTEGRATION));
  mj_getState(w.m, w.d, x.data(), mjSTATE_INTEGRATION);
  x.insert(x.end(), w.prev, w.prev + N);
  x.insert(x.end(),
           {double(w.spawned), w.gx, w.gy, double(a.t), double(a.mask)});
  x.insert(x.end(), w.d->xmat, w.d->xmat + 9 * w.m->nbody);
  return x;
}
#include "diag.hpp"
string run(int seed, int arm, int test, int profile, int width, int phase,
           const double *g, const double *x, const double *goals, const F *z,
           const int *perm, const double *aux) {
  ostringstream out;
  out << setprecision(17);
  Life a(g, arm, profile, width, perm, x, goals, z, phase == 1);
  vector<double> act;
  string key = string(names[test]) + "," + to_string(seed) + "," +
               to_string(arm) + "," + to_string(profile) + "," +
               to_string(width) + ",";
  auto block = [&](Life &l, string tag) {
    bool pure = tag != "live";
    Stats s;
    int t = l.t / 50;
    l.w.sublow = 1;
    for (int i = 0; i < 1500; i++) {
      int sec = (l.t - 3000) / 50;
      if (!pure && phase < 2 && l.t % 50 == 0) {
        int point = phase == 0 ? (sec == 45   ? 0
                                  : sec == 75 ? 1
                                              : -1)
                               : (sec == 30    ? 0
                                  : sec == 90  ? 1
                                  : sec == 150 ? 2
                                               : -1);
        if (point >= 0)
          diagnose(l, key + to_string(sec) + ",", out, aux + point * AUX,
                   phase == 0);
      }
      l.tick(pure, i, s, pure ? nullptr : &act);
      if (phase < 2 && l.t > 3000 && l.t <= 15000)
        out << "$," << key << l.t - 3001 << "," << l.b.prediction << ","
            << l.value << "," << l.b.gate << "," << l.b.td << "\n";
    }
    out << key << t << "," << tag << "," << l.mask << "," << s.sum << ","
        << s.hits << "," << s.low << "," << l.w.sublow << "," << l.w.d->xmat[17]
        << "," << s.active << "," << s.writes << "," << s.changes << ","
        << s.diff << "," << s.silent << "," << s.last << "," << s.torque << ","
        << s.checks << "," << l.b.used << "," << s.opened << "," << s.ev << ","
        << s.fast << "," << s.fits << "," << s.pulses << "," << s.shortest
        << "," << s.normerr << "," << s.lastOpen << "," << s.reopen << ","
        << s.restart << "," << s.candidates << "," << s.stream << "\n";
  };
  for (int t = 0; t < (phase == 0 ? 150 : 330); t += 30) {
    bool damaged = t >= 60 && t < 300;
    a.set(!damaged || test == 2 ? 0
          : test == 3           ? 40
          : test == 1           ? 160
                                : 10,
          damaged && test == 2);
    auto start = state(a);
    F2 before = a.b;
    if (phase == 2 && (t == 270 || (test == 1 && (t == 90 || t == 120 ||
                                                  t == 150 || t == 210)))) {
      for (int k = 0; k < (t == 270 ? 2 : 1); k++) {
        Life c(a);
        assert(state(c) == start && !memcmp(&c.b, &a.b, sizeof(F2)));
        if (k & 1)
          for (auto &s : c.b.slot)
            for (auto &r : s.cell)
              for (auto &v : r)
                v.w = 0;

        block(c, k == 0 ? "P" : "Z");
      }
    }
    assert(state(a) == start && !memcmp(&a.b, &before, sizeof(F2)));
    block(a, "live");
  }
  sort(act.begin(), act.end());
  out << "@," << key << act.size() << ","
      << (act.empty() ? 0 : act[size_t(.99 * act.size())]) << "\n";
  return out.str();
}
extern "C" int FN(batch)(const char *file, int count, int test, int arm,
                         int profile, int width, int phase, int first,
                         const double *g, const double *wx, const double *goals,
                         const F *z, const int *perm, const double *aux) {
  assert((first >= 3001 && first + count <= 3009 && phase <= 1) ||
         (phase == 2 && first >= 7101 && first + count <= 7133));
  assert(orig->opt.timestep == .005 && orig->nu == N &&
         (test == 3) == (N == 6));
  constexpr int T = 16500;
  int threads = 0;
  assert(
      (phase >= 0 && phase < 2 && arm == CerebBG && (test == 1 || test == 3)) ||
      (phase == 2 && width > 0 && arm >= 0 && arm <= 7));
  int variants = phase == 0 ? 8 : 1;
  int batch = count * variants;
  vector<string> rows(batch);
#pragma omp parallel num_threads(28)
  {
#pragma omp single
    threads = omp_get_num_threads();
#pragma omp for schedule(dynamic)
    for (int k = 0; k < batch; k++) {
      int i = k % count, j = k / count;
      rows[k] = run(first + i, arm, test, profile + j, 1, phase, g,
                    wx + i * T * (D + 3), goals + i * 4096, z + i * T * N * J,
                    perm + i * N, aux + i * 3 * AUX);
    }
  }
  FILE *f = fopen(file, "w");
  assert(f);
  for (auto &r : rows)
    fputs(r.c_str(), f);
  fclose(f);
  return threads;
}
