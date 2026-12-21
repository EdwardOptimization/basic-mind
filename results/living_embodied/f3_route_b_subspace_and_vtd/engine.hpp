#include "world.hpp"
static_assert(sizeof(mjtNum) == 8 && sizeof(F) == 4 && P == 52 && J == 18);
const char *names[] = {"rear", "crawler", "front", "gain"};
const char *labels[] = {"F3-00",          "F3-10",        "F3-01",
                        "F3-11",          "F3-ShuffledJ", "E3",
                        "Explore-Frozen", "Frozen-Base"};
struct Life {
  World w;
  Brain b;
  Life(const double *g, int a, int profile, const int *perm,
       const double *goals)
      : w(mj_copyModel(nullptr, orig), goals), b(g, a, profile, perm) {}
  Life(const Life &) = default;
  ~Life() { mj_deleteModel(w.m); }
};
vector<double> state(World &w) {
  vector<double> x(mj_stateSize(w.m, mjSTATE_INTEGRATION));
  mj_getState(w.m, w.d, x.data(), mjSTATE_INTEGRATION);
  x.insert(x.end(), w.prev, w.prev + N);
  x.insert(x.end(), {double(w.spawned), w.gx, w.gy});
  x.insert(x.end(), w.d->xmat, w.d->xmat + 9 * w.m->nbody);
  return x;
}
double latency(vector<double> v) {
  if (v.empty())
    return 0;
  sort(v.begin(), v.end());
  return v[size_t(.99 * v.size())];
}
string run(int seed, int test, int arm, int profile, bool dev, const double *g,
           const double *wx, const double *goals, const F *z, const int *perm) {
  Life a(g, arm, profile, perm, goals);
  ostringstream head, out;
  head << names[test] << ',' << seed << ',' << labels[arm] << ',' << profile
       << ',';
  out << setprecision(17);
  vector<double> act, full;
  auto block = [&](Life &l, int start, char branch) {
    bool pure = branch != 'L', damage = start >= 60 && start < 300;
    int mask = !damage     ? 0
               : test == 0 ? 160
               : test == 1 ? 40
               : test == 2 ? 10
                           : 0;
    bool gain = damage && test == 3;
    World &w = l.w;
    Brain &b = l.b;
    auto &fx = b.fx;
    w.sublow = 1;
    double sum = 0, low = 1, torque = 0, silent = 0, energy = 0, dead = 0,
           live = 0, joint = 0, raw = 0, scaled = 0, eff = 0;
    double cols[N]{}, minimum = 10, maximum = 0;
    int hits = 0, active = 0, writes = 0, changes = 0, last = 0, checks = 0,
        fits = 0, nd = 0, nl = 0, diff = 0;
    uint64_t fingerprint = 1469598103934665603ULL;
    for (int j = 0; j < N; j++) {
      double k = gain && (j & 1) ? 16 * .30 : 16.;
      w.m->actuator_gainprm[mjNGAIN * j] = k;
      w.m->actuator_biasprm[mjNBIAS * j + 1] = -k;
    }
    for (int i = 0; i < 1500; i++) {
      int t = start * 50 + i;
      const double *p = wx + t * (D + 3);
      F x[D], u[N], base[N], next[D];
      w.obs(x, p);
      Bank old[4];
      memcpy(old, b.slot, sizeof old);
      Cerebellum ck[4];
      memcpy(ck, fx.cb, sizeof ck);
      double st = now();
      b.action(net, x, z + t * N * J, pure, u, base);
      double dt = now() - st;
      bool awake = b.gate > 0, hit;
      double v = w.step(u, mask, p + D, hit, torque);
      if (!pure) {
        st = now();
        if (awake && fx.vtd)
          w.obs(next, p + D + 3);
        b.update(F(v), next);
        dt += now() - st;
      }
      for (int j = 0; j < 4; j++) {
        if (pure || j != b.id || (!awake && b.mode))
          assert(!memcmp(old + j, b.slot + j, sizeof(Bank)));
        if (pure || j != b.id || !awake)
          assert(!memcmp(ck + j, fx.cb + j, sizeof(Cerebellum)));
        bool change = memcmp(old[j].cell, b.slot[j].cell, sizeof old[j].cell);
        if (pure || !awake || arm >= 6)
          assert(!change);
        changes += change;
      }
      for (int j = 0; j < N; j++) {
        assert(isfinite(u[j]));
        uint32_t bits;
        memcpy(&bits, u + j, 4);
        fingerprint = (fingerprint ^ bits) * 1099511628211ULL;
        if (!awake)
          silent = max(silent, abs(double(u[j]) - base[j]));
      }
      bool changed = memcmp(u, base, sizeof u);
      assert(awake || !changed);
      diff += changed;
      if (awake) {
        last = 20 * (i + 1);
        active++;
        if (!pure) {
          if (damage)
            act.push_back(dt * 1000);
          full.push_back(dt * 1000);
          writes += arm < 6;
          double e = 0;
          for (int j = 0; j < N; j++) {
            double m = fx.m[j];
            assert(isfinite(m) && m >= .099999);
            e += m * m;
            cols[j] += m;
            minimum = min(minimum, m);
            maximum = max(maximum, m);
            if (mask >> j & 1) {
              dead += m;
              nd++;
            } else {
              live += m;
              nl++;
            }
          }
          energy = max(energy, abs(e / N - 1));
          assert(energy < 2e-6);
          if (fx.fitted) {
            fits++;
            auto &c = fx.cb[b.id];
            for (int k = 4; k < S; k++)
              for (F r : c.w[k])
                joint += double(r) * r;
          }
          if (fx.vtd) {
            raw += double(fx.raw) * fx.raw;
            scaled += double(fx.scaled) * fx.scaled;
            eff += double(fx.eff) * fx.eff;
          }
        }
      }
      sum += v;
      hits += hit;
      low = min(low, w.d->xmat[17]);
      checks += 4 * __builtin_popcount(mask);
      assert(isfinite(v) && isfinite(b.gate) && isfinite(w.d->xmat[17]) &&
             abs(w.d->time - .02 * (t + 1)) < 1e-6);
    }
    out << head.str() << start << ',' << branch << ',' << mask << ',' << gain
        << ',' << sum << ',' << hits << ',' << low << ',' << w.sublow << ','
        << w.d->xmat[17] << ',' << active << ',' << writes << ',' << changes
        << ',' << last << ',' << diff << ',' << silent << ',' << torque << ','
        << checks << ',' << energy << ',' << dead << ',' << nd << ',' << live
        << ',' << nl << ',' << fits << ',' << joint << ',' << raw << ','
        << scaled << ',' << eff << ',' << (nl ? minimum : 0) << ',' << maximum
        << ',' << b.used << ',' << fingerprint;
    for (int j = 0; j < 8; j++)
      out << ',' << (j < N ? cols[j] : 0);
    out << '\n';
  };
  for (int t = 0; t < (dev ? 150 : 330); t += 30) {
    if (!dev && (t == 270 ||
                 (!test && (t == 90 || t == 120 || t == 150 || t == 210)))) {
      auto backup = state(a.w);
      Brain before = a.b;
      for (char q : {'P', 'Z'}) {
        Life c(a);
        assert(state(c.w) == backup && c.w.m != a.w.m && c.w.d != a.w.d &&
               !memcmp(&a.b, &c.b, sizeof(Brain)));
        if (q == 'Z')
          for (auto &bank : c.b.slot)
            for (auto &row : bank.cell)
              for (auto &cell : row)
                cell.w = 0;
        block(c, t, q);
        assert(state(a.w) == backup && !memcmp(&before, &a.b, sizeof(Brain)));
      }
    }
    block(a, t, 'L');
  }
  if (dev)
    for (char q : {'P', 'Z'}) {
      Life c(a);
      if (q == 'Z')
        for (auto &bank : c.b.slot)
          for (auto &row : bank.cell)
            for (auto &cell : row)
              cell.w = 0;
      block(c, 150, q);
    }
  out << "@," << head.str() << act.size() << ',' << latency(act) << ','
      << full.size() << ',' << latency(full) << '\n';
  return out.str();
}
extern "C" int FN(batch)(const char *path, int first, int n, int test,
                         int profile, const double *genes, const double *wx,
                         const double *goals, const F *z, const int *perm) {
  bool dev = profile < 0;
  assert(orig->opt.timestep == .005 && orig->nu == N &&
         ((test == 1) == (N == 6)));
  assert(dev ? (first == 3001 && n == 8 && test < 2)
             : (first >= 7101 && first + n <= 7133 && profile < 4));
  int jobs = n * (dev ? 4 : 8), threads = 0;
  vector<string> rows(jobs);
#pragma omp parallel num_threads(28)
  {
#pragma omp single
    threads = omp_get_num_threads();
#pragma omp for schedule(dynamic)
    for (int i = 0; i < jobs; i++) {
      int s = i % n, arm = dev ? 3 : i / n;
      rows[i] = run(first + s, test, arm, dev ? i / n : profile, dev,
                    genes + (arm == 5 ? 52 : 0), wx + s * 16501 * (D + 3),
                    goals + s * 4096, z + s * 16500 * N * J, perm + s * N);
    }
  }
  FILE *fp = fopen(path, "w");
  assert(fp);
  for (auto &r : rows)
    fputs(r.c_str(), fp);
  fclose(fp);
  return threads;
}
