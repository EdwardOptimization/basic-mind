#include "world.hpp"
#include <cassert>
#include <iomanip>
#include <sstream>
#include <string>
using namespace std;
static_assert(sizeof(mjtNum) == 8 && sizeof(F) == 4 && P == 34 + J);
enum Test { ABA, Front, Rear, Gain, Crawler, Transfer };
const char *names[] = {"aba", "front", "rear", "gain", "crawler","transfer"};
struct Stats {
  int counts[4]{}, first = -1, onset = -1;
  double sum = 0, low = 1, torque = 0;
  int caps = 0, active = 0, writes = 0, diff = 0, silent = 0, last = 0,
      checks = 0;
};
struct Life {
  World w;
  Brain b;
  int arm, mask = 0, t = 0;
  const double *wx;
  const F *noise;
  Life(const double *g, int a, const double *x, const double *goals, const F *z)
      : w(mj_copyModel(nullptr, orig), goals), b(g, a), arm(a), wx(x),
        noise(z) {}
  Life(const Life &) = default;
  ~Life() { mj_deleteModel(w.m); }
  void set(int broken, int gain) {
    mask = broken;
    auto m = w.m;
    for (int i = 0; i < N; i++) {
      bool bad = mask >> i & 1;
      m->actuator_gear[6 * i] = bad ? 0 : 1;
      m->dof_damping[6 + i] = bad ? 10 : .36;
      double r = gain == 1 && (i & 2)   ? .25
                 : gain == 2 && (i & 1) ? .30
                 : gain == 3            ? .35
                                        : 1.;
      m->actuator_gainprm[mjNGAIN * i] = 16 * r;
      m->actuator_biasprm[mjNBIAS * i + 1] = -16 * r;
    }
  }
  void tick(bool pure, int i, Stats &s, vector<double> *all,
            vector<double> *act) {
    auto p = wx + t * (D + 3);
    F x[D], u[N], base[N];
    w.obs(x, p);
    Bank shadow[4];
    if(all && arm)memcpy(shadow,b.slot,sizeof shadow);
    double start = act ? now() : 0;
    b.action(net, x, noise + t * N * J, pure, u, base);
    double dt = act ? now() - start:0;
    bool hit;
    double v = w.step(u, mask, p + D, hit, s.torque);
    if(act)start = now();
    if (!pure)
      b.update(v);
    if(act)dt = (dt + (now() - start)) * 1000;
    bool awake = b.gate > 0, different = memcmp(u, base, sizeof u) != 0;
    if(all && arm)for(int j=0;j<4;j++)if(pure || !awake || j!=b.id)
      assert(!memcmp(&shadow[j],&b.slot[j],sizeof(Bank)));
    if (act)all->push_back(dt);
    if (act && awake)
      act->push_back(dt);
    if (awake) {
      s.last = 20 * (i + 1);
      s.counts[b.id]++;
      if (s.first < 0) {
        s.first = b.id;
        s.onset = 20 * i;
      }
    }
    for (auto val : u)
      assert(isfinite(val));
    s.active += awake;
    s.writes += !pure && awake && arm!=3;
    s.diff += different;
    s.silent += different && !awake;
    s.low = min(s.low, w.d->xmat[17]);
    s.caps += hit;
    s.sum += v;
    s.checks += 4 * __builtin_popcount(mask);
    ++t;
    assert(isfinite(v) && isfinite(b.gate) && isfinite(w.d->xmat[17]) &&
           isfinite(w.d->qpos[2]));
    assert(abs(w.d->time - .02 * t) < 1e-6);
  }
};
using Weights = array<F, N * J>;
Weights weights(const Bank &b) {
  Weights r;
  for (int i = 0; i < N * J; i++)
    r[i] = b.cell[i / J][i % J].w;
  return r;
}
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
string run(int seed, int arm, int test, int gain, int injury, const double *g,
           const double *x, const double *goals, const F *z, bool nofork) {
  ostringstream out;
  out << setprecision(17);
  Life a(g, arm, x, goals, z);
  vector<double> all, act;
  Weights old{};
  auto block = [&](Life &l, string tag, bool damaged) {
    bool pure = tag != "live";
    int t = l.t;
    Stats s;
    l.w.sublow = 1;
    Brain before = l.b;
    for (int i = 0; i < 1500; i++)
      l.tick(pure, i, s, &all,
             !pure && damaged ? &act : nullptr);
    if (pure) {
      auto &b = l.b;
      assert(!memcmp(before.slot, b.slot, sizeof b.slot) &&
             before.used == b.used);
      assert(!memcmp(&before.healthy, &b.healthy, sizeof(Latent)));
    }
    if (l.arm && !s.active)
      assert(!memcmp(before.slot, l.b.slot, sizeof before.slot));
    auto u = weights(before.slot[max(0, before.last)]);
    double norm = 0;
    for (auto f : u)
      norm += abs(f);
    out << names[test] << ',' << seed << ',' << arm << ',' << gain << ','
        << l.mask << ',' << t / 50 << ',' << tag << ',' << s.sum << ','
        << s.caps << ',' << s.low << ',' << l.w.sublow << ',' << s.active << ','
        << s.writes << ',' << s.diff << ',' << s.silent << ',' << s.last << ','
        << s.torque << ',' << s.checks << ',' << norm << ','
        << abs(l.w.d->time - .02 * l.t) << ',' << s.first << ',' << s.onset
        << ',' << l.b.used << ',' << s.counts[0] << ',' << s.counts[1] << ','
        << s.counts[2] << ',' << s.counts[3] << '\n';
  };
  auto probe = [&](bool zero, bool swap) {
    if (nofork)
      return;
    auto start = state(a);
    Brain before = a.b;
    for (int m = 0; m <= int(zero) + int(swap); m++) {
      Life c(a);
      assert(state(c) == start && c.w.d != a.w.d && c.w.m != a.w.m &&
             c.noise == a.noise && c.wx == a.wx && c.w.goals == a.w.goals);
      assert(!memcmp(&c.b, &a.b, sizeof(Brain)));
      if (m == 1)
        for (auto &slot : c.b.slot)
          for (auto &row : slot.cell)
            for (auto &cell : row)
              cell.w = 0;
      if (m == 2) {
        if (!arm) {
          auto &b = c.b.slot[0];
          for (int i = 0; i < N * J; i++)
            b.cell[i / J][i % J].w = old[i];
        } else
          c.b.forced = c.b.last;
      }
      block(c, m == 0 ? "P" : m == 1 ? "Z" : arm ? "S" : "old", true);
      assert(state(a) == start && !memcmp(&before, &a.b, sizeof(Brain)));
    }
  };
  for (int t = 0; t < (test == ABA ? 510 : 330); t += 30) {
    bool damage =
        t >= 60 && (test == ABA ? (t < 240 || (t >= 270 && t < 450) || t >= 480)
                                : (t < 300));
    if (test == ABA && (t == 240 || t == 450)) {
      if (t == 240)
        old = weights(a.b.slot[0]);
      probe(t == 240, false);
    }
    int mask = test == ABA ? (t == 480 || t < 240 ? 10 : 160) : injury;
    a.set(damage ? mask : 0, damage ? gain : 0);
    if (test == ABA && t == 480)
      probe(true, true);
    if (test != ABA && t == 270)
      probe(true, false);
    if ((test == Front || test == Rear) &&
        (t == 90 || t == 120 || t == 150 || t == 210))
      probe(false, false);
    block(a, "live", damage);
  }
  auto latency = [](vector<double> &v) {
    sort(v.begin(), v.end());
    return v.empty() ? 0. : v[size_t(.99 * v.size())];
  };
  out << "@," << names[test] << ',' << seed << ',' << arm << ',' << gain << ','
      << all.size() << ',' << act.size() << ',' << latency(all) << ','
      << latency(act) << '\n';
  return out.str();
}

extern "C" int FN(batch)(const char *path, int first, int n, int test, int arm,
                     int nofork, int transfer_mask, const double *genes, const double *wx,
                     const double *goals, const F *z) {
  assert(orig->opt.timestep == .005 && orig->nu == N);
  int T = test == ABA ? 25500 : 16500, threads = 0;
  vector<string> rows(n);
#pragma omp parallel num_threads(28)
  {
#pragma omp single
    threads = omp_get_num_threads();
#pragma omp for schedule(dynamic)
    for (int s = 0; s < n; s++) {
      int mix[] = {10, 2, 40, 32, 10, 8, 40, 32};
      int injury = test == Transfer ? transfer_mask : test == Gain ? 0
                   : test == Crawler ? mix[s % 8]
                   : test == Rear    ? 160
                                     : 10;
      rows[s] = run(first + s, arm, test, test == Gain ? 2 : 0, injury, genes,
                    wx + s * T * (D + 3), goals + s * 4096, z + s * T * N * J,
                    nofork);
    }
  }
  auto fp = fopen(path, "w");
  assert(fp);
  for (auto &r : rows)
    fputs(r.c_str(), fp);
  fclose(fp);
  return threads;
}
// Score lives in the physical evaluator only. Never forward interventions to
// Brain.
extern "C" int FN(train)(int pop, int ns, const int *masks, const double *g,
                     const double *wx, const double *goals, const F *z,
                     double *out) {
  int threads = 0;
#pragma omp parallel num_threads(28)
  {
#pragma omp single
    threads = omp_get_num_threads();
#pragma omp for schedule(dynamic)
    for (int i = 0; i < pop * ns; i++) {
      int k = i % ns, mask = masks[k];
      auto p = out + i * 12;
      Life a(g + (i / ns) * P, 2, wx + k * 16500 * (D + 3), goals + k * 4096,
             z + k * 16500 * N * J);
      Stats stats[11];
      for (int l = 0; l < 11; l++) {
        bool damaged = l >= 2 && l < 10;
        a.set(damaged ? mask : 0, damaged && mask == 0 ? 2 : 0);
        for (int t = 0; t < 1500; t++)
          a.tick(l == 9, t, stats[l], nullptr, nullptr);
      }
      p[0] = stats[0].sum / 1.5;
      p[1] = stats[0].active;
      p[2] = stats[1].active;
      p[3] = (stats[4].sum + stats[5].sum) / 3.0;
      p[4] = stats[9].sum / 1.5;
      p[5] = stats[9].caps;
      p[6] = 1;
      p[7] = stats[10].last;
      p[8] = 0;
      p[9] = 0;
      p[10] = 0;
      p[11] = a.b.used; assert(a.t==16500);
      for (auto &s : stats) {
        p[6] = min(p[6], s.low);
        p[8] = max(p[8], s.torque);
        p[9] += s.silent;
        p[10] += s.checks;
      }
      assert(p[8] == 0 && p[9] == 0);
    }
  }
  return threads;
}
