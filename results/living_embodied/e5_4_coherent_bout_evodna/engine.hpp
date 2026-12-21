#include "paths.hpp"
#define init FN(init)
#include "world.hpp"
#undef init
#include "bout.hpp"

static_assert(sizeof(mjtNum) == 8 && sizeof(F) == 4 && P == 52);
enum Test { Front, Rear, Gain, Crawler };
const char *names[] = {"front", "rear", "gain", "crawler"};
const char *arms[] = {"E3", "unused","Explore-Frozen","Frozen-Base","WP","Bout-Full","Bout-NoRatchet"};
struct Stats {
  double sat=0, sigma=0,anchor=0;
  double sum = 0, low = 1, torque = 0;
  int caps = 0, active = 0, writes = 0, diff = 0, silent = 0, last = 0,
      checks = 0, first = -1, fall = -1;
};
template <class Agent> struct Life {
  World w;
  Agent b;
  int arm, mask = 0, t = 0;
  const double *wx;
  const F *noise;
  Life(const double *g, int a, const double *x, const double *goals, const F *z)
      : w(mj_copyModel(nullptr, orig), goals), b(g,a), arm(a), wx(x), noise(z) {}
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
    double start = now();
    if (arm == 3) {
      F h[H], y[N];
      net.actor(x, h, y);
      for (int j = 0; j < N; j++)
        u[j] = base[j] = tanhf(y[j]);
    } else
      b.action(net, x, noise + t * N * J, pure, u, base);
    double dt = now() - start;
    bool hit;
    double v = w.step(u, mask, p + D, hit, s.torque);
    start = now();
    if (!pure && arm != 3)
      b.update(v, arm != 2 && arm != 3);
    dt = (dt + (now() - start)) * 1000;
    bool awake = b.gate > 0, different = memcmp(u, base, sizeof u) != 0;
    if (all)
      all->push_back(dt);
    if (act && awake)
      act->push_back(dt);
    if (awake) {
      if(!pure && all){s.sat+=b.sat;s.sigma+=b.sigma;}
      s.last = 20 * (i + 1);
      if (s.first < 0)
        s.first = 20 * i;
    }
    if (w.d->xmat[17] <= 0 && s.fall < 0)
      s.fall = 20 * (i + 1);
    s.active += awake;
    s.writes += !pure && arm != 2 && arm != 3 && awake;
    s.diff += different;
    s.silent += different && !awake;
    for (F val : u)
      assert(isfinite(val));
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
template <class Agent> Weights weights(const Agent &b) {
  Weights r;
  for (int i = 0; i < N * J; i++)
    if constexpr(is_same_v<Agent,Bout>)r[i]=b.read(i/J,i%J);
    else r[i] = b.cell[i / J][i % J].w;
  return r;
}
template <class Agent> vector<double> state(const Life<Agent> &a) {
  auto &w = a.w;
  vector<double> x(mj_stateSize(w.m, mjSTATE_INTEGRATION));
  mj_getState(w.m, w.d, x.data(), mjSTATE_INTEGRATION);
  x.insert(x.end(), w.prev, w.prev + N);
  x.insert(x.end(),
           {double(w.spawned), w.gx, w.gy, double(a.t), double(a.mask)});
  x.insert(x.end(), w.d->xmat, w.d->xmat + 9 * w.m->nbody);
  return x;
}
template <class Agent>
string run(int seed, int arm, int test, int gain, int injury, const double *g,
           const double *x, const double *goals, const F *z, bool nofork) {
  ostringstream out;
  out << setprecision(17);
  using L = Life<Agent>;
  L a(g, arm, x, goals, z);
  vector<double> all, act;

  auto block = [&](L &l, string tag, bool damaged) {
    bool pure = tag != "live";
    int t = l.t;
    Stats s;
    l.w.sublow = 1;
    Agent before = l.b;
    for (int i = 0; i < 1500; i++)
      l.tick(pure, i, s, !pure && damaged ? &all : nullptr,
             !pure && damaged ? &act : nullptr);
    if (pure) {
      auto &b = l.b;
      if constexpr(is_same_v<Agent,Bout>) b.check(before); else {
      assert(before.slow==b.slow && before.peak==b.peak &&
             !memcmp(before.anchor,b.anchor,sizeof b.anchor));
      assert(!memcmp(&before.latent, &b.latent, sizeof(Latent)) &&
             before.mean == b.mean);
      assert(!memcmp(before.cell, b.cell, sizeof b.cell) &&
             !memcmp(before.ou, b.ou, sizeof b.ou) &&
             !memcmp(before.elig, b.elig, sizeof b.elig));}
    }
    auto u = weights(before);
    double norm = 0;
    for (auto f : u)
      norm += abs(f);
    out << names[test] << ',' << seed << ',' << arms[arm] << ',' << gain << ','
        << l.mask << ',' << t / 50 << ',' << tag << ',' << s.sum << ','
        << s.caps << ',' << s.low << ',' << l.w.sublow << ',' << s.active << ','
        << s.writes << ',' << s.diff << ',' << s.silent << ',' << s.last << ','
        << s.torque << ',' << s.checks << ',' << norm << ','
        << abs(l.w.d->time - .02 * l.t) << ',' << s.first << ',' << s.fall << ',' << s.sat << ',' << s.sigma << ',' << l.b.slow << ',' << l.b.peak;
    if constexpr(is_same_v<Agent,Bout>)out<<','<<l.b.s.pairs<<','<<l.b.s.captures<<','<<l.b.s.returns<<','<<l.b.s.stops;
    else out<<",0,0,0,0";
    out<<'\n';
  };
  auto probe = [&](bool zero) {
    if (nofork)
      return;
    auto start = state(a);
    Agent before = a.b;
    for (int m = 0; m <= int(zero); m++) {
      L c(a);
      assert(state(c) == start && c.w.d != a.w.d && c.w.m != a.w.m &&
             c.noise == a.noise && c.wx == a.wx && c.w.goals == a.w.goals);
      assert(!memcmp(&c.b, &a.b, sizeof(Agent)));
      if (m)
        if constexpr(is_same_v<Agent,Bout>)c.b.clear();else for (int i = 0; i < N * J; i++)
          c.b.cell[i / J][i % J].w = 0;
      block(c, m == 0 ? "P" : "Z", true);
      assert(state(a) == start && !memcmp(&before, &a.b, sizeof(Agent)));
    }
  };

  for (int t = 0; t < 330; t += 30) {
    bool damage = t >= 60 && (t < 300 || test == Crawler);
    a.set(damage ? injury : 0, damage ? gain : 0);
    if (t == 270)
      probe(true);
    if ((test == Front || test == Rear) &&
        (t == 90 || t == 120 || t == 150 || t == 210))
      probe(false);
    block(a, "live", damage);
  }
  auto latency = [](vector<double> &v) {
    sort(v.begin(), v.end());
    return v.empty() ? 0. : v[size_t(.99 * v.size())];
  };
  out << "@," << names[test] << ',' << seed << ',' << arms[arm] << ',' << gain
      << ',' << all.size() << ',' << act.size() << ',' << latency(all) << ','
      << latency(act) << '\n';
  return out.str();
}

extern "C" int FN(batch)(const char *path, int first, int n, int test, int arm,
                         const double *genes, const double *wx,
                         const double *goals, const F *z) {
  assert(orig->opt.timestep == .005 && orig->nu == N);
  assert((first == 3201 && (n == 1 || n == 24)) || (first == 3001 && n == 8));
  assert((N == 6) == (test == Crawler));
  int threads = 0, T = 16500;
  vector<string> rows(n);
#pragma omp parallel num_threads(28)
  {
#pragma omp single
    threads = omp_get_num_threads();
#pragma omp for schedule(dynamic)
    for (int i = 0; i < n; i++) {
      int mix[] = {10, 2, 40, 32, 10, 8, 40, 32};
      int injury = test == Gain      ? 0
                   : test == Crawler ? mix[i % 8]
                   : test == Rear    ? 160
                                     : 10;
      auto f = arm>=5?run<Bout>:run<Brain>;
      rows[i] =
          f(first + i, arm, test, test == Gain ? 2 : 0, injury, genes,
            wx + i * T * (D + 3), goals + i * 4096, z + i * T * N * J, false);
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
extern "C" int FN(train)(int mode,int pop, int ns, const int *masks, const double *g,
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
      Life<Bout> a(g + (i / ns) * BOUT_P, mode, wx + k * 16500 * (D + 3),
                   goals + k * 4096, z + k * 16500 * N * J);
      Stats stats[11];
      for (int l = 0; l < 11; l++) {
        bool damaged = l >= 2 && (l < 10 || N == 6);
        a.set(damaged ? mask : 0, damaged && mask == 0 ? 2 : 0);
        for (int t = 0; t < 1500; t++)
          a.tick(l == 9, t, stats[l], nullptr, nullptr);
      }
      p[0] = stats[0].sum / 1.5;
      p[1] = stats[0].active;
      p[2] = stats[1].active;
      p[3] = stats[8].sum / 1.5;
      p[4] = stats[9].sum / 1.5;
      p[5] = stats[9].caps;
      p[6] = 1;
      p[7] = N == 6 ? 0 : stats[10].last;
      p[8] = 0;
      p[9] = 0;
      p[10] = 0;
      p[11] = stats[9].active;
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


