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
  int unchanged=0; double silent_max=0;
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
    memcpy(shadow,b.slot,sizeof shadow);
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
    for(int j=0;j<4;j++) {
      if(pure || j!=b.id || (!awake && arm)){
        assert(!memcmp(&shadow[j],&b.slot[j],sizeof(Bank)));
        s.unchanged++;
      }
      if(arm==3)assert(!memcmp(shadow[j].cell,b.slot[j].cell,sizeof(shadow[j].cell)));
    }
    if(!awake)for(int j=0;j<N;j++)s.silent_max=max(s.silent_max,abs(double(u[j])-base[j]));
    assert(!s.torque && (awake || !different));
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
           const double *x, const double *goals, const F *z, int kdown) {
  ostringstream out;
  out << setprecision(17);
  Life a(g, arm, x, goals, z);
  a.b.kdown=kdown;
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
        << s.counts[2] << ',' << s.counts[3] << ',' << l.w.d->xmat[17] << ',' << s.unchanged << ',' << s.silent_max << '\n';
  };
  auto probe = [&](bool zero, bool swap) {
    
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
  unique_ptr<Life> held;
  auto swap_w = [&](Life &target, const Life &source, string tag){
    Life c(target);
    assert(state(c)==state(target) && !memcmp(&target.b,&c.b,sizeof(Brain)));
    for(int j=0;j<4;j++) for(int i=0;i<N;i++) for(int k=0;k<J;k++)
      c.b.slot[j].cell[i][k].w=source.b.slot[j].cell[i][k].w;
    block(c,tag,true);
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
    if(seed>=5101 && (test==Front || test==Rear) && t==210 && (arm==2 || arm==0)){
      auto start=state(a);
      Brain before=a.b;
      held=make_unique<Life>(a);
      Life &h=*held;
      assert(state(h)==start && !memcmp(&before,&h.b,sizeof(Brain)) &&
             h.noise==a.noise && h.wx==a.wx && h.w.goals==a.w.goals &&
             h.w.m!=a.w.m && h.w.d!=a.w.d);
      block(h,"hold",true); block(h,"hold",true);
      assert(h.t==13500);
      Life p(h);
      assert(state(p)==state(h) && !memcmp(&h.b,&p.b,sizeof(Brain)));
      block(p,"P_hold",true);
      assert(state(a)==start && !memcmp(&before,&a.b,sizeof(Brain)));
    }
    if(t==270 && held) {
      auto start=state(a); Brain before=a.b;
      assert(a.t==held->t);
      swap_w(a,*held,"Cont_w150");
      swap_w(*held,a,"Hold_w210");
      assert(state(a)==start && !memcmp(&before,&a.b,sizeof(Brain)));
    }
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
                     int kdown, int transfer_mask, const double *genes, const double *wx,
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
                   : test == Crawler ? mix[(first+s-(first>=5101 ? 5101 : 3001)) % 8]
                   : test == Rear    ? 160
                                     : 10;
      rows[s] = run(first + s, arm, test, test == Gain ? 2 : 0, injury, genes,
                    wx + s * T * (D + 3), goals + s * 4096, z + s * T * N * J,
                    kdown);
    }
  }
  auto fp = fopen(path, "w");
  assert(fp);
  for (auto &r : rows)
    fputs(r.c_str(), fp);
  fclose(fp);
  return threads;
}
