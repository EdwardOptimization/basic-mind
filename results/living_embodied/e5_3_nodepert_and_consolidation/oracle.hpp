#include "paths.hpp"
#define init FN(init)
#include "oracle_world.hpp"
#undef init
static_assert(sizeof(mjtNum) == 8 && sizeof(F) == 4 && P == 52);
enum Test { Front, Rear, Gain, Crawler };
const char *names[] = {"front", "rear", "gain", "crawler"};
const char *arms[] = {"E3", "2B", "Explore-Frozen", "Frozen-Base"};
struct Stats {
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
      : w(mj_copyModel(nullptr, orig), goals), b(g), arm(a), wx(x), noise(z) {}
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
      b.update(v, arm < 2);
    dt = (dt + (now() - start)) * 1000;
    bool awake = b.gate > 0, different = memcmp(u, base, sizeof u) != 0;
    if (all)
      all->push_back(dt);
    if (act && awake)
      act->push_back(dt);
    if (awake) {
      s.last = 20 * (i + 1);
      if (s.first < 0)
        s.first = 20 * i;
    }
    if (w.d->xmat[17] <= 0 && s.fall < 0)
      s.fall = 20 * (i + 1);
    s.active += awake;
    s.writes += !pure && arm < 2 && awake;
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
using L=Life<Brain>;
L *base[8]{};
double low[8];
extern "C" void FN(prefix)(const double *g,const double *x,const double *goals,const F *z){
#pragma omp parallel for num_threads(28)
 for(int i=0;i<8;i++){
  delete base[i];
  L &a=*(base[i]=new L(g,2,x+i*16500*(D+3),goals+i*4096,z+i*16500*N*J));
  Stats s; a.b.prefix_only=true; a.set(0,0);
  for(int t=0;t<3000;t++) a.tick(false,t,s,nullptr,nullptr);
  assert(s.active==0 || s.low<=0);
  a.b.prefix_only=false; low[i]=s.low;
 }
}
extern "C" void FN(search)(int pop,int mask,int fixed,const F *w,double *out){
#pragma omp parallel for num_threads(28) schedule(dynamic)
 for(int k=0;k<pop*8;k++){
   int i=k%8;
   L a(*base[i]); a.set(mask,0); a.b.fixed=fixed;
   for(int j=0;j<N*J;j++)a.b.cell[j/J][j%J].w=w[k/8*N*J+j];
   Stats s;
   for(int t=0;t<1500;t++)a.tick(true,t,s,nullptr,nullptr);
   auto p=out+6*k;
   p[0]=s.sum/1.5;p[1]=s.caps;p[2]=low[i];p[3]=s.low;p[4]=s.torque;p[5]=s.active;
   assert(s.torque==0);
 }
}
