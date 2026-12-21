#include "world.hpp"
#include "infant.hpp"
#include <openssl/sha.h>
using namespace infant;
static_assert(mjVERSION_HEADER == 4002000);
#ifdef NDEBUG
#error assertions required
#endif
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
    assert(models[i]->opt.timestep == .005 && models[i]->nu == (i ? 6 : 8));
  }
  assert(mj_version() == mjVERSION_HEADER);
  return mj_version();
}
constexpr int C = 24;
extern "C" void evaluate(int count, const int *jobs, const double *stream,
                         const double *goals, const float *dna, int secs,
                         double *rows, unsigned char *sha, double *times) {
  assert(omp_get_max_threads()==32);
  assert(secs == 180 || secs == 330);
#pragma omp parallel for schedule(dynamic, 1)
  for (int l = 0; l < count; l++) {
    auto job = jobs + 4 * l;
    int field = job[0], idx = job[1], arm = job[2], body = field == 3;
    assert(field >= 0 && field < 4 && arm == 2);
    World w(mj_copyModel(nullptr, models[body]), goals + 4096 * idx);
    int n = w.N;
    Brain c(n, dna + (arm==2?66:60) * job[3],arm), snap = c;
    for (auto &a : c.a)
      for (auto &s : a.syn)
        assert(s.w == 0 && s.s1 == 0 && s.s2 == 0 && s.e == 0 && s.lag == 0);
    const int masks[] = {10, 160, 0, 40};
    int read = secs == 180 ? 150 : 270;
    double torque = 0;
    vector<double> ms;
    SHA256_CTX hash;
    if (sha) {
      SHA256_Init(&hash);
      ms.reserve(secs * 50);
    }
    for (int sec = 0; sec < secs; sec++) {
      bool injured = sec >= 60 && sec < read + 30;
      int mask = injured ? masks[field] : 0;
      for (int i = 0; i < n; i++) {
        double kp = (field == 2 && injured && (i & 1)) ? 16 * .30 : 16;
        w.m->actuator_gainprm[mjNGAIN * i] = kp;
        w.m->actuator_biasprm[mjNBIAS * i + 1] = -kp;
      }
      auto r = rows + (l * secs + sec) * C;
      r[2] = w.sublow = 1;
      for (int t = 50 * sec; t < 50 * (sec + 1); t++) {
        float x[64], u[32];
        double act[32];
        auto noise = stream + (idx * 16500 + t) * 49;
        w.obs(x, noise);
        bool adapt = t < read * 50 - 1 || t >= (read + 30) * 50,
             plastic = adapt;
        if (t == read * 50 - 1)
          snap = c;
        double st = sha ? now() : 0;
        c.tick(x, noise + 41, act, adapt, plastic);
        double gate_sum=0;
        int active=0;
        for(const auto &ch:c.a) for(const auto &syn:ch.syn){
          gate_sum+=syn.m;
          active+=syn.m>0.;
        }
        r[9]+=gate_sum;
        r[10]+=active;
        r[11]=active;
        if (sha)
          ms.push_back((now() - st) * 1000);
        if (!adapt)
          assert(!memcmp(snap.a.data(), c.a.data(), n * sizeof(Channel)) &&
                 !memcmp(snap.shared,c.shared,sizeof c.shared) &&
                 !memcmp(snap.center, c.center, sizeof c.center) &&
                 !memcmp(snap.beta, c.beta, sizeof c.beta) &&
                 snap.baseline == c.baseline && snap.smooth == c.smooth);
        for (int i = 0; i < n; i++) {
          assert(isfinite(act[i]));
          u[i] = act[i];
        }
        bool cap;
        double v = w.step(u, mask, noise + w.D, cap, torque),
               up = w.d->xmat[17];
        assert(isfinite(v) && isfinite(up) &&
               abs(w.d->time - .02 * (t + 1)) < 1e-6);
        r[0] += v;
        r[1] += cap;
        r[2] = min(r[2], up);
        r[3] = w.sublow;
        r[4] += 4 * __builtin_popcount(mask);
        r[5] += adapt;
        r[6] += plastic;
        r[7] += up / 50.;
        r[8] = torque;
      }
    }
  }
}
