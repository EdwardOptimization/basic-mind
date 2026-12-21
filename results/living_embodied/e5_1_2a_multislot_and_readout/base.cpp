#if MOTOR_COUNT == 8
#define MODEL_PATH "../e3_scale500k_multimorph/raw/quad.xml"
#define NET_PATH "../e3_scale500k_multimorph/raw/net.bin"
#else
#define MODEL_PATH "../e3_scale500k_multimorph/raw/crawler.xml"
#define NET_PATH "../e3_scale500k_multimorph/raw/crawler.bin"
#endif
#include "world.hpp"
#include <cassert>
extern "C" void measure(int test, const double *g, const double *wx,
                        const double *goals, F *out) {
#pragma omp parallel for num_threads(28)
  for (int s = 0; s < 8; s++) {
    auto m = mj_copyModel(nullptr, orig);
    World w(m, goals + s * 4096);
    Sensor sense;
    F gene[52];
    copy_n(g, 52, gene);
    for (int t = 0; t < 16500; t++) {
      bool damage = t >= 3000 && t < 15000;
      for (int i = 0; i < N; i++) {
        double kp = (damage && test == 3 && (i & 1)) ? 4.8 : 16;
        m->actuator_gainprm[mjNGAIN * i] = kp;
        m->actuator_biasprm[mjNBIAS * i + 1] = -kp;
      }
      int ix = s * 16500 + t;
      auto p = wx + ix * (D + 3);
      F x[D], h[H], y[N];
      w.obs(x, p);
      sense.step(x, net, gene);
      copy_n(sense.scores, D, out + ix * D);
      net.actor(x, h, y);
      for (auto &v : y)
        v = tanhf(v);
      net.predict(x, y, sense.ex);
      bool hit;
      double tau = 0;
      w.step(y,
             damage ? (test == 1   ? 10
                       : test == 2 ? 160
                                   : 0)
                    : 0,
             p + D, hit, tau);
    }
    mj_deleteModel(m);
  }
}
