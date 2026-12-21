#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mujoco/mujoco.h>
#include <omp.h>
#include <vector>
using namespace std;
double now() {
  return chrono::duration<double>(
             chrono::steady_clock::now().time_since_epoch())
      .count();
}
#include "core.hpp"
struct World {
  double sublow=1;
  mjModel *m;
  mjData *d;
  const double *goals;
  int spawned = 0;
  double gx, gy;
  F prev[N]{};
  World(mjModel *model, const double *gs)
      : m(model), d(mj_makeData(m)), goals(gs) {
    mj_setConst(m, d);
    mj_resetData(m, d);
    mj_forward(m, d);
    spawn();
  }
  World(const World &o) : m(mj_copyModel(nullptr,o.m)), d(mj_makeData(m)), goals(o.goals),
     spawned(o.spawned),gx(o.gx),gy(o.gy) {
      mj_copyData(d,m,o.d);
      copy_n(o.prev,N,prev);
  }
  ~World() { mj_deleteData(d); }
  void spawn() {
    if(spawned>=2048) abort();
    gx = d->qpos[0] + goals[2 * spawned];
    gy = d->qpos[1] + goals[2 * spawned + 1];
    spawned++;
  }
  double dist() { return hypot(gx - d->qpos[0], gy - d->qpos[1]); }
  void obs(F *x, const double *noise) {
    auto R = d->xmat + 9;
    auto v = d->qvel;
    for (int i = 0; i < N; i++) {
      x[i] = d->qpos[7 + i];
      x[N + i] = .05 * v[6 + i];
      x[2 * N + i] = prev[i];
    }
    auto y = x + 3 * N;
    y[0] = R[8];
    for (int i = 0; i < 3; i++) {
      y[1 + i] = -R[6 + i];
      y[4 + i] = .2 * v[3 + i];
      y[7 + i] = R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2];
    }
    double ang = atan2(gy - d->qpos[1], gx - d->qpos[0]) - atan2(R[3], R[0]);
    y[10] = d->qpos[2];
    y[11] = cos(ang);
    y[12] = sin(ang);
    y[13] = min(2., dist());
    for (int i = 0; i < D; i++)
      x[i] += F(noise[i]);
  }
  double step(const F *u, int mask, const double *force, bool &cap,
              double &torque) {
    double old = dist();
    for (int i = 0; i < N; i++) {
      d->ctrl[i] = prev[i] * .68f;
      m->actuator_gear[6 * i] = ((mask >> i) & 1) ? 0 : 1;
      m->dof_damping[6 + i] = ((mask >> i) & 1) ? 10 : .36;
      prev[i] = u[i];
    }
    copy_n(force, 3, d->xfrc_applied + 6);
    for (int k = 0; k < 4; k++) {
      mj_step(m, d);
      sublow = min(sublow, d->xmat[17]);
      for (int i = 0; i < N; i++)
        if ((mask >> i) & 1) {assert(d->qfrc_actuator[6+i]==0.); torque = max(torque, abs(d->qfrc_actuator[6 + i]));}
    }
    double l = dist();
    cap = l < .22;
    if (cap)
      spawn();
    return (old - l) * 50;
  }
};
Net net;
mjModel *orig;
extern "C" int FN(init)(const char *MODEL_PATH,const char *NET_PATH) {
  char err[1024];
  orig = mj_loadXML(MODEL_PATH, nullptr, err, 1024);
  FILE *f = fopen(NET_PATH, "rb");
  if (!f)
    return 1;
  int ok = fread(&net, sizeof(net), 1, f) && fgetc(f)==EOF;
  fclose(f);
  return !ok || !orig || orig->nu != N || mj_version() != 4002000 ||
         orig->opt.cone != mjCONE_ELLIPTIC;
}

