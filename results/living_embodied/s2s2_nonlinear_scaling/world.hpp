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
#include <cassert>
#include <cstdint>
using F = double;
static_assert(sizeof(mjtNum) == 8);
struct World {
  double ax=0,ay=0;
  void field(const double *a){
    ax=a[0];ay=a[1];
    for(int j=0;j<N;j++){
      int body=m->jnt_bodyid[m->actuator_trnid[2*j]];
      while(m->body_parentid[body]>1)body=m->body_parentid[body];
      double side=m->body_pos[3*body+1];
      m->actuator_gear[6*j]=side*ay<0?.25:1.;
    }
  }
  double sublow = 1;
  int checks = 0, steps = 0;
  mjModel *m;
  mjData *d;
  const double *goals;
  int spawned = 0;
  double gx = 0, gy = 0;
  int N, D;
  vector<F> prev;
  World(mjModel *model, const double *gs)
      : m(model), d(mj_makeData(m)), goals(gs), N(m->nu), D(3 * N + 14),
        prev(N) {
    mj_setConst(m, d);
    mj_resetData(m, d);
    mj_forward(m, d);
    if (goals)
      spawn();
  }
  World(const World &o)
      : m(mj_copyModel(nullptr, o.m)), d(mj_makeData(m)), goals(o.goals),
        spawned(o.spawned), gx(o.gx), gy(o.gy), N(o.N), D(o.D), prev(o.prev) {
    mj_copyData(d, m, o.d);
  }
  ~World() {
    mj_deleteData(d);
    mj_deleteModel(m);
  }
  void spawn() {
    if (spawned >= 2048)
      abort();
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
      y[1 + i] = (9.81*R[6+i]-ax*R[i]-ay*R[3+i])/sqrt(9.81*9.81+ax*ax+ay*ay);
      y[4 + i] = .2 * v[3 + i];
      y[7 + i] = R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2];
    }

    y[10] = d->qpos[2];
    y[11] = y[12] = y[13] = 0;
    if (goals) {
      double ang = atan2(gy - d->qpos[1], gx - d->qpos[0]) - atan2(R[3], R[0]);
      y[10] = d->qpos[2];
      y[11] = cos(ang);
      y[12] = sin(ang);
      y[13] = min(2., dist());
    }
    for (int i = 0; i < D; i++)
      x[i] += F(noise[i]);
  }
  double step(const F *u, int mask, const double *force, bool &cap,
              double &torque) {
    double old = goals ? dist() : 0;
    for (int i = 0; i < N; i++) {
      d->ctrl[i] = prev[i] * .68;
      if((mask>>i)&1)m->actuator_gear[6*i]=0;
      m->dof_damping[6 + i] = ((mask >> i) & 1) ? 10 : .36;
      prev[i] = u[i];
    }
    for (int k = 0; k < 4; k++) {
      for(int b=1;b<m->nbody;b++)for(int j=0;j<3;j++)
        d->xfrc_applied[6*b+j]=m->body_mass[b]*force[j];
      mj_step(m, d);
      ++steps;
      assert(isfinite(d->xmat[17]) && isfinite(d->qpos[0]));
      sublow = min(sublow, d->xmat[17]);
      for (int i = 0; i < N; i++)
        if ((mask >> i) & 1) {
          ++checks;
          assert(d->qfrc_actuator[6 + i] == 0.);
          torque = max(torque, abs(d->qfrc_actuator[6 + i]));
        }
    }
    if (!goals) {
      cap = false;
      return 0;
    }
    double l = dist();
    cap = l < .22;
    if (cap)
      spawn();
    return (old - l) * 50;
  }
};
