struct World {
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
  ~World() { mj_deleteData(d); }
  void spawn() {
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
};
