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
extern "C" double bench() {
  char err[1024];
  auto base = mj_loadXML(MODEL_PATH, nullptr, err, 1024);
  if (!base || mj_version() != 4002000 || base->opt.cone != mjCONE_ELLIPTIC)
    return -1;
  const int B = 60, T = 4000;
  double start = now();
  int bad = 0;
#pragma omp parallel for num_threads(24) reduction(+ : bad)
  for (int b = 0; b < B; b++) {
    auto d = mj_makeData(base);
    for (int t = 0; t < T; t++) {
      for (int j = 0; j < 8; j++)
        d->ctrl[j] = .4 * sin(t * .1 + b + j);
      mj_step(base, d);
      bad += !isfinite(d->qpos[2]);
    }
    mj_deleteData(d);
  }
  double dt = now() - start;
  mj_deleteModel(base);
  return bad ? -1 : B * T / dt;
}
#include "core.hpp"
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
      for (int i = 0; i < N; i++)
        if ((mask >> i) & 1)
          torque = max(torque, abs(d->qfrc_actuator[6 + i]));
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
extern "C" int init() {
  char err[1024];
  orig = mj_loadXML(MODEL_PATH, nullptr, err, 1024);
  FILE *f = fopen(NET_PATH, "rb");
  if (!f)
    return 1;
  int ok = fread(&net, sizeof(net), 1, f);
  fclose(f);
  return !ok || !orig || orig->nu != N || mj_version() != 4002000 ||
         orig->opt.cone != mjCONE_ELLIPTIC;
}

// A silent trajectory is identical for every genome until its first positive
// gate. Cache only the exogenous prefix features, never a learning experience.
extern "C" void prefixes(int S, int T, const double *wx, const double *goals, F *out) {
#pragma omp parallel for num_threads(24)
  for(int b=0;b<S;b++){
    auto m=mj_copyModel(nullptr,orig);
    {
      World w(m,goals+4096*b);
      F ex[D]{};
      for(int t=0;t<3000;t++){
        auto p=wx+(b*T+t)*(D+3);
        auto a=out+(b*3000+t)*(2*D+1);
        F h[H],y[N],u[N];
        w.obs(a,p);
        copy_n(ex,D,a+D);
        net.actor(a,h,y);
        for(int j=0;j<N;j++)u[j]=tanhf(y[j]);
        net.predict(a,u,ex);
        bool hit; double tau=0;
        a[2*D]=w.step(u,0,p+D,hit,tau);
      }
    }
    mj_deleteModel(m);
  }
}
extern "C" void margins(int B,int S,const F *data,const double *gene,double *out) {
#pragma omp parallel for num_threads(24) schedule(static)
  for(int b=0;b<B*S;b++){
    Brain brain(gene+(b/S)*P);
    auto a=data+(b%S)*3000*(2*D+1);
    auto r=out+4*b;
    r[0]=r[1]=-1e10;
    r[2]=r[3]=0;
    for(int t=0;t<3000;t++,a+=2*D+1){
      copy_n(a+D,D,brain.sense.ex);
      brain.sense.step(a,net,brain.g);
      auto &g=brain.g;
      F surprise=soft(.15f*(brain.sense.level+brain.sense.second*g[3]));
      F z=g[4]*surprise+g[5]+g[6]*soft(4*brain.mean);
      r[t>=1500]=max(r[t>=1500],double(z));
      r[2+(t>=1500)]+=z>0;
      brain.update(a[2*D],false);
    }
  }
}
extern "C" int workers(){
  int n=0;
#pragma omp parallel num_threads(24)
  {
#pragma omp single
    n=omp_get_num_threads();
  }
  return n;
}
extern "C" void batch(int B, int S, int T, int A, int E, const double *wx,
                      const double *goals, const F *noise, const double *cfg,
                      const double *dna, int mode, double *out, double *trace) {
#pragma omp parallel for num_threads(24) schedule(dynamic)
  for (int b = 0; b < B * S; b++) {
    const int s = b % S;
    auto c = cfg + s * 3;
    auto m = mj_copyModel(nullptr, orig);
    for (int i = 1; i < m->nbody; i++) {
      m->body_mass[i] *= c[1];
      for (int k = 0; k < 3; k++)
        m->body_inertia[i * 3 + k] *= c[1];
    }
    for (int i = 0; i < m->ngeom; i++)
      m->geom_friction[i * 3] *= c[2];
    {
      World w(m, goals + 4096 * s);
      Brain brain(dna + (b / S) * P);
      auto r = out + b * 22;
      fill_n(r, 22, 0.);
      r[12] = 1;
      vector<double> latency;
      for (int t = 0; t < T; t++) {
        auto p = wx + (s * T + t) * (D + 3);
        F x[D], u[N], base[N];
        w.obs(x, p);
        bool damaged = t >= 3000 && t < E, pure = damaged && t >= A,
             learn = !pure && mode == 0;
        double start = trace ? now() : 0;
        if (mode == 2) {
          F h[H], y[N];
          net.actor(x, h, y);
          for (int i = 0; i < N; i++)
            u[i] = base[i] = tanhf(y[i]);
        } else
          brain.action(net, x, noise + (s * T + t) * N * J, pure, u, base);
        double dt = trace ? now() - start : 0;
        bool hit;
        double v = w.step(u, (damaged || (N==6 && t>=3000)) ? int(c[0]) : 0, p + D, hit, r[11]);
        start = trace ? now() : 0;
        if (!pure)
          brain.update(v, learn);
        if (trace) {
          dt += now() - start;
          if (damaged && !pure && brain.gate > 0)
            latency.push_back(dt * 1e3);
          auto z = trace + (b * T + t) * (2 * N + 16);
          z[0] = v;
          z[1] = hit;
          z[2] = w.d->xmat[17];
          z[3] = brain.gate;
          z[4] = brain.sigma;
          z[5] = brain.rho;
          z[6] = brain.sense.level;
          z[7] = brain.mean;
          z[8] = dt * 1e3;
          z[9] = w.d->qpos[0];
          z[10] = w.d->qpos[1];
          z[11] = w.d->qpos[2];
          z[12] = z[13] = z[14] = 0;
          z[15] = learn && brain.gate > 0;
          for (auto &row : brain.cell)
            for (auto a : row) {
              z[12] += abs(a.w);
              z[13] += abs(a.s);
              z[14] += abs(a.t);
            }
          copy_n(u, N, z + 16);
          copy_n(base, N, z + 16 + N);
        }
        bool awake = brain.gate > 0;
        bool diff = memcmp(u, base, sizeof(u)) != 0;
        r[20] += !awake && diff;
        if (t < 3000) r[21] += w.d->xmat[17] <= 0;
        if (t < 1500) {
          r[0] += v;
          r[1] += awake;
          r[2] += diff;
          r[12] = min(r[12], w.d->xmat[17]);
        } else if (t < 3000)
          r[3] += awake;
        else if (t >= E) {
          if (awake)
            r[4] = (t - E + 1) * 20;
          r[5] += !awake && diff;
        }
        if (pure) {
          r[6] += v;
          r[7] += hit;
          r[16] += awake;
        }
        if (t >= E - 3000 && t < E)
          r[8] += v;
        if (t >= 4500 && t < 6000)
          r[9] += v;
        if (w.d->xmat[17] <= 0)
          r[10] = 1;
        if (damaged) {
          r[13] += hit;
          r[14] += awake;
          r[17] += v;
        }
        if (!isfinite(v) || !isfinite(brain.gate))
          r[18] = 1;
      }
      r[0] *= 1000. / 1500;
      r[6] *= 1000. / (E - A);
      r[8] *= 1000. / 3000;
      r[9] *= 1000. / 1500;
      r[17] *= 1000. / (E - 3000);
      if (!latency.empty()) {
        auto it = latency.begin() + size_t(.99 * latency.size());
        nth_element(latency.begin(), it, latency.end());
        r[15] = *it;
      }
      r[19] = abs(w.d->time - .02 * T);
    }
    mj_deleteModel(m);
  }
}
extern "C" void odd(int n, const double *g, const F *in, F *out) {
  Brain brain(g);
  for (int i = 0; i < n; i++, in += 5, out += 3) {
    Cell a = delta({in[0], in[1], in[2]}, in[3], in[4], brain.g);
    out[0] = a.w;
    out[1] = a.s;
    out[2] = a.t;
  }
}
extern "C" void stimulus(const double *wx,const double *goals,const F *noise,const double *gene,F *out){
 auto m=mj_copyModel(nullptr,orig);
 {
 World w(m,goals);
 Brain b(gene);
 for(int t=0;t<16500;++t,out+=D+1){
   F u[N],base[N]; bool hit; double tau=0;
   bool pure=t>=13500 && t<15000;
   w.obs(out,wx+(D+3)*t);
   b.action(net,out,noise+t*N*J,pure,u,base);
   out[D]=w.step(u,t>=3000&&(N==6||t<15000)?10:0,wx+(D+3)*t+D,hit,tau);
   if(!pure)b.update(out[D],true);
 }
 }
 mj_deleteModel(m);
}
extern "C" void production_reference(const Net *net,const double *dna,const F *in,const F *noise,F *out){
 Brain b(dna);
 for(int t=0;t<16500;t++,in+=D+1,noise+=N*J,out+=N+1+3*N*J){
   F base[N]; bool pure=t>=13500 && t<15000;
   b.action(*net,in,noise,pure,out,base);
   if(!pure)b.update(in[D],true);
   out[N]=b.gate;
   for(int i=0;i<N*J;i++){
    auto c=b.cell[i/J][i%J];out[N+1+3*i]=c.w;out[N+2+3*i]=c.s;out[N+3+3*i]=c.t;
   }
 }
}
