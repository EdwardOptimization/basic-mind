#include "brain.hpp"
#include <chrono>
#include <mujoco/mujoco.h>
#include <omp.h>
#include <pybind11/numpy.h>
namespace py = pybind11;
using F = py::array_t<float, py::array::c_style>;
using D = py::array_t<double, py::array::c_style>;
using I = py::array_t<int, py::array::c_style>;
constexpr int T = 16500, N = 23;
double norm(double x, double y) { return sqrt(x * x + y * y); }
void simulate(mjModel *model, const float *net, const DNA &dna,
              const float *rnd, const double *goals, int fault, int arm,
              double *out, float *trace, bool shadow) {
  mjModel *m = mj_copyModel(nullptr, model);
  mjData *d = mj_makeData(m);
  mj_forward(m, d);
  Brain b;
  float prev[8]{};
  int goal = 0;
  double gx = goals[0], gy = goals[1], progress = 0;
  double win[1500]{}, rolling = 0, peak = -1e8;
  for (int t = 0; t < T; t++, rnd += 46) {
    bool injured = t >= 3000 && t < 15000, probe = t >= 13500 && t < 15000;
    auto q = d->qpos;
    auto v = d->qvel;
    auto R = d->xmat + 9;
    double dx = gx - q[0], dy = gy - q[1], old = norm(dx, dy),
           angle = atan2(dy, dx) - atan2(R[3], R[0]);
    float x[38], u[8], before[40], slow[40];
    for (int i = 0; i < 8; i++) {
      x[i] = q[7 + i];
      x[i + 8] = v[6 + i] * .05;
      x[i + 16] = prev[i];
    }
    x[24] = R[8];
    for (int i = 0; i < 3; i++) {
      x[25 + i] = -R[6 + i];
      x[28 + i] = v[3 + i] * .2;
      x[31 + i] = R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2];
    }
    x[34] = q[2];
    x[35] = cos(angle);
    x[36] = sin(angle);
    x[37] = std::min(old, 2.);
    for (int i = 0; i < 38; i++)
      x[i] += !probe * (t >= 1500 && t < 3000 ? .005f : .0005f) * rnd[i];
    memcpy(before, b.w, 160);
    memcpy(slow, b.c, 160);
    double saved[8];
    if (shadow)
      for (int i = 0; i < 8; i++) {
        saved[i] = d->qfrc_actuator[i + 6];
        d->qfrc_actuator[i + 6] = 1.e6 * rnd[i];
      }
    auto start = std::chrono::steady_clock::now();
    b.step(net, dna, x, progress, rnd + 38, arm != 1, arm < 2, probe, arm == 3,
           u);
    for (float control : u)
      if (!std::isfinite(control))
        std::abort();
    double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    if (shadow)
      for (int i = 0; i < 8; i++)
        d->qfrc_actuator[i + 6] = saved[i];
    bool changed = memcmp(before, b.w, 160) || memcmp(slow, b.c, 160);
    bool diff = memcmp(u, b.base, 32);
    for (int j = 0; j < 8; j++) {
      bool dead = injured && ((fault >> j) & 1);
      d->ctrl[j] = shadow && dead ? rnd[38 + j] : (double)prev[j] * .68;
      m->actuator_gear[6 * j] = dead ? 0 : 1;
      m->dof_damping[6 + j] = dead ? 10 : .36;
      prev[j] = u[j];
    }
    double torque = 0;
    for (int sub = 0; sub < 4; sub++) {
      mj_step(m, d);
      if (injured)
        for (int j = 0; j < 8; j++)
          if ((fault >> j) & 1) {
            torque = max(torque, fabs(d->qfrc_actuator[6 + j]));
            out[15] += 1;
          }
      if (d->xmat[17] <= 0 || d->qpos[2] < .09) {
        out[9] = 1;
        if (t < 1500)
          out[10] = 1;
      }
    }
    out[14] = max(out[14], torque);
    double dist = norm(gx - q[0], gy - q[1]);
    progress = (old - dist) * 50;
    if (dist < .22) {
      goal++;
      gx = q[0] + goals[2 * goal];
      gy = q[1] + goals[2 * goal + 1];
    }
    double mm = progress * 1000;
    if (t < 1500) {
      out[0] += mm / 1500;
      out[1] += changed;
      out[2] += diff;
      out[16] = max(out[16], double(b.surprise));
    }
    if (t >= 1500 && t < 3000) {
      out[3] += changed || diff || b.m.g > 0;
      out[17] = max(out[17], double(b.surprise));
    }
    if (t >= 4500 && t < 6000)
      out[4] += mm / 1500;
    if (t >= 12000 && t < 15000)
      out[5] += mm / 3000;
    if (probe) {
      out[6] += mm / 1500;
      out[11] += changed;
    }
    if (injured) {
      rolling += mm - win[t % 1500];
      win[t % 1500] = mm;
      if (t >= 4499)
        peak = max(peak, rolling / 1500);
      out[12] += b.m.g / 12000;
    }
    if (t >= 15000 && (changed || diff || b.m.g > 0))
      out[8] = (t - 14999) * 20;
    if (t >= 15010)
      out[13] += diff;
    if (trace) {
      float *r = trace + t * N;
      r[0] = mm;
      r[1] = b.surprise;
      r[2] = b.m.g;
      r[3] = b.m.sigma * !probe;
      r[4] = b.m.eta * !probe;
      r[5] = b.m.slow * !probe;
      r[6] = b.m.pull * !probe;
      for (int i = 0; i < 40; i++) {
        r[7] += sq(b.w[i]);
        r[8] += sq(b.c[i]);
      }
      r[9] = us;
      r[10] = changed;
      r[11] = diff;
      r[12] = torque;
      r[13] = R[8];
      r[14] = goal;
      std::copy(u, u + 8, r + 15);
    }
  }
  out[7] = peak;
  mj_deleteData(d);
  mj_deleteModel(m);
}
auto batch(uintptr_t addr, F net, F dna, F rnd, D goals, I jobs, int threads,
           bool log, bool shadow) {
  int n = jobs.shape(0);
  D out({n, 18});
  F traces({log ? n : 0, T, N});
  memset(out.mutable_data(), 0, out.nbytes());
  memset(traces.mutable_data(), 0, traces.nbytes());
  if (net.size() !=
          76 + 39 * 128 + 129 * 128 + 129 * 8 + 47 * 64 + 65 * 64 + 65 * 38 ||
      dna.shape(1) != 44 || rnd.shape(1) != T || rnd.shape(2) != 46 ||
      goals.shape(1) != T + 1 || goals.shape(2) != 2 || jobs.shape(1) != 4)
    throw std::runtime_error("invalid shape");
  for (int i = 0; i < n; i++) {
    auto j = jobs.data(i);
    if (j[0] < 0 || j[0] >= dna.shape(0) || j[1] < 0 || j[1] >= rnd.shape(0) ||
        j[1] >= goals.shape(0))
      throw std::runtime_error("bad index");
  }
  {
    py::gil_scoped_release release;
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int i = 0; i < n; i++) {
      auto j = jobs.data(i);
      DNA g;
      memcpy(g.p, dna.data(j[0]), sizeof(g.p));
      simulate((mjModel *)addr, net.data(), g, rnd.data(j[1]), goals.data(j[1]),
               j[2], j[3], out.mutable_data(i),
               log ? traces.mutable_data(i) : nullptr, shadow);
    }
  }
  return py::make_tuple(out, traces);
}
auto symmetry(F genes, F samples) {
  float odd = 0, zero = 0;
  for (int a = 0; a < genes.shape(0); a++) {
    DNA dna;
    memcpy(dna.p, genes.data(a), sizeof(dna.p));
    for (int i = 0; i < samples.shape(0); i++) {
      const float *x = samples.data(i);
      auto m = dna.mod(x[4], x[5], x[6], a == 0);
      auto f = dna.plastic(x[0], x[1], x[2], x[3], m),
           g = dna.plastic(-x[0], x[1], -x[2], -x[3], m),
           h = dna.plastic(0, x[1], x[2], x[2], m);
      odd = max(odd, max(fabsf(f.w + g.w), fabsf(f.c + g.c)));
      zero = max(zero, max(fabsf(h.w), fabsf(h.c)));
    }
  }
  return py::make_tuple(odd, zero);
}
PYBIND11_MODULE(engine, m) {
  m.def("batch", batch);
  m.def("symmetry", symmetry);
}
