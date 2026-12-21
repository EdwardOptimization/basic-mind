#include <array>
#include <cassert>
#include <cstdint>
#include <numeric>
using F = float;
#ifndef MOTOR_COUNT
#define MOTOR_COUNT 8
#endif
constexpr int N = MOTOR_COUNT, D = 3 * N + 14, H = 128, K = 16, J = WIDTH;
inline F bound(F x) { return clamp(x, 0.f, 1.f); }
inline F soft(F x) { return x / sqrtf(1 + x * x); }
template <int I, int O> struct Layer {
  F a[O][I], b[O];
  void run(const F *x, F *y, bool nl = true) const {
    for (int i = 0; i < O; i++) {
      F sum = 0;
#pragma omp simd reduction(+ : sum)
      for (int j = 0; j < I; j++)
        sum += x[j] * a[i][j];
      y[i] = nl ? tanhf(sum + b[i]) : sum + b[i];
    }
  }
};
struct Net {
  Layer<D, H> a;
  Layer<H, H> b;
  Layer<H, N> c;
  static constexpr int W = N==12 ? 128 : 64;
  Layer<D + N, W> p;
  Layer<W, W> q;
  Layer<W, D> r;
  F scale[D], err[D];
  void actor(const F *x, F *h, F *y) const {
    F g[H];
    a.run(x, g);
    b.run(g, h);
    c.run(h, y, false);
  }
  void predict(const F *x, const F *u, F *ex) const {
    F z[D + N], l[W], m[W];
    copy_n(x, D, z);
    copy_n(u, N, z + D);
    p.run(z, l);
    q.run(l, m);
    r.run(m, ex, false);
    for (int i = 0; i < D; i++)
      ex[i] = x[i] + ex[i] * scale[i];
  }
};
struct Latent {
  F mu[H]{}, v[3][H]{}, var[3]{}, count = 0;
  void encode(const F *h, F *z, bool frozen) {
    F t = frozen ? 0.f : 1.f / (++count), r[H];
    for (int i = 0; i < H; i++) {
      mu[i] += t * (h[i] - mu[i]);
      r[i] = h[i] - mu[i];
    }
    // Incremental covariance-free PCA with sequential deflation.
    for (int j = 0; j < 3; j++) {
      auto a = v[j];
      if (count == j + 2)
        copy_n(r, H, a);
      F n = 1e-12f, y = 0;
#pragma omp simd reduction(+ : n, y)
      for (int i = 0; i < H; i++) {
        n += a[i] * a[i];
        y += a[i] * r[i];
      }
      F inv = 1 / sqrtf(n);
      y *= inv;
      var[j] += t * (y * y - var[j]);
      z[j] = clamp(y / sqrtf(var[j] + .001f), -3.f, 3.f);
#pragma omp simd
      for (int i = 0; i < H; i++) {
        F d = r[i];
        r[i] -= a[i] * inv * y;
        a[i] += t * (y * d - a[i]);
      }
    }
  }
};
struct Sensor {
  F quick[D]{}, qlevel=0;
  F scores[D]{}, ex[D]{}, err[D]{}, mag[D]{}, response[N]{}, level = 0,
                                                             second = 0;
  bool valid = false;
  void step(const F *x, const Net &net, const F *g,bool directional) {
    if (!valid) {
      valid = true;
      return;
    }
    F h = 0, k = 0; qlevel=0;
    for (int j = 0; j < D; j++) {
      F a = abs(x[j]), b = abs(ex[j] - x[j]);
      mag[j] += g[0] * (a - mag[j]);
      err[j] += g[0] * (b - err[j]);
      if(directional) {
        quick[j]+=(b>=quick[j]?g[0]:min(1.f,4*g[0]))*(b-quick[j]);
        qlevel=max(qlevel,quick[j]/(g[1]+mag[j]+g[2]*net.scale[j]*net.err[j]));
      }
      F score = scores[j] =
          err[j] / (g[1] + mag[j] + g[2] * net.scale[j] * net.err[j]);
      k = max(k, min(h, score));
      h = max(h, score);
    }
    level = h;
    second = k;
    for (int i = 0; i < N; i++)
      response[i] += .04f * (abs(x[i + N]) - response[i]);
  }
};
// All coefficients shared between channels. Positive kinetic parameters use log
// coordinates.
constexpr int P = 34 + J;
struct Cell {
  F w, s, t;
};
inline Cell delta(Cell a, F credit, F mod, const F *g) {
  F v[4] = {credit, a.w, a.s, a.t}, h[4];
  for (int j = 0; j < 4; j++) {
    F r = 0;
    for (int k = 0; k < 4; k++)
      r += g[24 + j * 4 + k] * v[k];
    h[j] = soft(r);
  }
  F out[3];
  for (int j = 0; j < 3; j++) {
    F r = 0;
    for (int k = 0; k < 4; k++)
      r += g[40 + j * 4 + k] * h[k];
    out[j] = g[21 + j] * mod * soft(r);
  }
  return {out[0], out[1], out[2]};
}
#include "params.hpp"
struct Bank {
  F mean = 0, ou[N][J]{}, elig[N][J]{};
  Cell cell[N][J]{};
  Latent latent;
  F proto[D]{};
};
struct Brain {
  F g[P], gate = 0, sigma = 0, rho = 0, pre[N][J]{};
  Sensor sense;
  Bank slot[4];
  Latent healthy;
  F fast[D]{}, slow[D]{}, sig[D]{};
  int run = 0, id = -1, used = 0, last = -1, mode, forced = -1;
  bool ready = false;
  Brain(const double *gene, int kind) : mode(kind) { copy_n(gene, P, g); }
  static void unit(F *x) {
    F n = 1e-20f;
    for (int j = 0; j < D; j++)
      n += x[j] * x[j];
    F f = 1 / sqrtf(n);
    for (int j = 0; j < D; j++)
      x[j] *= f;
  }
  F drive[N]{},carry[N]{},level=0;
  void direction(const F *x){
    F total=0,mx=0;
    for(int i=0;i<N;i++){
      F d=drive[i];
      F shortfall=(1.32f*d+carry[i]-x[N+i])*(4*d)*bound((abs(d)-.14f)*10);
      total+=shortfall;mx=max(mx,shortfall);
      drive[i]=clamp(.68f*x[2*N+i]-x[i],-.25f,.25f);
      carry[i]=.12f*x[N+i];
    }
    F instant=total/N+.14f*mx;
    level+=(instant>=level?g[0]:min(1.f,4.f*g[0]))*(instant-level);
    int hold=HOLD;
    run=x[3*N]>0 && sense.qlevel>.25f && level>=(gate>0?.034f:.045f)?min(hold,run+1):0;
    gate=run==hold?clamp(4.f*level,.12f,1.f):0.f;
  }
  int route(bool pure) {
    for (int j = 0; j < D; j++) {
      F x = max(0.f, sense.scores[j] - TAU);
      fast[j] += .24f * (x - fast[j]);
      slow[j] += .005f * (x - slow[j]);
      sig[j] = slow[j] + .022f * fast[j];
    }
    if(mode>=2){if(!gate)return -1;} else {
    if (sense.level < (ready ? OFF : ON)) {
      run = 0;
      ready = false;
      return -1;
    }
    if (++run < HOLD)
      return -1;
    ready = true;}
    unit(sig);
    if (forced >= 0)
      return forced;

    F best = -1;
    int ix = -1;
    for (int m = 0; m < used; m++) {
      F sim = inner_product(sig, sig + D, slot[m].proto, 0.f);
      if (sim > best)
        best = sim, ix = m;
    }
    if (best >= MATCH)
      return ix;
    if (pure || used == 4)
      return -1;
    return used;
  }
  void action(const Net &net, const F *x, const F *noise, bool pure, F *u,
              F *base) {
    F h[H], y[N], z[3];
    net.actor(x, h, y);
    if(mode==4){for(int i=0;i<N;i++)u[i]=base[i]=tanhf(y[i]);return;}
    sense.step(x, net, g,mode>=2);
    if(mode>=2)direction(x);
    id = mode ? route(pure) : 0;
    if (mode && !used && !pure && run == 0)
      healthy.encode(h, z, false);
    F surprise = soft(.15f * (sense.level + sense.second * g[3]));
    F progress = soft(4 * slot[max(0, id)].mean);
    if(mode>=2){if(id<0)gate=0;}else gate = id < 0 ? 0.f : bound(g[4] * surprise + g[5] + g[6] * progress);
    if (mode && gate > 0) {
      if (id == used) {
        assert(!pure);
        slot[used].latent = healthy;
        copy_n(sig, D, slot[used].proto);
        used++;
      } else if (!pure) {
        auto p = slot[id].proto;
        for (int j = 0; j < D; j++)
          p[j] += .0005f * (sig[j] - p[j]);
        unit(p);
      }
      last = id;
    }
    auto &bank = slot[max(0, id)];
    auto &cell = bank.cell;
    auto &ou = bank.ou;
    if (!mode || gate > 0)
      bank.latent.encode(h, z, pure);
    sigma = expf(clamp(g[7] + g[8] * progress + g[9] * surprise, -5.f, -.35f));
    rho = expf(
        -expf(clamp(g[10] + g[11] * progress + g[12] * surprise, -5.f, -.4f)));
    F q = sqrtf(1 - rho * rho);
    for (int i = 0; i < N; i++)
      base[i] = tanhf(y[i]);
    copy_n(base, N, u);
    if (gate > 0) {
      // Five columns of the Walsh basis, zero padding on unused axes.
      F a[K], sorted[K];
      for (int j = 0; j < K; j++) {
        F l = (j & 1 ? -1 : 1) * x[D - 3] + (j & 2 ? -1 : 1) * x[D - 2];
        F m = (j & 4 ? -1 : 1) * z[0] + (j & 8 ? -1 : 1) * z[1] +
              (__builtin_parity(j) ? -1 : 1) * z[2];
        sorted[j] = a[j] = l + g[13] * m;
      }
      nth_element(sorted, sorted + 4, sorted + K, greater<F>());
      F sum = .05f;
      for (auto &v : a) {
#ifdef DENSE_CONTROL
        v = soft(v);
#else
        v = max(0.f, v - sorted[4]);
#endif
        sum += v * v;
      }
      F scale = g[14] / sqrtf(sum);
      for (int i = 0; i < N; i++) {
        F b = 0;
        for (int j = 0; j < J; j++) {
          F f = j < K ? a[j] * scale : (j == K ? g[15] : g[16] * base[i]);
          pre[i][j] = f;
          F r = pure ? 0.f : (ou[i][j] = rho * ou[i][j] + q * noise[i * J + j]);
          b += f * (cell[i][j].w + (pure ? 0.f : sigma * r));
        }
        u[i] = tanhf(y[i] + gate * b);
      }
    }
    net.predict(x, u, sense.ex);
  }
  void update(F v) {
    if(mode==4)return;
    if (mode && gate == 0)
      return;
    auto &bank = slot[id];
    auto &cell = bank.cell;
    auto &ou = bank.ou;
    auto &elig = bank.elig;
    auto &mean = bank.mean;
    F td = v - mean;
    mean += g[17] * td;
    if (gate == 0 || mode==3)
      return;
    for (int i = 0; i < N; i++) {
      F r = soft(8 * sense.response[i]);
      F rate =
          gate * expf(clamp(g[18] * soft(4 * mean) + g[19] * r, -3.f, 2.f));
      for (int j = 0; j < J; j++) {
        F f = pre[i][j];
        F &e = elig[i][j];
        e += g[20] * (ou[i][j] - e);
        F mod = rate * min(1.f, abs(f));
        auto &c = cell[i][j];
        Cell d = delta(c, td * e, mod, g);
        c.w = clamp(c.w + d.w, -1.5f, 1.5f);
#ifndef STATELESS_CONTROL
        c.s = clamp(c.s + d.s, -1.5f, 1.5f);
        c.t = clamp(c.t + d.t, -1.5f, 1.5f);
#endif
      }
    }
  }
};
