#include <array>
#include <cstdint>
#include <numeric>
using F = float;
#ifndef MOTOR_COUNT
#define MOTOR_COUNT 8
#endif
constexpr int N = MOTOR_COUNT, D = 3 * N + 14, H = 128, K = 16, J = K + 2;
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
  Layer<D + N, 64> p;
  Layer<64, 64> q;
  Layer<64, D> r;
  F scale[D], err[D];
  void actor(const F *x, F *h, F *y) const {
    F g[H];
    a.run(x, g);
    b.run(g, h);
    c.run(h, y, false);
  }
  void predict(const F *x, const F *u, F *ex) const {
    F z[D + N], l[64], m[64];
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
  F ex[D]{}, err[D]{}, mag[D]{}, response[N]{}, level = 0, second = 0;
  bool valid = false;
  void step(const F *x, const Net &net, const F *g, F down) {
    if (!valid) {
      valid = true;
      return;
    }
    F h = 0, k = 0;
    for (int j = 0; j < D; j++) {
      F a = abs(x[j]), b = abs(ex[j] - x[j]);
      mag[j] += g[0] * (a - mag[j]);
      err[j] += (b>=err[j] ? g[0] : min(1.f,down*g[0])) * (b - err[j]);
      F score = err[j] / (g[1] + mag[j] + g[2] * net.scale[j] * net.err[j]);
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
constexpr int P = 52;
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
// Pure local map. Capture and return use the pre-write state.
inline void plastic(Cell &c,F &anchor,F credit,F mod,const F *g,
                    F capture,F spring){
  Cell d=delta(c,credit,mod,g);
  F old=c.w;
  c.w=clamp(old+d.w+spring*(anchor-old),-1.5f,1.5f);
  c.s=clamp(c.s+d.s,-1.5f,1.5f);
  c.t=clamp(c.t+d.t,-1.5f,1.5f);
  anchor+=capture*(old-anchor);
}
struct Brain {
  F anchor[N][J]{}, slow=0, peak=0, sat=0,down;
  bool np,cons;
  int evidence=0;

  F g[P+5]{}, mean = 0, gate = 0, sigma = 0, rho = 0, pre[N][J]{}, ou[N][J]{},
          elig[N][J]{};
  Cell cell[N][J]{};
  Latent latent;
  Sensor sense;
  Brain(const double *gene,int mode) : down(mode>=4 ? DECAY : 1.f),
    np(mode==5 || mode==7),cons(mode>=6) {
    copy_n(gene, P+5*cons, g);
    if(cons && g[52]==0)cons=false;
  }
  void action(const Net &net, const F *x, const F *noise, bool pure, F *u,
              F *base) {
    F h[H], y[N], z[3];
    net.actor(x, h, y);
    latent.encode(h, z, pure);
    sense.step(x, net, g, down);
    F surprise = soft(.15f * (sense.level + sense.second * g[3]));
    F progress = soft(4 * mean);
    gate = bound(g[4] * surprise + g[5] + g[6] * progress);
    if(down>1){
      // Observed gravity only, with a saturating count of contiguous residuals.
      evidence=(x[3*N]>0 && sense.second>=3.f && g[4]*surprise+g[5]>0) ? min(HOLD,evidence+1):0;
      if(evidence<HOLD) gate=0;
    }
    sigma = expf(clamp(g[7] + g[8] * progress + g[9] * surprise, -5.f, -.35f));
    if(cons && gate>0){
      sat=bound(g[53]*soft(4*slow)-g[54]);
      sigma*=expf(-g[55]*sat);
    }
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
        if(np && !pure) ou[i][0]=rho*ou[i][0]+q*noise[i*J];
        for (int j = 0; j < J; j++) {
          F f = j < K ? a[j] * scale : (j == K ? g[15] : g[16] * base[i]);
          pre[i][j] = f;
          F r = (pure || np) ? 0.f : (ou[i][j] = rho * ou[i][j] + q * noise[i * J + j]);
          b += np ? f*cell[i][j].w : f * (cell[i][j].w + (pure ? 0.f : sigma * r));
        }
        if(np && !pure)b+=sigma*ou[i][0];
        u[i] = tanhf(y[i] + gate * b);
      }
    }
    net.predict(x, u, sense.ex);
  }
  void update(F v, bool learn) {
    F td = v - mean;
    mean += g[17] * td;
    if (!learn || gate == 0)
      return;
    F capture=0,spring=0,lock=1;
    if(cons){
      slow+=g[52]*(v-slow);
      peak=max(slow,.9995f*peak);
      if(sat>0 && slow>=peak-.02f)capture=2*g[52]*sat;
      spring=.02f*g[52]*g[56]*(1-sat);
      lock=expf(-g[56]*sat);
    }
    for (int i = 0; i < N; i++) {
      F r = soft(8 * sense.response[i]);
      F rate =
          gate * expf(clamp(g[18] * soft(4 * mean) + g[19] * r, -3.f, 2.f));
      for (int j = 0; j < J; j++) {
        F f = pre[i][j];
        F &e = elig[i][j];
        e += g[20]*((np ? f*ou[i][0] : ou[i][j])-e);
        F mod = rate * lock * min(1.f, abs(f));
        auto &c = cell[i][j];
        plastic(c,anchor[i][j],td*e,mod,g,capture,spring);
      }
    }
  }
};
