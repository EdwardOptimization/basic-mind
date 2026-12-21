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
  void step(const F *x, const Net &net, const F *g) {
    if (!valid) {
      valid = true;
      return;
    }
    F h = 0, k = 0;
    for (int j = 0; j < D; j++) {
      F a = abs(x[j]), b = abs(ex[j] - x[j]);
      mag[j] += g[0] * (a - mag[j]);
      err[j] += g[0] * (b - err[j]);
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
constexpr int P = 144;
struct Cell {
  F w, s, t;
};
// Public prefix 0:52 unchanged. New rows 52:68, new columns 68:80.
inline Cell delta(Cell a,F credit,F mod,const F*g,int kind,const F*b) {
  F x[]={credit,a.w,a.s,a.t}, h[8],iso[8];
  if(kind==3){
    for(int k=0;k<4;k++){iso[k]=soft(abs(x[k]));iso[k+4]=iso[k]*iso[k];}
    b=iso;
  }
  int width=kind?8:4;
  for(int j=0;j<width;j++){
    F u=0;
    for(int k=0;k<4;k++)u+=g[(j<4?24:36)+4*j+k]*x[k];
    h[j]=soft(u);
    if(kind>=2){
      F s=0;
      for(int k=0;k<8;k++)s+=g[80+j*8+k]*b[k];
      h[j]*=1+.5f*soft(s);
    }
  }
  F y[3];
  for(int j=0;j<3;j++){
    F s=0;
    for(int k=0;k<width;k++)s+=g[(k<4?40:64)+j*4+k]*h[k];
    y[j]=g[21+j]*mod*soft(s);
  }
  return {y[0],y[1],y[2]};
}
struct Frame {
  F gate=0, pre[N][J]{},ou[N][J]{},mu=0,S=0,sigma=0,r[N]{},q[N]{},dq[N]{};
  void context(F *b,F v,int i,int j)const{
    b[0]=soft(4*v); b[1]=soft(4*mu); b[2]=S; b[3]=sigma;
    b[4]=r[i]; b[5]=min(1.f,abs(pre[i][j])); b[6]=soft(abs(q[i])); b[7]=soft(abs(dq[i]));
  }
};
struct Brain {
  Frame prev; int kind=0; bool delayed=false; F S=0;
  F g[P], mean = 0, gate = 0, sigma = 0, rho = 0, pre[N][J]{}, ou[N][J]{},
          elig[N][J]{};
  Cell cell[N][J]{};
  Latent latent;
  Sensor sense;
  Brain(const double *gene) { copy_n(gene, P, g); }
  void action(const Net &net, const F *x, const F *noise, bool pure, F *u,
              F *base) {
    F h[H], y[N], z[3];
    net.actor(x, h, y);
    latent.encode(h, z, pure);
    sense.step(x, net, g);
    F surprise = soft(.15f * (sense.level + sense.second * g[3]));
    S=surprise;
    F progress = soft(4 * mean);
    gate = bound(g[4] * surprise + g[5] + g[6] * progress);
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
  bool update(F v,const F*x,bool pure,bool learn) {
    bool wrote=false;
    F old=mean,td=v-mean;
    if(!pure)mean+=g[17]*td;
    F used=delayed?prev.gate:gate;
    if(!pure && learn && used>0){
      for(int i=0;i<N;i++){
        F r=soft(8*sense.response[i]);
        F rate=used*expf(clamp(g[18]*soft(4*mean)+g[19]*r,-3.f,2.f));
        for(int j=0;j<J;j++){
          F f=delayed?prev.pre[i][j]:pre[i][j];
          if(delayed && f==0)continue;
          F &e=elig[i][j],o=delayed?prev.ou[i][j]:ou[i][j];
          e+=g[20]*(o-e);
          F mod=rate*min(1.f,abs(f)),b[8]{};
          if(kind==2)prev.context(b,v,i,j);
          auto &c=cell[i][j];
          Cell d=delta(c,td*e,mod,g,kind,b);
          c.w=clamp(c.w+d.w,-1.5f,1.5f);
          c.s=clamp(c.s+d.s,-1.5f,1.5f);
          c.t=clamp(c.t+d.t,-1.5f,1.5f);
          wrote=true;
        }
      }
    }
    if(delayed||kind==2){
      prev.gate=pure?0:gate;
      if(gate>0 || kind==2){
        memcpy(prev.pre,pre,sizeof(pre));memcpy(prev.ou,ou,sizeof(ou));
        if(kind==2){
          if(!gate)memset(prev.pre,0,sizeof(pre));
          prev.mu=old;prev.S=S;prev.sigma=sigma;
          for(int i=0;i<N;i++){
            prev.r[i]=soft(8*sense.response[i]);prev.q[i]=x[i];prev.dq[i]=x[i+N];
          }
        }
      }
    }
    return wrote;
  }
};
