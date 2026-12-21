enum Mode { E3, Original, VectorJ, Inverse, Scalar, Shuffle, Explore, Base };
constexpr F amp = .32f;
struct Motion {
  F x = 0, y = 0, yaw = 0;
  void add(const F *v) {
    F c = cosf(yaw), s = sinf(yaw);
    x += .02f * (c * v[7] - s * v[8]);
    y += .02f * (s * v[7] + c * v[8]);
    yaw += .1f * v[6];
  }
};
struct Pulse {
  F p[N]{}, c[3]{};
  Motion v;
  int ctx = -1;
};
struct Local {
  F b[4]{}, w[4][N]{};
  void fit(const Pulse &a, bool scalar, bool shadow) {
    const auto &m = a.v;
    F y[] = {m.x, m.y, m.yaw, m.x * a.c[0] + m.y * a.c[1] + m.yaw * a.c[2]};
    for (int j = scalar ? 3 : 0; j < (scalar || shadow ? 4 : 3); j++) {
      F r = y[j] - b[j] - inner_product(w[j], w[j] + N, a.p, 0.f);
      b[j] += .12f * r;
      for (int i = 0; i < N; i++)
        w[j][i] = (1 - .0001f) * w[j][i] +
                  .025f * r * a.p[i] / (.02f + N * amp * amp);
    }
  }
};
struct Cerebellum {
  Latent phase;
  Local model[4];
};
#include "mosaic.hpp"
struct F1 : Brain {
  Competition comp;
  Cerebellum cb[4];
  Latent rest;
  Pulse pipe, ring[12];
  int idx = 0, width, ctx = 0, perm[N];
  F logit[N]{};
  bool writing = false, inv = true, shadow;
  F1(const double *g, int arm, int profile, int window, const int *shuf,
     bool diag)
      : Brain(g, arm), width(window), shadow(diag) {
    comp.profile = profile;
    copy_n(shuf, N, perm);
  }
  int retrieve(bool pure) {
    for (int j = 0; j < D; j++) {
      F e = max(0.f, sense.scores[j] - TAU);
      fast[j] += .24f * (e - fast[j]);
      slow[j] += .005f * (e - slow[j]);
      sig[j] = slow[j] + .022f * fast[j];
    }
    if (!comp.open)
      return -1;
    unit(sig);
    if (inner_product(sig, sig + D, sig, 0.f) < .5f)
      return -1;
    F best = -1;
    int ix = -1;
    for (int i = 0; i < used; i++) {
      F sim = inner_product(sig, sig + D, slot[i].proto, 0.f);
      if (sim > best)
        best = sim, ix = i;
    }
    if (best >= MATCH)
      return ix;
    return pure || used == 4 ? -1 : used;
  }
  static int context(Latent &l, const F *h, bool frozen) {
    F z[3];
    l.encode(h, z, frozen);
    return int(z[0] + .5f * z[2] > 0) + 2 * int(z[1] - .5f * z[2] > 0);
  }
  void act(const Net &net, const F *x, const F *noise, bool pure, F *u,
           F *base) {
    if (mode == Base) {
      F h[H], y[N];
      net.actor(x, h, y);
      for (int i = 0; i < N; i++)
        base[i] = u[i] = tanhf(y[i]);
      return;
    }
    if (mode <= Original) {
      Brain::action(net, x, noise, pure, u, base);
      return;
    }
    F h[H], y[N], z[3], masked[D], body[H], tmp[N];
    net.actor(x, h, y);
    copy_n(x, D, masked);
    fill_n(masked + D - 3, 3, 0.f);
    net.actor(masked, body, tmp);
    comp.step(x, sense);
    sense.step(x, net, g, 0);
    int prev = id;
    id = retrieve(pure);
    gate = id >= 0;
    writing = !pure && gate && mode != Explore;
    if (prev != id || !writing) {
      pipe.ctx = -1;
      for (auto &a : ring)
        a.ctx = -1;
    }
    if (!pure && !used && !comp.open) {
      healthy.encode(h, z, false);
      rest.encode(body, z, false);
    }
    if (gate) {
      if (id == used) {
        assert(!pure);
        slot[id].latent = healthy;
        if (writing)
          cb[id].phase = rest;
        copy_n(sig, D, slot[id].proto);
        used++;
      } else if (!pure) {
        auto p = slot[id].proto;
        for (int i = 0; i < D; i++)
          p[i] += .0005f * (sig[i] - p[i]);
        unit(p);
      }
      last = id;
    }
    for (int i = 0; i < N; i++) {
      logit[i] = y[i];
      u[i] = base[i] = tanhf(y[i]);
    }
    if (last >= 0)
      ctx = context(cb[last].phase, body, !writing);
    if (gate) {
      auto &bank = slot[id];
      bank.latent.encode(h, z, pure);
      if (writing) {
        for (int i = 0; i < width; i++)
          if (ring[i].ctx >= 0)
            ring[i].v.add(x + 3 * N);
        Pulse &p = ring[idx];
        if (p.ctx >= 0)
          cb[id].model[p.ctx].fit(p, mode == Scalar, shadow);
        p = pipe;
        idx = (idx + 1) % width;
        pipe = Pulse{};
        pipe.ctx = ctx;
      }
      F c[] = {x[D - 3], x[D - 2], .12f * x[D - 2]};
      F a[K], sorted[K];
      for (int j = 0; j < K; j++) {
        F l = (j & 1 ? -1 : 1) * c[0] + (j & 2 ? -1 : 1) * c[1];
        F m = (j & 4 ? -1 : 1) * z[0] + (j & 8 ? -1 : 1) * z[1] +
              (__builtin_parity(j) ? -1 : 1) * z[2];
        sorted[j] = a[j] = l + g[13] * m;
      }
      nth_element(sorted, sorted + 4, sorted + K, greater<F>());
      F sum = .05f;
      for (F &v : a) {
        v = max(0.f, v - sorted[4]);
        sum += v * v;
      }
      F scale = g[14] / sqrtf(sum);
      auto &m = cb[id].model[ctx];
      for (int i = 0; i < N; i++) {
        int k = mode == Shuffle ? perm[i] : i;
        F credit = mode == Scalar
                       ? m.w[3][i]
                       : c[0] * m.w[0][k] + c[1] * m.w[1][k] + c[2] * m.w[2][k];
        F d = clamp(credit * 250.f, -1.f, 1.f), b = 0;
        for (int j = 0; j < J; j++) {
          F f = j < K ? a[j] * scale : (j == K ? g[15] : g[16] * base[i]);
          F &w = bank.cell[i][j].w;
          b += f * w;
          if (writing)
            w = clamp(.9999f * w + .00065f * d * f, -1.5f, 1.5f);
        }
        logit[i] += b + (mode == Inverse && inv ? .25f * d : 0);
        F p = pure ? 0.f : (noise[i * J] > 0 ? amp : -amp);
        if (writing)
          pipe.p[i] = p;
        u[i] = tanhf(logit[i] + p);
      }
      if (writing)
        copy_n(c, 3, pipe.c);
    }
    net.predict(x, u, sense.ex);
  }
};
