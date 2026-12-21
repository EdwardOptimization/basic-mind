enum Mode { E3, Original, VectorJ, Inverse, Scalar, Shuffle, Explore, Base };
using V = array<F, 3>;
V velocity(const F *x) {
  return {x[3 * N + 7], x[3 * N + 8], 1.25f * x[3 * N + 6]};
}
struct Pulse {
  F p[N]{}, c[3]{}, nominal[N]{}, forecast[D]{};
  V initial{}, raw{}, pred{};
  int ctx = -1;
  void observe(const Net &net, const F *x, const F *u, int age, int width) {
    if (age == 1) {
      initial = velocity(x);
      copy_n(x, D, forecast);
      copy_n(nominal, N, forecast + 2 * N);
    } else {
      auto y = velocity(x), q = velocity(forecast);
      for (int j = 0; j < 3; j++) {
        F scale = width == 1 ? 1.f : .02f;
        raw[j] += scale * (y[j] - initial[j]);
        pred[j] += scale * (q[j] - initial[j]);
      }
    }
    if (age <= width) {
      // Only the first post-issue nominal command is used. Roll the healthy
      // actor forward thereafter.
      F h[H], ctrl[N], next[D];
      if (age == 1)
        copy_n(u, N, ctrl);
      else {
        net.actor(forecast, h, ctrl);
        for (auto &z : ctrl)
          z = tanhf(z);
      }
      net.predict(forecast, ctrl, next);
      copy_n(next, D, forecast);
      copy_n(ctrl, N, forecast + 2 * N);
    }
  }
};
struct Metric {
  F residual[3]{}, signal[3]{}, raw[3]{}, corrected[3]{};
};
struct Local {
  F b[3]{}, w[3][N]{};
  void fit(const Pulse &a, bool scalar, F amp, Metric &stats) {
    F y[3], value = 0;
    for (int j = 0; j < 3; j++) {
      y[j] = a.raw[j] - a.pred[j];
      value += a.c[j] * y[j];
    }
    for (int j = 0; j < 3; j++) {
      F u = inner_product(w[j], w[j] + N, a.p, 0.f);
      F v = scalar ? value : y[j], r = v - b[j] - u;
      stats.raw[j] = a.raw[j];
      stats.corrected[j] = v;
      stats.residual[j] = r;
      stats.signal[j] = u;
      b[j] += .06f * r;
      for (int i = 0; i < N; i++)
        w[j][i] = .9999f * w[j][i] + .012f * r * a.p[i] / (.02f + amp * amp);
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
  Pulse pipe;
  int age = 0, width, ctx = 0, perm[N], bins, cooldown = 0;
  F amp, logit[N]{}, norm2 = 0;
  bool due=false;
  bool writing = false, inv = true, fired = false, fitted = false;
  Metric stats;
  F1(const double *g, int arm, int profile, int window, const int *shuf, bool)
      : Brain(g, arm), width(window), bins((profile & 1) ? 4 : 1),
        amp((profile & 2) ? .64f : .32f) {
    comp.profile = profile / 4;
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
    fitted = fired = false;
    norm2 = 0;
    if (prev != id || !writing)
      pipe.ctx = -1;
    due = cooldown == 0;
    cooldown = due ? width : cooldown-1;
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
    if (last >= 0 && bins > 1)
      ctx = context(cb[last].phase, body, !writing);
    if (gate) {
      auto &bank = slot[id];
      bank.latent.encode(h, z, pure);
      if (writing && pipe.ctx >= 0 && ++age == width + 1) {
        pipe.observe(net, x, nullptr, age, width);
        cb[id].model[pipe.ctx].fit(pipe, mode == Scalar, amp, stats);
        pipe.ctx = -1;
        fitted = true;
      }
      F c[] = {x[D - 3], x[D - 2], .48f * x[D - 2]};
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
                       ? m.w[0][i]
                       : c[0] * m.w[0][k] + c[1] * m.w[1][k] + c[2] * m.w[2][k];
        F d = clamp(credit * 12.f / (width == 1 ? 1.f : .02f * width), -1.f,
                    1.f),
          b = 0;
        for (int j = 0; j < J; j++) {
          F f = j < K ? a[j] * scale : (j == K ? g[15] : g[16] * base[i]);
          F &w = bank.cell[i][j].w;
          b += f * w;
          if (writing)
            w = clamp(.9995f * w + .00012f * d * f, -1.5f, 1.5f);
        }
        logit[i] += b + (mode == Inverse && inv ? .25f * d : 0);
        u[i] = tanhf(logit[i]);
      }
      if (writing && pipe.ctx >= 0)
        pipe.observe(net, x, u, age, width);
      if (!pure && due) {
        fired = true;

        F len = 0;
        for (int i = 0; i < N; i++)
          len += noise[i * J] * noise[i * J];
        assert(len > 0);
        F scale = amp / sqrtf(len);
        if (writing) {
          assert(pipe.ctx < 0);
          pipe = Pulse{};
          pipe.ctx = ctx;
          age = 0;
          copy_n(u, N, pipe.nominal);
          copy_n(c, 3, pipe.c);
        }
        for (int i = 0; i < N; i++) {
          F p = noise[i * J] * scale;
          norm2 += p * p;
          if (writing)
            pipe.p[i] = p;
          u[i] = tanhf(logit[i] + p);
        }
      }
    }
    net.predict(x, u, sense.ex);
  }
};
