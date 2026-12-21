enum Mode { E3, Original, CerebBG, Myopic, Scalar, Shuffle, Explore, Base };
constexpr int S = 4 + 2 * N, I = S + 2, U = 24;
using State = array<F, S>;
using Input = array<F, I>;
State body(const F *x) {
  State s{x[3 * N + 7], x[3 * N + 8], 1.25f * x[3 * N + 6], x[3 * N]};
  copy_n(x, 2 * N, s.begin() + 4);
  return s;
}
Input input(State s, F c, F d) {
  Input u;
  copy_n(s.begin(), S, u.begin());
  u[S] = c;
  u[S + 1] = d;
  return u;
}
struct Config {
  F amp, gamma, lam, lr, wr, eta;
  Config(int k) {
    auto pick = [&](int i, F a, F b) {
      return __builtin_parity(k & i) ? b : a;
    };
    amp = pick(1, .64f, .88f);
    gamma = pick(2, .95f, .98f);
    lam = pick(4, .75f, .95f);
    lr = pick(3, .002f, .008f);
    wr = pick(5, 0, .25f);
    eta = pick(6, .00012f, .00048f);
  }
};
struct Params {
  F w[U][I]{}, b[U]{}, o[U]{}, v = 0;
};
struct Critic : Params {
  Critic() {
    uint32_t r = 947843;
    auto draw = [&]() {
      r = r * 1664525u + 1013904223u;
      return (F(r >> 8) * 0x1p-23f - 1.f);
    };
    for (int j = 0; j < U; j++) {
      b[j] = .2f * draw();
      for (auto &a : w[j])
        a = .55f * draw();
    }
  }
  F eval(const Input &x, F *h) const {
    F y = v;
    for (int j = 0; j < U; j++) {
      h[j] = tanhf(inner_product(x.begin(), x.end(), w[j], b[j]));
      y += o[j] * h[j];
    }
    assert(isfinite(y));
    return y;
  }
  State grad(const Input &x) const {
    F h[U];
    eval(x, h);
    State g{};
    for (int j = 0; j < U; j++) {
      F q = o[j] * (1 - h[j] * h[j]);
      for (int k = 0; k < S; k++)
        g[k] += q * w[j][k];
    }
    return g;
  }
  F learn(const Input &old, F reward, F next, Params &e, const Config &p) {
    F h[U], delta = reward + p.gamma * next - eval(old, h);
    auto step = [&](F &a, F &t, F d) {
      t = p.gamma * p.lam * t + d;
      a += p.lr * delta * t;
    };
    for (int j = 0; j < U; j++) {
      F d = o[j] * (1 - h[j] * h[j]);
      step(o[j], e.o[j], h[j]);
      step(b[j], e.b[j], d);
      for (int k = 0; k < I; k++)
        step(w[j][k], e.w[j][k], d * old[k]);
    }
    step(v, e.v, 1);
    return delta;
  }
};
struct Cerebellum {
  F w[S][N]{}, b[S]{};
  Critic value;
  void fit(const State &pre, const State &post, const F *pulse, F norm) {
    for (int j = 0; j < S; j++) {
      F r =
          (post[j] - pre[j]) - b[j] - inner_product(w[j], w[j] + N, pulse, 0.f);
      b[j] += .06f * r;
      for (int i = 0; i < N; i++)
        w[j][i] = .9999f * w[j][i] + .012f * r * pulse[i] / (.02f + norm);
    }
  }
};
#include "mosaic.hpp"
struct F2 : Brain {
  Competition comp;
  Cerebellum cb[4];
  Config p;
  int perm[N], age = -1;
  F logit[N]{}, pulse[N]{}, norm2 = 0, reward = 0, prediction = 0;
  F score[N][J]{}, e[N][J]{};
  State initial{};
  Params trace;
  Input prevX{};
  bool due = false, writing = false, fitted = false, fired = false, td = false;
  F2(const double *g, int arm, int profile, const int *shuf)
      : Brain(g, arm), p(profile) {
    comp.profile = 3;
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
    F h[H], y[N], z[3];
    net.actor(x, h, y);
    comp.step(x, sense);
    sense.step(x, net, g, 0);
    int prev = id;
    id = retrieve(pure);
    gate = id >= 0;
    writing = !pure && gate && mode != Explore;
    fitted = fired = td = false;
    due = !due;
    if (!pure && !used && !comp.open)
      healthy.encode(h, z, false);
    if (gate) {
      if (id == used) {
        assert(!pure);
        slot[id].latent = healthy;
        copy_n(sig, D, slot[id].proto);
        used++;
      } else if (!pure) {
        auto q = slot[id].proto;
        for (int i = 0; i < D; i++)
          q[i] += .0005f * (sig[i] - q[i]);
        unit(q);
      }
      last = id;
    }
    for (int i = 0; i < N; i++) {
      logit[i] = y[i];
      u[i] = base[i] = tanhf(y[i]);
    }
    auto s = body(x);
    auto nowX = input(s, x[D - 3], x[D - 2]);
    auto &m = cb[max(0, last)];
    F hval[U];
    prediction = m.value.eval(nowX, hval);
    if (!writing || id != prev) {
      age = -1;
      trace = {};
      memset(e, 0, sizeof e);
    } else {
      td = true;
      if (age == 0)
        initial = s, age = 1;
      else if (age == 1) {
        m.fit(initial, s, pulse, norm2);
        fitted = true;
        age = -1;
      }
      State grad = m.value.grad(input(s, prevX[S], prevX[S + 1]));
      F delta = m.value.learn(prevX, reward, prediction, trace, p);
      auto &cell = slot[id].cell;
      for (int i = 0; i < N; i++) {
        int k = mode == Shuffle ? perm[i] : i;
        F near = m.w[0][k] * prevX[S] + m.w[1][k] * prevX[S + 1] +
                 m.w[2][k] * (.48f * prevX[S + 1]);
        F far = 0;
        for (int j = 0; j < S; j++)
          far += m.w[j][k] * grad[j];
        F d = clamp(12.f * (mode == Myopic ? near : far + p.wr * near), -1.f,
                    1.f);
        for (int j = 0; j < J; j++) {
          e[i][j] = p.gamma * p.lam * e[i][j] + score[i][j];
          F &w = cell[i][j].w;
          F update = mode == Scalar ? clamp(12.f * delta * e[i][j], -1.f, 1.f)
                                    : d * pre[i][j];
          w = clamp(.9995f * w + p.eta * update, -1.5f, 1.5f);
        }
      }
    }
    if (writing)
      prevX = nowX;
    if (gate) {
      auto &bank = slot[id];
      bank.latent.encode(h, z, pure);
      F c[] = {x[D - 3], x[D - 2]};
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
      fired = !pure && due;
      if (fired) {
        F len = 0;
        for (int i = 0; i < N; i++)
          len += noise[i * J] * noise[i * J];
        assert(len > 0);
        F mul = p.amp / sqrtf(len);
        norm2 = 0;
        for (int i = 0; i < N; i++) {
          pulse[i] = noise[i * J] * mul;
          norm2 += pulse[i] * pulse[i];
        }
        if (writing) {
          assert(age < 0);
          age = 0;
        }
      }
      for (int i = 0; i < N; i++) {
        F b = 0;
        for (int j = 0; j < J; j++) {
          F f = j < K ? a[j] * scale : (j == K ? g[15] : g[16] * base[i]);
          pre[i][j] = f;
          b += bank.cell[i][j].w * f;
          score[i][j] = fired ? N * pulse[i] * f / norm2 : 0;
        }
        logit[i] += b;
        u[i] = tanhf(logit[i] + (fired ? pulse[i] : 0.f));
      }
    }
    net.predict(x, u, sense.ex);
  }
};
