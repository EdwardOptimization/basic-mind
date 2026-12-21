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

  // Local forward eligibility signals are accumulated before the scalar error
  // exists.
  F advance(const Input &x, const Input &next, F reward, Params &e) {
    constexpr F discount = .95f, decay = discount * .75f;
    F y = v, h2[U];
    for (int j = 0; j < U; j++) {
      F h = tanhf(inner_product(x.begin(), x.end(), w[j], b[j]));
      F gain = o[j] * (1 - h * h);
      y += o[j] * h;
      e.o[j] = decay * e.o[j] + h;
      e.b[j] = decay * e.b[j] + gain;
      for (int k = 0; k < I; k++)
        e.w[j][k] = decay * e.w[j][k] + gain * x[k];
    }
    e.v = decay * e.v + 1;
    F err = reward + discount * eval(next, h2) - y;
    F step = .008f * err;
    for (int j = 0; j < U; j++) {
      o[j] += step * e.o[j];
      b[j] += step * e.b[j];
      for (int k = 0; k < I; k++)
        w[j][k] += step * e.w[j][k];
    }
    v += step * e.v;
    return err;
  }
};
struct Cerebellum {
  F w[S][N]{}, b[S]{};
  Critic value;
  F ms = .01f, md = .01f;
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
struct Factors {
  Cerebellum cb[4];
  Params trace{};
  State pre{};
  Input current{};
  int order[N], age = -1, previous = -1;
  bool focus, vtd, fitted = false;
  F m[N], pulse[N]{}, norm = 0, p, alpha, raw = 0, scaled = 0, eff = 0;
  Factors(int arm, int profile, const int *permutation)
      : focus(arm == 1 || arm == 3 || arm == 4), vtd(arm == 2 || arm == 3),
        p(profile & 2 ? 1.5f : .5f), alpha(profile & 1 ? 1.f : .5f) {
    for (int i = 0; i < N; i++) {
      m[i] = 1;
      order[i] = arm == 4 ? permutation[i] : i;
    }
  }
  void begin(int id, const F *x) {
    fitted = false;
    if (id != previous) {
      age = -1;
      if (vtd)
        trace = {};
    }
    previous = id;
    if (id < 0)
      return;
    State s = body(x);
    if (vtd)
      current = input(s, x[D - 3], x[D - 2]);
    if (!focus)
      return;
    auto &model = cb[id];
    if (age == 1) {
      model.fit(pre, s, pulse, norm);
      age = -1;
      fitted = true;
    } else if (age == 0) {
      pre = s;
      age = 1;
    }
    F a[N];
    bool fixed[N]{};
    for (int i = 0; i < N; i++) {
      F t = 0;
      for (int j = 0; j < 3; j++)
        t += model.w[j][i] * model.w[j][i];
      a[i] = powf(sqrtf(t) + .001f, p);
    }
    int count = 0;
    while (true) {
      F total = 0;
      for (int i = 0; i < N; i++)
        if (!fixed[i])
          total += a[i] * a[i];
      F c = sqrtf((N - .01f * count) / total);
      int old = count;
      for (int i = 0; i < N; i++)
        if (!fixed[i] && a[i] * c < .1f) {
          fixed[i] = true;
          count++;
        }
      if (old == count) {
        for (int i = 0; i < N; i++) {
          int k = order[i];
          m[i] = fixed[k] ? .1f : a[k] * c;
        }
        break;
      }
    }
  }
  void record(F amp, F q, const F f[N][J], const F *noise) {
    if (age >= 0)
      return;
    norm = 0;
    for (int i = 0; i < N; i++) {
      pulse[i] =
          amp * m[i] * q * inner_product(f[i], f[i] + J, noise + i * J, 0.f);
      norm += pulse[i] * pulse[i];
    }
    age = 0;
  }
  F modulate(int id, F v, F td, const F *next) {
    auto &r = cb[id];
    F d = r.value.advance(
        current, input(body(next), current[S], current[S + 1]), v, trace);
    r.ms += .01f * (td * td - r.ms);
    r.md += .01f * (d * d - r.md);
    raw = td;
    scaled = d * sqrtf((r.ms + 1e-12f) / (r.md + 1e-12f));
    eff = (1 - alpha) * td + alpha * scaled;
    assert(isfinite(eff));
    return eff;
  }
};
