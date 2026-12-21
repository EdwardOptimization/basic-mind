// Layout mirrors rule.py. Only the last twelve coordinates change in native
// calibration.
constexpr int DNA = 662;
struct Params {
  F g[21], a[16][5], b[16][8], h[16][16], out[4][16], hp[8][6], bh[8], op[5][8],
      bo[5], c[12];
};
static_assert(sizeof(Params) == 4 * DNA && J == 18);
struct Synapse {
  F w, s, t, u;
};
struct Meta {
  Params p;
  // Transposed workspace, derived once, no free parameters.
  alignas(64) F A[5][16], B[8][16], Hid[16][16];
  F mean = 0, fast = 0, var = 0, gate = 0, sigma = 0, rho = 0, lr = 0,
    trace = 0;
  F pre[N][J]{}, ou[N][J]{}, elig[N][J]{}, q[N]{}, dq[N]{};
  Synapse cell[N][J]{};
  Latent latent;
  Sensor sense;
  int count = 0;
  Meta(const double *gene) {
    array<F, DNA> a;
    copy_n(gene, DNA, a.begin());
    memcpy(&p, a.data(), sizeof p);
    for (int i = 0; i < 16; i++) {
      for (int j = 0; j < 5; j++)
        A[j][i] = p.a[i][j];
      for (int j = 0; j < 8; j++)
        B[j][i] = p.b[i][j];
      for (int j = 0; j < 16; j++)
        Hid[j][i] = p.h[i][j];
    }
  }
  static inline __m512 phi(__m512 x) {
    return _mm512_div_ps(x, _mm512_sqrt_ps(_mm512_add_ps(_mm512_set1_ps(1),
                                                         _mm512_mul_ps(x, x))));
  }
  template <int L>
  static inline __m512 product(const F (&a)[L][16], const F *x) {
    __m512 y = _mm512_setzero_ps();
    for (int j = 0; j < L; j++)
      y = _mm512_add_ps(
          y, _mm512_mul_ps(_mm512_load_ps(a[j]), _mm512_set1_ps(x[j])));
    return y;
  }
  inline void delta(const F *input, const F *context, F *out) const {
    __m512 blend = _mm512_add_ps(
        _mm512_set1_ps(1),
        _mm512_mul_ps(_mm512_set1_ps(.65f), phi(product(B, context))));
    alignas(64) F t[16];
    _mm512_store_ps(t, _mm512_mul_ps(phi(product(A, input)), blend));
    __m512 mid = phi(product(Hid, t));
    for (int j = 0; j < 4; j++)
      out[j] = soft(
          _mm512_reduce_add_ps(_mm512_mul_ps(mid, _mm512_loadu_ps(p.out[j]))));
  }
  void head() {
    auto g = p.g, c = p.c;
    F l = sense.level, k = sense.second;
    count = l >= 3.65f ? count + 1 : 0;
    F s = soft(.15f * (l + k * g[3])), m = soft(4 * mean), rms = 0;
    for (auto &row : cell)
      for (auto &v : row)
        rms += v.w * v.w;
    F x[] = {soft(.15f * l),
             soft(.15f * k),
             m,
             soft(4 * fast),
             soft(4 * sqrtf(var + 1.e-8f)),
             sqrtf(1.e-12f + rms / (N * J))};
    F h[8], o[5];
    for (int i = 0; i < 8; i++)
      h[i] = soft(inner_product(x, x + 6, p.hp[i], 0.f) + p.bh[i]);
    for (int i = 0; i < 5; i++)
      o[i] = soft(inner_product(h, h + 8, p.op[i], 0.f) + p.bo[i]);
    gate = count >= 12
               ? bound((g[4] * s + g[5] + g[6] * m + c[1] + .45f * o[0]) *
                       expf(c[2]))
               : 0;
    sigma = expf(
        clamp(g[7] + g[8] * m + g[9] * s + c[3] + .85f * o[1], -5.f, -.35f));
    rho = expf(
        -expf(clamp(g[10] + g[11] * m + g[12] * s + c[4] + o[2], -5.f, -.4f)));
    lr = expf(c[0] + o[3]);
    trace = clamp(g[20] * expf(c[10] + o[4]), .005f, .8f);
  }
  void readout(const F *x, const F *y, const F *z, const F *noise, bool pure,
               F *u, F *base) {
    auto g = p.g, c = p.c;
    head();
    for (int i = 0; i < N; i++)
      base[i] = u[i] = tanhf(y[i]);
    if (gate == 0)
      return;
    F a[K], sortv[K], zs = g[13] * expf(c[5]);
    for (int j = 0; j < K; j++) {
      F l = (j & 1 ? -1 : 1) * x[D - 3] + (j & 2 ? -1 : 1) * x[D - 2];
      F m = (j & 4 ? -1 : 1) * z[0] + (j & 8 ? -1 : 1) * z[1] +
            (__builtin_parity(j) ? -1 : 1) * z[2];
      sortv[j] = a[j] = l + zs * m;
    }
    nth_element(sortv, sortv + 4, sortv + K, greater<F>());
    F sum = .05f;
    for (auto &v : a) {
      v = max(0.f, v - sortv[4]);
      sum += v * v;
    }
    F scale = g[14] * expf(c[6]) / sqrtf(sum), constant = g[15] * expf(c[7]),
      bs = g[16] * expf(c[8]), innovation = sqrtf(1 - rho * rho);
    for (int i = 0; i < N; i++) {
      F b = 0;
      q[i] = soft(abs(x[i]));
      dq[i] = soft(abs(x[N + i]));
      for (int j = 0; j < J; j++) {
        F f = pre[i][j] = j < K    ? a[j] * scale
                          : j == K ? constant
                                   : base[i] * bs;
        F r = pure
                  ? 0.f
                  : (ou[i][j] = rho * ou[i][j] + innovation * noise[i * J + j]);
        b += f * (cell[i][j].w + (pure ? 0.f : sigma * r));
      }
      u[i] = tanhf(y[i] + gate * b);
    }
  }
  void action(const Net &net, const F *x, const F *noise, bool pure, F *u,
              F *base) {
    F h[128], y[N], z[3];
    net.actor(x, h, y);
    latent.encode(h, z, pure);
    sense.step(x, net, p.g);
    readout(x, y, z, noise, pure, u, base);
    net.predict(x, u, sense.ex);
  }
  void update(F v, bool learn) {
    auto g = p.g, c = p.c;
    F td = v - mean;
    mean += g[17] * expf(c[9]) * td;
    fast += .06f * (v - fast);
    var += .03f * (td * td - var);
    if (!learn || !gate)
      return;
    F factor = expf(c[11]);
    for (int i = 0; i < N; i++) {
      F r = soft(8 * sense.response[i]);
      F rate = gate * lr *
               expf(clamp(g[18] * soft(4 * mean) + g[19] * r, -3.f, 2.f));
      F b[] = {
          soft(4 * v), soft(4 * mean), soft(.15f * sense.level), sigma, r, 0,
          q[i],        dq[i]};
      for (int j = 0; j < J; j++) {
        F &e = elig[i][j];
        e += trace * (ou[i][j] - e);
        b[5] = min(1.f, abs(pre[i][j]));
        if (b[5] == 0)
          continue;
        F mod = rate * b[5], credit = td * e;
        auto &a = cell[i][j];
        F z[] = {3 * credit, .045f * a.w, .3f * a.s, .3f * a.t, .3f * a.u},
          o[4];
        delta(z, b, o);
        a.w = clamp(a.w + (.024f * credit + .016f * o[0]) * mod, -1.5f, 1.5f);
        a.s = clamp(a.s + (o[1] - a.s) * .12f * factor * mod, -1.5f, 1.5f);
        a.t = clamp(a.t + (o[2] - a.t) * .025f * factor * mod, -1.5f, 1.5f);
        a.u = clamp(a.u + (o[3] - a.u) * .005f * factor * mod, -1.5f, 1.5f);
      }
    }
  }
};
