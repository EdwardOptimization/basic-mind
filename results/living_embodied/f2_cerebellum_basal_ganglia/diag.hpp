constexpr int AUX = 32 * N;
void diagnose(Life &a, string key, ostringstream &out, const double *aux,
              bool cal) {
  const int length = cal ? 2 : 25;
  auto st = state(a);
  F2 before = a.b;
  Input evalX{};
  auto sample = [&](const double *v, int sign, bool record) {
    Life l(a);
    F2 frozen = a.b;
    assert(state(l) == st && l.w.d != a.w.d && l.w.m != a.w.m);
    State delta{};
    double torque = 0, clean[D]{}, r[25]{};
    F c = 0, d = 0;
    for (int j = 0; j < length; j++) {
      auto p = l.wx + l.t * (D + 3);
      F x[D], u[N], base[N];
      l.w.obs(x, p);
      if (j == 1) {
        auto X = input(body(x), c, d);
        if (record)
          evalX = X;
        else
          assert(X == evalX);
      }
      l.b.act(net, x, l.z + l.t * N * J, j > 0, u, base);
      if (j == 0) {
        frozen = l.b;
        c = x[D - 3];
        d = x[D - 2];
        for (int i = 0; i < N; i++)
          u[i] = tanhf(l.b.logit[i] + sign * l.b.p.amp * F(v[i]));
        net.predict(x, u, l.b.sense.ex);
      }
      bool hit;
      r[j] = l.w.step(u, l.mask, p + D, hit, torque);
      l.t++;
      if (j < 2) {
        l.w.obs(x, clean);
        auto s = body(x);
        for (int k = 0; k < S; k++)
          delta[k] = s[k] - delta[k];
      }
      if (j == 1 && record) {
        // Take the snapshot at issue, before any response. Pure clones don't
        // learn.
        auto &m = frozen.cb[max(0, frozen.last)];
        auto grad = m.value.grad(evalX);
        out << "!," << key << frozen.last << "," << frozen.gate;
        for (auto i : a.b.perm)
          out << "," << i;
        for (auto i : evalX)
          out << "," << i;
        for (auto i : grad)
          out << "," << i;
        for (auto &row : m.w)
          for (auto i : row)
            out << "," << i;
        for (auto &row : m.value.w)
          for (auto i : row)
            out << "," << i;
        for (auto i : m.value.b)
          out << "," << i;
        for (auto i : m.value.o)
          out << "," << i;
        out << "," << m.value.v << "\n";
      }
    }
    assert(!torque && !memcmp(l.b.slot, frozen.slot, sizeof l.b.slot) &&
           !memcmp(l.b.cb, frozen.cb, sizeof l.b.cb));
    assert(state(a) == st && !memcmp(&a.b, &before, sizeof(F2)));
    out << "+," << key << (v - aux) / N << "," << sign << "," << torque << ","
        << 4 * __builtin_popcount(a.mask) * length;
    for (int j = 0; j < N; j++)
      out << "," << v[j];
    for (F f : delta)
      out << "," << f;
    for (int j = 0; j < length; j++)
      out << "," << r[j];
    out << "\n";
  };
  for (int i = 0; i < (cal ? 16 : 32); i++)
    for (int sign : {1, -1})
      sample(aux + i * N, sign, !i && sign == 1);
}
