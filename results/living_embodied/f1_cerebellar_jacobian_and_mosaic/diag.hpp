constexpr int AUX = 16 * (N + 1) + 24 * 14 * (D + 3);
void diagnose(Life &a, const string &key, ostringstream &out,
              const double *aux) {
  auto st = state(a);
  F1 origbrain = a.b;
  auto sample = [&](const double *v, int sign, const double *weather,
                    bool record) {
    Life l(a);
    assert(state(l) == st && l.w.d != a.w.d && l.w.m != a.w.m);
    Motion m;
    double torque = 0;
    for (int j = 0; j <= a.b.width; j++) {
      F x[D], u[N], base[N];
      bool hit;
      auto p = weather + j * (D + 3);
      l.w.obs(x, p);
      l.b.act(net, x, l.z + l.t * N * J, true, u, base);
      if (j == 0) {
        if (record) {
          auto &b = l.b;
          auto &model = b.cb[max(0, b.last)].model[b.ctx];
          out << "!," << key << b.last << "," << b.ctx << "," << b.gate << ","
              << x[D - 3] << "," << x[D - 2];
          for (auto &row : model.w)
            for (int i = 0; i < 8; i++)
              out << "," << (i < N ? row[i] : 0);
          for (int i = 0; i < 8; i++)
            out << "," << (i < N ? b.perm[i] : -1);
          out << "\n";
        }
        if (sign)
          for (int i = 0; i < N; i++)
            u[i] = tanhf(l.b.logit[i] + sign * amp * F(v[i]));
      }
      l.w.step(u, l.mask, p + D, hit, torque);
      ++l.t;
      if (j > 0) {
        double clean[D]{};
        l.w.obs(x, clean);
        m.add(x + 3 * N);
      }
    }
    assert(!torque && !memcmp(l.b.slot, a.b.slot, sizeof l.b.slot) &&
           !memcmp(l.b.cb, a.b.cb, sizeof l.b.cb));
    assert(state(a) == st && !memcmp(&a.b, &origbrain, sizeof(F1)));
    return m;
  };
  auto print = [&](Motion m) {
    out << "," << m.x << "," << m.y << "," << m.yaw;
  };
  for (int i = 0; i < 16; i++) {
    const double *v = aux + (N + 1) * i, *wx = a.wx + a.t * (D + 3);
    Motion plus = sample(v, 1, wx, i == 0), minus = sample(v, -1, wx, false);
    out << "+," << key << i << "," << v[N];
    for (int j = 0; j < 8; j++)
      out << "," << (j < N ? v[j] : 0);
    print(plus);
    print(minus);
    out << ",0," << 4 * __builtin_popcount(a.mask) * (a.b.width + 1) * 2
        << "\n";
  }
  for (int i = 0; i < 24; i++) {
    Motion m = sample(nullptr, 0, aux + 16 * (N + 1) + i * 14 * (D + 3), false);
    out << "~," << key << i;
    print(m);
    out << ",0," << 4 * __builtin_popcount(a.mask) * (a.b.width + 1) << "\n";
  }
}
