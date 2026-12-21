// Random one-tick fixtures begin at the actor/PCA/sensor interface.
extern "C" int FN(unit)(int n, const double *g, const F *data, F *res) {
  constexpr int I = D + 2 * N + 3 + 6 + 7 * N * J, O = N + 8 + 6 * N * J + 8;
  int threads = 0;
#pragma omp parallel num_threads(28)
  {
#pragma omp single
    threads = omp_get_num_threads();
#pragma omp for
    for (int i = 0; i < n; i++) {
      auto p = data + i * I;
      auto out = res + i * O;
      Meta a(g);
      auto x = p;
      p += D;
      auto y = p;
      p += N;
      auto z = p;
      p += 3;
      copy_n(p, N, a.sense.response);
      p += N;
      a.sense.level = p[0];
      a.sense.second = p[1];
      a.mean = p[2];
      a.fast = p[3];
      a.var = p[4];
      F v = p[5];
      p += 6;
      a.count = (i % 7 == 0 ? 0 : 12);
      memcpy(a.cell, p, sizeof a.cell);
      p += 4 * N * J;
      memcpy(a.ou, p, sizeof a.ou);
      p += N * J;
      memcpy(a.elig, p, sizeof a.elig);
      p += N * J;
      auto noise = p;
      p += N * J;
      F base[N];
      a.readout(x, y, z, noise, false, out, base);
      out += N;
      a.update(v, true);
      for (auto q :
           {a.gate, a.sigma, a.rho, a.lr, a.trace, a.mean, a.fast, a.var})
        *out++ = q;
      memcpy(out, a.cell, sizeof a.cell);
      out += 4 * N * J;
      memcpy(out, a.ou, sizeof a.ou);
      out += N * J;
      memcpy(out, a.elig, sizeof a.elig);
      out += N * J;
      F aa[5], zero[5]{}, pos[4], neg[4];
      for (int j = 0; j < 5; j++)
        aa[j] = -x[j];
      a.delta(x, x + 5, pos);
      a.delta(aa, x + 5, neg);
      for (int j = 0; j < 4; j++)
        *out++ = pos[j] + neg[j];
      a.delta(zero, x + 5, out);
    }
  }
  return threads;
}
