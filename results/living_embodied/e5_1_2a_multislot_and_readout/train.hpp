// Score lives in the physical evaluator only. Never forward interventions to
// Brain.
extern "C" int train(int pop, int ns, const int *masks, const double *g,
                     const double *wx, const double *goals, const F *z,
                     double *out) {
  int threads = 0;
#pragma omp parallel num_threads(28)
  {
#pragma omp single
    threads = omp_get_num_threads();
#pragma omp for schedule(dynamic)
    for (int i = 0; i < pop * ns; i++) {
      int k = i % ns, mask = masks[k];
      auto p = out + i * 12;
      Life a(g + (i / ns) * P, 1, wx + k * 16500 * (D + 3), goals + k * 4096,
             z + k * 16500 * N * J);
      Stats stats[11];
      for (int l = 0; l < 11; l++) {
        bool damaged = l >= 2 && (l < 10 || N == 6);
        a.set(damaged ? mask : 0, damaged && mask == 0 ? 2 : 0);
        for (int t = 0; t < 1500; t++)
          a.tick(l == 9, t, stats[l], nullptr, nullptr);
      }
      p[0] = stats[0].sum / 1.5;
      p[1] = stats[0].active;
      p[2] = stats[1].active;
      p[3] = stats[8].sum / 1.5;
      p[4] = stats[9].sum / 1.5;
      p[5] = stats[9].caps;
      p[6] = 1;
      p[7] = N == 6 ? 0 : stats[10].last;
      p[8] = 0;
      p[9] = 0;
      p[10] = 0;
      p[11] = a.b.used;
      for (auto &s : stats) {
        p[6] = min(p[6], s.low);
        p[8] = max(p[8], s.torque);
        p[9] += s.silent;
        p[10] += s.checks;
      }
      assert(p[8] == 0 && p[9] == 0);
    }
  }
  return threads;
}
