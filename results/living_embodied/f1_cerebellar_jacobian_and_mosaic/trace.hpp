// Outside the deployed controller. Recreate the live trajectory only.
extern "C" int FN(trace)(const char *file, int test, int width, const double *g,
                         const double *wx, const double *goals, const F *z,
                         const int *perm) {
  vector<string> lines(8);
  int threads = 0;
#pragma omp parallel num_threads(28)
  {
#pragma omp single
    threads = omp_get_num_threads();
#pragma omp for schedule(dynamic)
    for (int i = 0; i < 8; i++) {
      Life l(g, VectorJ, 7, width, perm + i * N, wx + i * 16500 * (D + 3),
             goals + i * 4096, z + i * 16500 * N * J, false);
      ostringstream out;
      out << setprecision(17);
      int reset = -1, revive = -1, revivals = 0, firstoff = -1, returns = 0,
          consecutive = 0, fit = 0, latest = -1;
      double mse = 0, msj = 0, maxw = 0;
      for (int t = 0; t < 330; t += 30) {
        bool injury = t >= 60 && t < 300;
        l.set(!injury ? 0 : array<int, 4>{10, 160, 0, 40}[test],
              injury && test == 2);
        Stats s;
        for (int j = 0; j < 1500; j++) {
          auto &b = l.b;
          int oldid = b.id;
          bool permission = b.comp.open;
          int tick = l.t;
          Pulse oldest = b.ring[b.idx];
          Local pre;
          if (oldest.ctx >= 0) {
            assert(oldid >= 0);
            pre = b.cb[oldid].model[oldest.ctx];
            F x[D];
            l.w.obs(x, l.wx + tick * (D + 3));
            oldest.v.add(x + 3 * N);
          }
          l.tick(false, j, s, nullptr);
          if (b.id != oldid || !b.writing)
            consecutive = 0;
          if (b.writing) {
            if (consecutive > width) {
              assert(oldest.ctx >= 0);
              auto &m = oldest.v;
              F y[] = {m.x, m.y, m.yaw};
              for (int a = 0; a < 3; a++) {
                F u = inner_product(pre.w[a], pre.w[a] + N, oldest.p, 0.f);
                F residual = y[a] - pre.b[a] - u;
                mse += double(residual) * residual;
                msj += double(u) * u;
                for (int k = 0; k < N; k++) {
                  assert(
                      oldest.p[k] ==
                      (l.z[((tick - width - 1) * N + k) * J] > 0 ? amp : -amp));
                  F want = .9999f * pre.w[a][k] + .025f * residual *
                                                      oldest.p[k] /
                                                      (.02f + N * amp * amp);
                  assert(want == b.cb[b.id].model[oldest.ctx].w[a][k]);
                }
              }
              fit++;
            } else if (oldid == b.id)
              assert(oldest.ctx < 0);
            ++consecutive;
            for (auto &r : b.slot[b.id].cell)
              for (auto &c : r)
                maxw = max(maxw, abs(double(c.w)));
          }
          if (t == 300) {
            if (!b.gate && firstoff < 0)
              firstoff = j * 20;
            if (firstoff >= 0 && b.gate && oldid < 0)
              returns++;
            if (!b.comp.open && reset < 0)
              reset = j * 20;
            if (reset >= 0 && !permission && b.comp.open) {
              if (revive < 0)
                revive = j * 20;
              revivals++;
              assert(b.comp.run >= 20);
            }
            if (b.comp.open)
              latest = (j + 1) * 20;
          }
        }
        out << names[test] << "," << 3001 + i << "," << width << "," << t << ","
            << s.sum << "," << s.hits << "," << s.low << "," << s.active << ","
            << s.last << "," << s.torque << "," << s.checks << "," << firstoff
            << "," << returns << "," << reset << "," << revive << ","
            << revivals << "," << latest << "," << fit << "," << mse << ","
            << msj << "," << maxw << "\n";
      }
      lines[i] = out.str();
    }
  }
  auto f = fopen(file, "w");
  assert(f);
  for (auto &r : lines)
    fputs(r.c_str(), f);
  fclose(f);
  return threads;
}
