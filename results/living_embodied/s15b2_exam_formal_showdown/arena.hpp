// Included separately for the three native motor widths. No morphology index
// enters infant::Brain.
struct Trial {
  World w;
  int t = 0, mask = 0;
  unique_ptr<Brain> champion;
  unique_ptr<infant::Brain> baby;
  Trial(int arm, const F *genes, const double *legacy, const double *goals)
      : w(mj_copyModel(nullptr, orig), goals) {
    if (arm < 3) {
      baby = make_unique<infant::Brain>(N, genes + 60 * (arm == 2));
      for (auto &c : baby->a)
        for (auto &s : c.syn)
          assert(!s.w && !s.s1 && !s.s2 && !s.e && !s.lag);
    } else
      champion = make_unique<Brain>(legacy, 4 - arm);
  }
  Trial(const Trial &o) : w(o.w), t(o.t), mask(o.mask) {
    if (o.baby)
      baby = make_unique<infant::Brain>(*o.baby);
    if (o.champion)
      champion = make_unique<Brain>(*o.champion);
    assert(w.d != o.w.d && w.m != o.w.m && w.gx == o.w.gx && w.gy == o.w.gy &&
           w.spawned == o.w.spawned);
    int k = mj_stateSize(w.m, mjSTATE_INTEGRATION);
    vector<double> a(k), b(k);
    mj_getState(w.m, w.d, a.data(), mjSTATE_INTEGRATION);
    mj_getState(o.w.m, o.w.d, b.data(), mjSTATE_INTEGRATION);
    assert(a == b && !memcmp(w.prev, o.w.prev, sizeof w.prev));
  }
  ~Trial() { mj_deleteModel(w.m); }
  void set(int injury, bool gain) {
    mask = injury;
    for (int i = 0; i < N; i++) {
      bool bad = (mask >> i) & 1;
      w.m->actuator_gear[6 * i] = bad ? 0 : 1;
      w.m->dof_damping[6 + i] = bad ? 10 : .36;
      double kp = (gain && (i & 1)) ? 16 * .30 : 16;
      w.m->actuator_gainprm[mjNGAIN * i] = kp;
      w.m->actuator_biasprm[mjNBIAS * i + 1] = -kp;
    }
  }
};
constexpr int C = 9;
static void simulate(int arm, int field, const F *genes, const double *legacy,
                     const double *wx, const double *goals, const F *z,
                     const double *eps, double *row, unsigned char *digest,
                     double *timing, bool sanity) {
  assert(orig->opt.timestep == .005 && orig->nu == N);
  int masks[] = {10, 160, 0, 40, 32, 170, 10};
  bool aba = field == 6;
  int duration = aba ? 510 : 330;
  Trial live(arm, genes, legacy, goals);
  unique_ptr<Life> ref;
  if (sanity) {
    assert(arm >= 3);
    ref = make_unique<Life>(legacy, 4 - arm, wx, goals, z);
  }
  vector<double> ms, active;
  SHA256_CTX sha;
  SHA256_Init(&sha);
  disconnected = 0;
  auto block = [&](Trial &l, int offset, bool pure, Life *check) {
    auto &w = l.w;
    w.sublow = 1;
    Stats cmp;
    if (check)
      check->w.sublow = 1;
    auto frozen = l.baby ? make_unique<infant::Brain>(*l.baby) : nullptr;
    auto before = l.champion ? make_unique<Brain>(*l.champion) : nullptr;
    double sum = 0, torque = 0;
    for (int i = 0; i < 1500; i++) {
      int t = l.t++;
      auto r = row + C * (offset + i / 50);
      if (i % 50 == 0)
        r[2] = 1;
      F x[D], u[N], base[N];
      auto p = wx + t * (D + 3);
      w.obs(x, p);
      double a[N];
      double start = now();
      if (l.baby) {
        l.baby->tick(x, eps + t * N, a, !pure, !pure && (arm != 1 || t < 3000));
        for (int j = 0; j < N; j++)
          u[j] = a[j];
      } else
        l.champion->action(net, x, z + t * N * J, pure, u, base);
      double cost = now() - start;
      bool cap;
      double v = w.step(u, l.mask, p + D, cap, torque);
      if (l.champion && !pure) {
        start = now();
        l.champion->update(v);
        cost += now() - start;
      }
      ms.push_back(cost * 1000);
      if (!pure && (l.mask || field == 2) && t >= 3000 && (aba || t < 15000) &&
          (l.baby || l.champion->gate > 0))
        active.push_back(ms.back());
      assert(isfinite(v) && isfinite(w.d->xmat[17]) && torque == 0 &&
             abs(w.d->time - .02 * (t + 1)) < 1e-6);
      for (auto f : u)
        assert(isfinite(f));
      sum += v;
      r[0] += v;
      r[1] += cap;
      r[2] = min(r[2], w.d->xmat[17]);
      r[3] = w.sublow;
      r[4] += 4 * __builtin_popcount(l.mask);
      r[5] = torque;
      r[6] = sum;
      if (l.champion) {
        r[7] = l.champion->used;
        r[8] += l.champion->gate > 0;
      }
      if (check) {
        check->tick(pure, i, cmp, nullptr, nullptr);
        assert(!memcmp(w.prev, check->w.prev, sizeof w.prev));
        assert(!memcmp(w.d->qpos, check->w.d->qpos, sizeof(double) * w.m->nq));
        assert(!memcmp(w.d->qvel, check->w.d->qvel, sizeof(double) * w.m->nv));
        assert(w.spawned == check->w.spawned && sum == cmp.sum &&
               w.sublow == check->w.sublow);
      }
      SHA256_Update(&sha, x, sizeof x);
      SHA256_Update(&sha, u, sizeof u);
      SHA256_Update(&sha, w.d->qpos, w.m->nq * sizeof(double));
      SHA256_Update(&sha, w.d->qvel, w.m->nv * sizeof(double));
      SHA256_Update(&sha, &v, sizeof v);
    }
    if (l.baby) {
      auto &b = *l.baby;
      if (pure)
        assert(!memcmp(frozen->a.data(), b.a.data(),
                       N * sizeof(infant::Channel)) &&
               !memcmp(frozen->center, b.center, sizeof b.center) &&
               !memcmp(frozen->beta, b.beta, sizeof b.beta) &&
               frozen->baseline == b.baseline && frozen->smooth == b.smooth);
      if (arm == 1 && l.t > 3000)
        for (int j = 0; j < N; j++)
          assert(!memcmp(b.a[j].syn, frozen->a[j].syn, sizeof b.a[j].syn));
    } else if (pure) {
      assert(!memcmp(before->slot, l.champion->slot, sizeof before->slot) &&
             before->used == l.champion->used &&
             !memcmp(&before->healthy, &l.champion->healthy, sizeof(Latent)));
    }
  };
  int next = duration;
  auto probe = [&]() {
    Trial c(live);
    auto shadow = ref ? make_unique<Life>(*ref) : nullptr;
    block(c, next, true, shadow.get());
    next += 30;
  };
  for (int t = 0; t < duration; t += 30) {
    if (aba && (t == 240 || t == 450))
      probe();
    bool damage =
        t >= 60 &&
        (aba ? (t < 240 || (t >= 270 && t < 450) || t >= 480) : t < 300);
    int mask = damage ? (aba && t >= 270 && t < 450 ? 160 : masks[field]) : 0;
    live.set(mask, damage && field == 2);
    if (ref)
      ref->set(mask, damage && field == 2 ? 2 : 0);
    if ((aba && t == 480) || (!aba && t == 270))
      probe();
    block(live, t, false, ref.get());
  }
  assert(next == (aba ? 600 : 360));
  long long checks = 0;
  for (int i = 0; i < next; i++)
    checks += row[i * C + 4];
  assert(disconnected == checks * (1 + int(sanity)));
  SHA256_Final(digest, &sha);
  auto p99 = [](vector<double> &x) {
    sort(x.begin(), x.end());
    return x.empty() ? 0. : x[(size_t)(.99 * x.size())];
  };
  timing[0] = p99(ms);
  timing[1] = p99(active);
  timing[2] = active.size();
}
extern "C" void FN(exam)(int nj, int T, int sanity, const int *jobs,
                         const F *genes, const double *old, const double *wx,
                         const double *goals, const F *z, const double *eps,
                         double *rows, unsigned char *hash, double *ms) {
#pragma omp parallel for schedule(dynamic, 1)
  for (int i = 0; i < nj; i++) {
    int s = jobs[3 * i], a = jobs[3 * i + 1], f = jobs[3 * i + 2];
    simulate(a, f, genes, old + P * (a == 4), wx + s * T * (D + 3),
             goals + s * 4096, z + s * T * N * J, eps + s * T * N,
             rows + i * 600 * C, hash + i * 32, ms + 3 * i, sanity);
  }
}
