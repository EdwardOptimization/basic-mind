// Each component has the same adaptive law. p is the frozen network's
// next velocity prediction, conditional on the queued control in x.
struct Competition {
  F slope[N]{}, evidence[N]{}, power[N]{}, slow[N]{};
  F second = 0, fast = 0;
  int run = 0;
  bool open = false;
  int profile;
  void step(const F *x, const Sensor &s) {
    if (!s.valid)
      return;
    F top = 0, quick = 0;
    second = fast = 0;
    for (int i = 0; i < N; i++) {
      F p = s.ex[N + i], y = x[N + i], r = p - y, a = slope[i];
      F e0 = r * r, e1 = (r - a * p) * (r - a * p);
      F e = abs(p) > .08f ? clamp((e0 - e1) / (.012f + p * p), -1.f, 1.f) : 0;
      if (abs(p) > .08f)
        slope[i] =
            clamp(a + .16f * (r - a * p) * p / (.012f + p * p), 0.f, 1.1f);
      power[i] += .08f * (float(abs(p) > .08f) - power[i]);
      slow[i] += .08f * (e - slow[i]);
      evidence[i] += .46f * (e - evidence[i]);
      F v = power[i] > .20f ? slow[i] : 0;
      second = max(second, min(top, v));
      top = max(top, v);
      if (profile < 6) {
        fast = max(fast, min(quick, evidence[i]));
        quick = max(quick, evidence[i]);
      }
      if (profile >= 6 && e < -.15f)
        evidence[i] = min(evidence[i], 0.f);
    }
    if (profile >= 6) {
      for (int i = 0; i < N; i++)
        if (slow[i] >= max(.02f, .45f * second)) {
          fast = max(fast, min(quick, evidence[i]));
          quick = max(quick, evidence[i]);
        }
    }
    constexpr F on[] = {.09f, .055f, .035f, .12f,  .07f,
                        .05f, .055f, .065f, .075f, .06f};
    constexpr F off[] = {.015f, .009f, .004f, .02f, .008f,
                         .004f, .006f, .008f, .01f, .013f};
    if (!(x[3 * N] > 0) || (open && fast < off[profile])) {
      open = false;
      run = 0;
      fill_n(slow, N, 0);
      fill_n(evidence, N, 0);
    } else if (!open) {
      if (second > on[profile] && fast > off[profile])
        run++;
      else
        run = 0;
      if (run >= (profile < 3 ? 10 : 20))
        open = true;
    }
  }
};
