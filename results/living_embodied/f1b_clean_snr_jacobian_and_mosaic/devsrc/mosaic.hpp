// EMA caps apply to positive evidence even while closed. No repair signal.
struct Competition {
  F slope[N]{}, evidence[N]{}, power[N]{}, slow[N]{};
  F second = 0, fast = 0;
  int run = 0, profile = 0;
  bool open = false;
  void step(const F *x, const Sensor &s) {
    if (!s.valid)
      return;
    const F cap = profile ? .18f : .24f, off = profile ? .015f : .010f;
    F top = 0, quick = 0;
    second = fast = 0;
    for (int i = 0; i < N; i++) {
      F p = s.ex[N + i], r = p - x[N + i], a = slope[i], d = r - a * p;
      bool excited = abs(p) > .08f;
      F e = excited ? clamp((r * r - d * d) / (.012f + p * p), -1.f, 1.f) : 0;
      slope[i] =
          clamp(.998f * a + (excited ? .16f * d * p / (.012f + p * p) : 0), 0.f,
                1.1f);
      power[i] += .08f * (F(excited) - power[i]);
      slow[i] = min(cap, slow[i] + (e < 0 ? .13f : .08f) * (e - slow[i]));
      evidence[i] =
          min(cap, evidence[i] + (e < 0 ? .82f : .46f) * (e - evidence[i]));
      if (e < -.08f)
        evidence[i] = min(evidence[i], 0.f);
      F v = power[i] > .2f ? slow[i] : 0;
      second = max(second, min(top, v));
      top = max(top, v);
    }
    for (int i = 0; i < N; i++)
      if (slow[i] >= max(.025f, .45f * second)) {
        fast = max(fast, min(quick, evidence[i]));
        quick = max(quick, evidence[i]);
      }
    if (!(x[3 * N] > 0) || (open && fast < off)) {
      open = false;
      run = 0;
      fill_n(slow, N, 0.f);
      fill_n(evidence, N, 0.f);
    } else if (!open) {
      run = (second > (profile ? .049f : .055f) && fast > off) ? run + 1 : 0;
      if (run >= 20)
        open = true;
    }
  }
};
