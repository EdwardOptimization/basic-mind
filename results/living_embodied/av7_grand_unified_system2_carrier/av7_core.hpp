#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define AV7_HD __host__ __device__
#define AV7_NOINLINE __noinline__
#else
#define AV7_HD
#define AV7_NOINLINE
#endif

namespace av7 {

#ifdef AV_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD = 104;
constexpr int N_VOC = 4;
constexpr int B_AUD = 8;
constexpr int C_DIM = B_AUD + 1;   // 8 cochlear bands + 1D prefrontal conflict/inhibition context
constexpr int M_FWD = 64;          // Nonlinear cerebellar self-forward prototypes (m_pos -> cochlea)
constexpr int MAX_THINK_STEPS = 7;

// Compact on GPU (cap=32 during evolution), massive SparseCortex up to 4,096 columns on CPU/Carrier!
#ifdef __CUDA_ARCH__
constexpr int K_MAX = 40;
constexpr int BUCKET_N = 16;
constexpr int B_SLOTS = 8;
#else
constexpr int K_MAX = 4096;
constexpr int BUCKET_N = 256;
constexpr int B_SLOTS = 64;
#endif
constexpr int DYN_MAX = 2 * K_MAX;

AV7_HD inline Real av_sqrt(Real x) { return std::sqrt(x); }
AV7_HD inline Real av_exp(Real x) { return std::exp(x); }
AV7_HD inline Real av_tanh(Real x) { return std::tanh(x); }
AV7_HD inline Real av_abs(Real x) { return std::fabs(x); }
AV7_HD inline Real av_log1p(Real x) { return std::log1p(x); }
AV7_HD inline Real av_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
AV7_HD inline Real av_soft(Real x) { return x / av_sqrt(Real(1) + x * x); }
AV7_HD inline Real av_gate(Real x) { return Real(0.5) + Real(0.5) * av_tanh(x); }
AV7_HD inline Real av_symlog(Real x) {
  Real ax = av_abs(x);
  Real l = av_log1p(ax);
  return x < Real(0) ? -l : l;
}

struct Rng {
  uint64_t s;
  AV7_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  AV7_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  AV7_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  AV7_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return av_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

// Genome layout (ALL <= 400 B = 100 float32!):
//  0..55: b[0..59] (skip 52..55)
// 56..67: W[2][2], U[2][3], alpha[2]
// 68..75: lr_V, gamma_V, eps0, theta_grow, myelin_rate, myelin_thresh, w_dend_gain, dend_lr (Arm A: 76f = 304 B)
// 76..91: inner_gain, fwd_lr, fwd_sharp, fwd_thresh + halt_b, halt_d, halt_rho, halt_s + rel_w[2][4] (Arm B: 92f = 368 B)
// 92..96: bt_thresh, bt_inhib_gain, bt_pain_lr, bt_alt_boost, bt_ctx_gain (Arm C: 97f = 388 B)
// 97..99: cur_w_nov, cur_w_unc, cur_rho_floor (Arm D Grand Unified AV-7: 100f = 400 B!)
struct Gene {
  int arm;
  bool use_adaptive;   // Arm >= 1 (adaptive multi-hop inner speech + 4-slot relational WM)
  bool use_backtrack;  // Arm >= 2 (counterfactual silent backtracking)
  bool use_curiosity;  // Arm == 3 (autonomous rho-driven epistemic curiosity self-learner)

  Real b[60];
  Real W[2][2];
  Real U[2][3];
  Real alpha[2];
  Real lr_V, gamma_V;
  Real eps0, theta_grow, myelin_rate, myelin_thresh;
  Real w_dend_gain, dend_lr;

  Real inner_gain, fwd_lr, fwd_sharp, fwd_thresh;
  Real halt_b, halt_d, halt_rho, halt_s;
  Real rel_w[2][4];
  Real bt_thresh, bt_inhib_gain, bt_pain_lr, bt_alt_boost, bt_ctx_gain;
  Real cur_w_nov, cur_w_unc, cur_rho_floor;

  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  AV7_HD void load(const float *g, int arm_id) {
    arm = arm_id;
    use_adaptive  = (arm >= 1);
    use_backtrack = (arm >= 2);
    use_curiosity = (arm == 3);
    for (int j = 0; j < 60; j++) b[j] = Real(0);
    int pos = 0;
    for (int j = 0; j < 60; j++) {
      if (j >= 52 && j <= 55) continue;
      b[j] = Real(2) * av_tanh(Real(0.5) * Real(g[pos++]));
    }
    for (int r = 0; r < 2; r++)
      for (int c = 0; c < 2; c++)
        W[r][c] = Real(2) * av_tanh(Real(0.5) * Real(g[pos++]));
    for (int r = 0; r < 2; r++)
      for (int c = 0; c < 3; c++)
        U[r][c] = av_tanh(Real(g[pos++]));
    for (int r = 0; r < 2; r++)
      alpha[r] = Real(0.04) + Real(0.94) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[pos++])));

    lr_V = Real(0.002) + Real(0.148) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[68])));
    gamma_V = Real(0.96) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[69])));
    eps0 = Real(0.01) + Real(2.49) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[70])));
    theta_grow = Real(0.06) + Real(0.49) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[71])));
    myelin_rate = Real(0.004) + Real(0.096) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[72])));
    myelin_thresh = Real(0.22) + Real(0.68) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[73])));
    w_dend_gain = Real(0.15) + Real(2.85) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[74])));
    dend_lr = Real(0.04) + Real(1.76) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[75])));

    inner_gain = use_adaptive ? (Real(0.80) + Real(0.40) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[76])))) : Real(0);
    fwd_lr     = use_adaptive ? (Real(0.03) + Real(0.22) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[77])))) : Real(0.08);
    fwd_sharp  = use_adaptive ? (Real(4.0)  + Real(14.0) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[78])))) : Real(10.0);
    fwd_thresh = use_adaptive ? (Real(0.04) + Real(0.16) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[79])))) : Real(0.08);

    if (use_adaptive) {
      halt_b   = Real(3.5) * av_tanh(Real(0.5) * Real(g[80]));
      halt_d   = Real(16.0) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[81])));
      halt_rho = Real(4.0) * av_tanh(Real(0.5) * Real(g[82]));
      halt_s   = Real(1.2) * av_tanh(Real(0.5) * Real(g[83]));
      for (int r = 0; r < 2; r++)
        for (int c = 0; c < 4; c++)
          rel_w[r][c] = Real(5.0) * av_tanh(Real(0.5) * Real(g[84 + r * 4 + c]));
    } else {
      halt_b = halt_d = halt_rho = halt_s = Real(0);
      for (int r = 0; r < 2; r++) for (int c = 0; c < 4; c++) rel_w[r][c] = Real(0);
    }

    if (use_backtrack) {
      bt_thresh     = Real(0.06) + Real(0.64) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[92])));
      bt_inhib_gain = Real(0.0)  + Real(2.00) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[93])));
      bt_pain_lr    = Real(0.08) + Real(0.42) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[94])));
      bt_alt_boost  = Real(0.70) + Real(0.90) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[95])));
      bt_ctx_gain   = Real(0.90) + Real(1.80) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[96])));
    } else {
      bt_thresh = Real(10); bt_inhib_gain = Real(0); bt_pain_lr = Real(0); bt_alt_boost = Real(1); bt_ctx_gain = Real(0);
    }

    if (use_curiosity) {
      cur_w_nov     = Real(4.0) * av_tanh(Real(0.5) * Real(g[97]));
      cur_w_unc     = Real(4.0) * av_tanh(Real(0.5) * Real(g[98]));
      cur_rho_floor = Real(0.15) + Real(0.75) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[99])));
    } else {
      cur_w_nov = cur_w_unc = cur_rho_floor = Real(0);
    }

    leak = Real(0.00001) + Real(0.00044) * av_gate(b[28] - Real(0.6));
    fast = Real(0.01) + Real(0.28) * av_gate(b[29]);
    slow = Real(0.0004) + Real(0.022) * av_gate(b[30]);
    bal = Real(0.015) + Real(1.8) * av_gate(b[31] - Real(0.85));
    trace = Real(0.48) + Real(0.51) * av_gate(Real(0.64) + b[34]);
    rate = Real(0.01) + Real(0.17) * av_gate(b[44] - Real(0.45));
    rho = Real(0.96) * av_gate(Real(0.72) + b[45]);
    white = av_sqrt(Real(1) - rho * rho);
    initial = Real(0.45) + Real(3.55) * av_gate(b[46] - Real(0.35));
    pull = Real(0.014) * av_gate(b[47] - Real(0.55));
    sharpen = Real(0.005) + Real(0.095) * av_gate(b[48]);
    base = Real(0.004) + Real(0.09) * av_gate(b[58] - Real(0.45));
  }

  AV7_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
                            Real &dw, Real &ds1, Real &ds2) const {
    Real z[4];
    for (int i = 0; i < 4; i++) {
      const Real *a = b + 4 * i;
      z[i] = av_soft(Real(0.003) * a[0] * w + Real(0.075) * a[1] * s1 +
                     Real(0.16) * a[2] * s2 + Real(12) * a[3] * ue);
    }
    Real r16 = av_soft(b[16]*z[0] + b[17]*z[1] + b[18]*z[2] + b[19]*z[3]);
    Real r20 = av_soft(b[20]*z[0] + b[21]*z[1] + b[22]*z[2] + b[23]*z[3]);
    Real r24 = av_soft(b[24]*z[0] + b[25]*z[1] + b[26]*z[2] + b[27]*z[3]);
    dw = tau * (ctx * Real(0.038) * r16 - leak * w);
    ds1 = tau * fast * (r20 - s1);
    ds2 = tau * slow * (r24 - s2);
  }
};

struct Sensor {
  Real mu, var;
  AV7_HD void reset() { mu = Real(0); var = Real(0.01); }
  AV7_HD Real scale() const { return av_sqrt(var) + Real(0.05); }
  AV7_HD Real read(Real s, bool first, bool adapt) {
    if (first) { mu = s; var = Real(0.01); }
    if (adapt) {
      Real d = s - mu;
      mu += Real(0.0004) * d;
      var += Real(0.004) * (d * d - var);
    }
    return Real(0.35) * av_symlog((s - mu) / scale());
  }
};

struct Syn { Real w, s1, s2, e, lag; };

struct Channel {
  Sensor vel;
  Real dq;
  Syn syn[DYN_MAX];
  Syn dend[B_AUD];
  Syn prop;
  Real m_pos, prev_u, power, cross, r, color;
};

AV7_HD inline Real cos_aud(const Real a[B_AUD], const Real b[B_AUD]) {
  Real d = Real(0), na = Real(0), nb = Real(0);
  for (int j = 0; j < B_AUD; j++) { d += a[j]*b[j]; na += a[j]*a[j]; nb += b[j]*b[j]; }
  if (na < Real(1e-6) || nb < Real(1e-6)) return Real(0);
  return d / av_sqrt(na * nb);
}

AV7_HD inline Real l2_aud(const Real a[B_AUD], const Real b[B_AUD]) {
  Real s = Real(0);
  for (int j = 0; j < B_AUD; j++) { Real e = a[j] - b[j]; s += e * e; }
  return av_sqrt(s / Real(B_AUD));
}

// Static zero-drift physical cochlear/visual transduction (0..1 -> ~0..2.2, zero normalization drift!)
AV7_HD inline Real transduce_cue(Real raw) {
  return Real(1.6) * av_symlog(Real(3.0) * raw);
}

struct AV7Brain {
  Gene g;
  int cap, active, cooldown;
  bool first_step;
  Real nov;
  Sensor aud_s[B_AUD];
  Real echo[B_AUD], prev_aud[B_AUD];

  // Nonlinear Cerebellar Self-Forward Model: m_pos -> predicted 8-band cochlea (100% perm-invariant!)
  Real fwd_u[M_FWD][N_VOC];
  Real fwd_a[M_FWD][B_AUD];
  int fwd_active;

  // Prefrontal 4-Slot Continuous Working Memory (R2 Relational Reasoning)
  Real wm_slot[4][B_AUD];

  // Counterfactual Contradiction/Pain Critic + Prefrontal Conflict Buffer (R3 Backtracking)
  Real pain_col[K_MAX];
  Real inhib_u[N_VOC];
  bool has_inhib;

  // SparseCortex O(1) Octant Spatial Index (scales cleanly from cap=32 up to cap=4,096!)
  int bucket_cnt[BUCKET_N];
  int bucket_cols[BUCKET_N][B_SLOTS];

  Real center[K_MAX][C_DIM];
  Real aud_proto[K_MAX][B_AUD];
  Real beta[K_MAX];
  Real value[K_MAX], rho_col[K_MAX], myelin[K_MAX];
  Real h[K_MAX][2];
  Real baseline, smooth, Vprev, delta, E_err, mod;
  Real total_act, weighted_mastery, g_fam_last;
  Real atp_total;
  Channel ch[N_VOC];

  AV7_HD inline int octant_bucket(const Real f[C_DIM]) const {
    int code = 0;
    // Center threshold around 0.25 so sparse positive cochlear/visual bands split cleanly across all octants!
#ifdef __CUDA_ARCH__
    for (int j = 0; j < 4; j++) if (f[j] >= Real(0.25)) code |= (1 << j);
#else
    for (int j = 0; j < 8; j++) if (f[j] >= Real(0.25)) code |= (1 << j);
#endif
    return code & (BUCKET_N - 1);
  }

  AV7_HD inline void index_column(int col_idx, const Real f[C_DIM]) {
    int b0 = octant_bucket(f);
    if (bucket_cnt[b0] < B_SLOTS) bucket_cols[b0][bucket_cnt[b0]++] = col_idx;
  }

  AV7_HD inline int gather_candidates(const Real f[C_DIM], int cand_out[128]) const {
    if (active <= 64) {
      for (int k = 0; k < active; k++) cand_out[k] = k;
      return active;
    }
    int n = 0;
    int b0 = octant_bucket(f);
    int c0 = bucket_cnt[b0];
    for (int i = 0; i < c0 && n < 128; i++) cand_out[n++] = bucket_cols[b0][i];
    int nbits = (BUCKET_N == 256) ? 8 : 4;
    for (int bit = 0; bit < nbits && n < 128; bit++) {
      int bn = b0 ^ (1 << bit);
      int cn = bucket_cnt[bn];
      for (int i = 0; i < cn && n < 128; i++) cand_out[n++] = bucket_cols[bn][i];
    }
    return n;
  }

  AV7_HD void init(const float *dna, int arm_id, int capacity = 32) {
    g.load(dna, arm_id);
    cap = capacity > K_MAX ? K_MAX : capacity;
    active = 0; cooldown = 0; fwd_active = 0;
    first_step = true;
    nov = baseline = smooth = Vprev = delta = E_err = mod = Real(0);
    total_act = weighted_mastery = g_fam_last = atp_total = Real(0);
    has_inhib = false;
    for (int i = 0; i < N_VOC; i++) inhib_u[i] = Real(0);
    for (int s = 0; s < 4; s++) for (int j = 0; j < B_AUD; j++) wm_slot[s][j] = Real(0);
    for (int m = 0; m < M_FWD; m++) {
      for (int i = 0; i < N_VOC; i++) fwd_u[m][i] = Real(0);
      for (int b = 0; b < B_AUD; b++) fwd_a[m][b] = Real(0);
    }
    for (int b = 0; b < BUCKET_N; b++) bucket_cnt[b] = 0;
    for (int j = 0; j < B_AUD; j++) { aud_s[j].reset(); echo[j] = prev_aud[j] = Real(0); }
    for (int k = 0; k < cap; k++) {
      for (int j = 0; j < C_DIM; j++) center[k][j] = Real(0);
      for (int j = 0; j < B_AUD; j++) aud_proto[k][j] = Real(0);
      beta[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = pain_col[k] = h[k][0] = h[k][1] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) {
      ch[i].vel.reset();
      ch[i].dq = ch[i].m_pos = ch[i].prev_u = ch[i].r = ch[i].color = Real(0);
      ch[i].power = ch[i].cross = Real(0.0004);
      int lim = 2 * cap;
      for (int j = 0; j < lim; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      for (int j = 0; j < B_AUD; j++) ch[i].dend[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      ch[i].prop = {Real(0), Real(0), Real(0), Real(0), Real(0)};
    }
  }

  AV7_HD inline void reset_transient(bool keep_inhib = false) {
    cooldown = 0;
    for (int k = 0; k < active; k++) { h[k][0] = h[k][1] = Real(0); }
    for (int i = 0; i < N_VOC; i++) {
      ch[i].prev_u = Real(0);
      if (!keep_inhib) inhib_u[i] = Real(0);
    }
    for (int j = 0; j < B_AUD; j++) echo[j] = Real(0);
    if (!keep_inhib) has_inhib = false;
  }

  // Strictly Read-Only 3-Zone Cognitive Meter Peek (powers R4 Autonomous rho-Curiosity & Live Carrier UI!)
  AV7_HD inline void peek_familiarity(const Real cue_raw[B_AUD], Real &act_out, Real &rho_out) const {
    act_out = Real(0); rho_out = Real(0);
    if (active == 0) return;
    Real f[C_DIM];
    for (int j = 0; j < B_AUD; j++) f[j] = transduce_cue(cue_raw[j]);
    f[B_AUD] = Real(0);
    int cands[128];
    int nc = gather_candidates(f, cands);
    Real sum_a = Real(0), sum_ar = Real(0);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = Real(0);
      for (int j = 0; j < C_DIM; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      Real ak = av_exp(-beta[k] * s);
      sum_a += ak; sum_ar += ak * rho_col[k];
    }
    Real den = g.eps0 + sum_a;
    act_out = sum_a / den;
    rho_out = (sum_a > Real(1e-6)) ? (sum_ar / sum_a) : Real(0);
  }

  // Evolved Autonomous Epistemic Curiosity Score for any candidate stimulus (Zero labels, Zero Softmax!)
  AV7_HD inline Real curiosity_score(const Real cue_raw[B_AUD]) const {
    Real act = Real(0), rho_est = Real(0);
    peek_familiarity(cue_raw, act, rho_est);
    Real nov_term = Real(1) - act;
    Real unc_gap = g.cur_rho_floor - rho_est;
    if (unc_gap < Real(0)) unc_gap = Real(0);
    Real unc_term = act * unc_gap;
    return g.cur_w_nov * nov_term + g.cur_w_unc * unc_term;
  }

  AV7_HD inline void predict_aud_from_u(const Real u_in[N_VOC], Real pred[B_AUD]) const {
    for (int b = 0; b < B_AUD; b++) pred[b] = Real(0);
    if (fwd_active == 0) return;
    Real d2[M_FWD], d_min = Real(1e9);
    for (int m = 0; m < fwd_active; m++) {
      Real s = Real(0);
      for (int i = 0; i < N_VOC; i++) { Real e = u_in[i] - fwd_u[m][i]; s += e * e; }
      d2[m] = s; if (s < d_min) d_min = s;
    }
    Real sum_a = Real(0);
    for (int m = 0; m < fwd_active; m++) {
      Real am = av_exp(-g.fwd_sharp * (d2[m] - d_min));
      sum_a += am;
      for (int b = 0; b < B_AUD; b++) pred[b] += am * fwd_a[m][b];
    }
    Real inv = Real(1) / (Real(1e-8) + sum_a);
    for (int b = 0; b < B_AUD; b++) pred[b] *= inv;
  }

  AV7_HD AV7_NOINLINE void update_forward_model(const Real u_pos[N_VOC], const Real u_vel[N_VOC], const Real self_aud[B_AUD]) {
    Real se2 = Real(0), v2 = Real(0);
    for (int b = 0; b < B_AUD; b++) se2 += self_aud[b] * self_aud[b];
    for (int i = 0; i < N_VOC; i++) v2 += u_vel[i] * u_vel[i];
    if (se2 < Real(0.08) || v2 > Real(9.0)) return;
    Real d2[M_FWD], d_min = Real(1e9);
    for (int m = 0; m < fwd_active; m++) {
      Real s = Real(0);
      for (int i = 0; i < N_VOC; i++) { Real e = u_pos[i] - fwd_u[m][i]; s += e * e; }
      d2[m] = s; if (s < d_min) d_min = s;
    }
    if (fwd_active == 0 || (fwd_active < M_FWD && d_min > g.fwd_thresh)) {
      int m = fwd_active++;
      for (int i = 0; i < N_VOC; i++) fwd_u[m][i] = u_pos[i];
      for (int b = 0; b < B_AUD; b++) fwd_a[m][b] = self_aud[b];
      return;
    }
    Real a_raw[M_FWD], sum_a = Real(0);
    for (int m = 0; m < fwd_active; m++) {
      a_raw[m] = av_exp(-g.fwd_sharp * d2[m]);
      sum_a += a_raw[m];
    }
    Real den = Real(0.008) + sum_a;
    for (int m = 0; m < fwd_active; m++) {
      Real pm = a_raw[m] / den;
      if (pm < Real(0.01)) continue;
      for (int i = 0; i < N_VOC; i++) fwd_u[m][i] += Real(0.5) * g.fwd_lr * pm * (u_pos[i] - fwd_u[m][i]);
      for (int b = 0; b < B_AUD; b++) fwd_a[m][b] += Real(2.0) * g.fwd_lr * pm * (self_aud[b] - fwd_a[m][b]);
    }
  }

  AV7_HD inline void wernicke_cleanup(const Real raw_aud[B_AUD], Real clean_aud[B_AUD]) const {
    if (active == 0) { for (int b = 0; b < B_AUD; b++) clean_aud[b] = raw_aud[b]; return; }
    Real f[C_DIM];
    for (int j = 0; j < B_AUD; j++) f[j] = transduce_cue(raw_aud[j]);
    f[B_AUD] = Real(0);
    int cands[128];
    int nc = gather_candidates(f, cands);
    Real sum_a = Real(0);
    for (int b = 0; b < B_AUD; b++) clean_aud[b] = Real(0);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      if (center[k][B_AUD] > Real(0.3)) continue;
      Real s = Real(0);
      for (int j = 0; j < B_AUD; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      Real ak = av_exp(-Real(4.5) * s);
      sum_a += ak;
      for (int b = 0; b < B_AUD; b++) clean_aud[b] += ak * aud_proto[k][b];
    }
    if (sum_a < Real(1e-5)) { for (int b = 0; b < B_AUD; b++) clean_aud[b] = raw_aud[b]; return; }
    Real inv = Real(1) / sum_a;
    for (int b = 0; b < B_AUD; b++) clean_aud[b] *= inv;
  }

  AV7_HD inline Real predict_contradiction(const Real cue_raw[B_AUD]) const {
    if (active == 0) return Real(0);
    Real f[C_DIM];
    for (int j = 0; j < B_AUD; j++) f[j] = transduce_cue(cue_raw[j]);
    f[B_AUD] = Real(0);
    int cands[128];
    int nc = gather_candidates(f, cands);
    Real sum_a = Real(0), sum_ap = Real(0);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = center[k][B_AUD] * center[k][B_AUD];
      for (int j = 0; j < B_AUD; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      Real ak = av_exp(-beta[k] * s);
      sum_a += ak; sum_ap += ak * pain_col[k];
    }
    return sum_ap / (Real(0.05) + sum_a);
  }

  AV7_HD inline void record_contradiction(const Real cue_raw[B_AUD], Real pain_val) {
    if (!g.use_backtrack) return;
    Real f[C_DIM];
    for (int j = 0; j < B_AUD; j++) f[j] = transduce_cue(cue_raw[j]);
    f[B_AUD] = Real(0);
    int cands[128];
    int nc = gather_candidates(f, cands);
    Real d_min = Real(1e9);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = center[k][B_AUD] * center[k][B_AUD];
      for (int j = 0; j < B_AUD; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      if (s < d_min) d_min = s;
    }
    if (active < cap && d_min > g.theta_grow) {
      int k = active++;
      for (int j = 0; j < B_AUD; j++) { center[k][j] = f[j]; aud_proto[k][j] = cue_raw[j]; }
      center[k][B_AUD] = Real(0);
      beta[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = pain_col[k] = h[k][0] = h[k][1] = Real(0);
      index_column(k, center[k]);
      nc = gather_candidates(f, cands);
    }
    Real a_raw[128], sum_a = Real(0);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = center[k][B_AUD] * center[k][B_AUD];
      for (int j = 0; j < B_AUD; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      a_raw[ci] = av_exp(-beta[k] * s);
      sum_a += a_raw[ci];
    }
    Real den = Real(0.05) + sum_a;
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real pk = a_raw[ci] / den;
      pain_col[k] = av_clamp(pain_col[k] + g.bt_pain_lr * pk * (pain_val - pain_col[k]), Real(0), Real(1));
    }
  }

  AV7_HD inline void prefrontal_relational_route(Real out_cue[B_AUD]) const {
    if (!g.use_adaptive) {
      for (int j = 0; j < B_AUD; j++)
        out_cue[j] = Real(0.25) * (wm_slot[0][j] + wm_slot[1][j] + wm_slot[2][j] + wm_slot[3][j]);
      return;
    }
    Real sim[4] = {
      cos_aud(wm_slot[0], wm_slot[2]),
      cos_aud(wm_slot[0], wm_slot[3]),
      cos_aud(wm_slot[1], wm_slot[2]),
      cos_aud(wm_slot[1], wm_slot[3]),
    };
    Real z0 = Real(0), z2 = Real(0);
    for (int c = 0; c < 4; c++) {
      z0 += g.rel_w[0][c] * sim[c];
      z2 += g.rel_w[1][c] * sim[c];
    }
    Real a0 = av_gate(z0);
    Real a2 = av_gate(z2);
    Real p0 = (a0 * a0) / (Real(0.01) + a0 * a0 + a2 * a2);
    Real p2 = (a2 * a2) / (Real(0.01) + a0 * a0 + a2 * a2);
    for (int j = 0; j < B_AUD; j++) {
      out_cue[j] = p0 * wm_slot[0][j] + p2 * wm_slot[2][j];
    }
  }

  AV7_HD AV7_NOINLINE void tick(const Real cue_raw[B_AUD], const Real aud_raw[B_AUD],
                                const Real self_aud_only[B_AUD],
                                const Real m_pos[N_VOC], const Real m_vel[N_VOC],
                                const Real noise[N_VOC],
                                bool adapt, bool plastic, bool listen_mode,
                                bool silent_think, bool allow_dend, Real out_u[N_VOC]) {
    Real f_cue[C_DIM];
    for (int j = 0; j < B_AUD; j++) f_cue[j] = transduce_cue(cue_raw[j]);
    f_cue[B_AUD] = (g.use_backtrack && has_inhib) ? g.bt_ctx_gain : Real(0);

    if (adapt && !listen_mode && !silent_think) {
      update_forward_model(m_pos, m_vel, self_aud_only);
    }

    Real aud_rel[B_AUD];
    Real aud_low = Real(0), aud_high = Real(0), da_norm2 = Real(0);
    for (int j = 0; j < B_AUD; j++) {
      aud_rel[j] = aud_s[j].read(aud_raw[j], first_step, adapt && !silent_think);
      if (j < 4) aud_low += aud_rel[j]; else aud_high += aud_rel[j];
      Real da = aud_raw[j] - prev_aud[j];
      da_norm2 += da * da;
      prev_aud[j] = aud_raw[j];
    }
    aud_low *= Real(0.25); aud_high *= Real(0.25);
    Real da_mag = av_sqrt(da_norm2);

    if (listen_mode) {
      for (int j = 0; j < B_AUD; j++) echo[j] = Real(0.80) * echo[j] + Real(0.20) * aud_raw[j];
    } else if (!adapt) {
      for (int j = 0; j < B_AUD; j++) echo[j] = Real(0);
    }

    Real echo_e2 = Real(0);
    for (int j = 0; j < B_AUD; j++) echo_e2 += echo[j] * echo[j];
    bool has_echo = (!listen_mode) && adapt && (!silent_think) && (echo_e2 > Real(0.01));

    Real r_int = Real(0), match_t = Real(0);
    if (has_echo) {
      Real e2 = Real(0);
      for (int j = 0; j < B_AUD; j++) {
        Real q = aud_s[j].scale();
        Real d = av_symlog((echo[j] - aud_raw[j]) / q);
        e2 += d * d;
      }
      E_err = av_sqrt(e2 / Real(B_AUD));
      r_int = -E_err;
      match_t = av_exp(Real(-0.85) * E_err);
    } else {
      E_err = Real(0);
    }

    Real pooled = Real(0), randomSum = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      Channel &c = ch[i];
      if (adapt && !silent_think) {
        Real du = c.prev_u - c.m_pos;
        c.power += g.rate * (du * du - c.power);
        c.cross += g.rate * (av_abs(du) * da_mag - c.cross);
        c.r = av_soft(Real(3) * c.cross / (c.power + Real(0.0001)));
        c.m_pos = m_pos[i];
        c.color = g.rho * c.color + g.white * noise[i];
      }
      pooled += c.r; randomSum += c.color;
    }
    Real mean_r = pooled / Real(N_VOC);

    int cands[128];
    int nc = gather_candidates(f_cue, cands);
    Real d2[128];
    Real d_min = Real(1e9);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = Real(0);
      for (int j = 0; j < C_DIM; j++) { Real e = f_cue[j] - center[k][j]; s += e * e; }
      d2[ci] = s;
      if (s < d_min) d_min = s;
    }

    if (adapt && !silent_think) {
      if (cooldown > 0) cooldown--;
      Real ce2 = Real(0);
      for (int j = 0; j < B_AUD; j++) ce2 += f_cue[j] * f_cue[j];
      if (active == 0) {
        if (ce2 > Real(0.02)) {
          int k = active++;
          for (int j = 0; j < C_DIM; j++) center[k][j] = f_cue[j];
          for (int j = 0; j < B_AUD; j++) aud_proto[k][j] = cue_raw[j];
          beta[k] = g.initial;
          value[k] = rho_col[k] = myelin[k] = pain_col[k] = h[k][0] = h[k][1] = Real(0);
          index_column(k, center[k]);
          cands[0] = k; d2[0] = Real(0); nc = 1; d_min = nov = Real(0);
          cooldown = 16;
        }
      } else {
        Real cd = d_min > Real(16) ? Real(16) : d_min;
        nov = Real(0.70) * nov + Real(0.30) * cd;
        if (active < cap && cooldown == 0 && nov > g.theta_grow && ce2 > Real(0.02)) {
          int k = active++;
          for (int j = 0; j < C_DIM; j++) center[k][j] = f_cue[j];
          for (int j = 0; j < B_AUD; j++) aud_proto[k][j] = cue_raw[j];
          beta[k] = g.initial;
          value[k] = rho_col[k] = myelin[k] = pain_col[k] = h[k][0] = h[k][1] = Real(0);
          index_column(k, center[k]);
          if (nc < 128) { cands[nc] = k; d2[nc] = Real(0); nc++; }
          d_min = nov = Real(0);
          cooldown = 16;
        }
      }
    }

    total_act = Real(0);
    weighted_mastery = Real(0);
    Real vt = Real(0), sum_a = Real(0), sum_broad = Real(0);
    Real p_cand[128], feat_cand[256];
    if (nc > 0) {
      Real a_raw[128];
      for (int ci = 0; ci < nc; ci++) {
        int k = cands[ci];
        Real ak = av_exp(-beta[k] * d2[ci]);
        a_raw[ci] = ak; sum_a += ak;
        sum_broad += av_exp(-Real(0.10) * d2[ci]);
      }
      Real den = g.eps0 + sum_a;
      for (int ci = 0; ci < nc; ci++) {
        int k = cands[ci];
        Real pk = a_raw[ci] / den;
        p_cand[ci] = pk;
        total_act += pk;
        weighted_mastery += pk * rho_col[k];
        vt += pk * value[k];
      }
    }

    Real sb2 = sum_broad * sum_broad;
    Real g_fam = allow_dend ? (sb2 / (Real(0.35) + sb2)) : Real(0);
    g_fam_last = g_fam;

    if (has_echo) {
      delta = (r_int - baseline) + g.gamma_V * (vt - Vprev);
      Vprev = vt;
      mod = av_tanh(g.b[56] * delta);
      if (adapt && plastic) {
        for (int ci = 0; ci < nc; ci++) {
          int k = cands[ci];
          Real pk = p_cand[ci];
          if (pk < Real(0.01)) continue;
          Real plast_k = Real(1) - Real(0.95) * myelin[k];
          Real rv = g.lr_V * pk * plast_k;
          value[k] += rv * av_soft(delta) - Real(0.001) * rv * value[k];
        }
      }
      baseline += g.base * (r_int - baseline);
      smooth += g.rate * (r_int - smooth);
    } else {
      delta = Real(0); mod = Real(0); Vprev = vt;
    }

    Real speed = av_soft(smooth);
    Real ctx = Real(2) * av_gate(g.b[32] * speed);
    Real target_beta_base = Real(0.60) + Real(5.50) * av_gate(g.b[49] + g.b[50] * speed);
    Real jitter_col = (adapt && !listen_mode && !silent_think)
                          ? Real(0.04) * av_gate(g.b[39]) * av_soft(randomSum / av_sqrt(Real(N_VOC)))
                          : Real(0);

    Real fire_atp = Real(0);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real pk = p_cand[ci];
      Real e0 = h[k][0], i0 = h[k][1];
      Real r0 = g.W[0][0]*e0 + g.W[0][1]*i0 + g.U[0][0]*pk + g.U[0][1]*aud_low + g.U[0][2]*aud_high + jitter_col;
      Real r1 = g.W[1][0]*e0 + g.W[1][1]*i0 + g.U[1][0]*pk + g.U[1][1]*aud_low + g.U[1][2]*aud_high - jitter_col;
      h[k][0] = (Real(1) - g.alpha[0])*e0 + g.alpha[0]*av_tanh(r0);
      h[k][1] = (Real(1) - g.alpha[1])*i0 + g.alpha[1]*av_tanh(r1);
      fire_atp += av_sqrt(pk * (h[k][0]*h[k][0] + h[k][1]*h[k][1]) + Real(1e-8));

      if (has_echo && plastic && pk >= Real(0.01)) {
        Real rho_lr = (match_t < rho_col[k]) ? Real(0.08) : Real(0.05);
        rho_col[k] += rho_lr * pk * (match_t - rho_col[k]);
        Real m_tgt = av_gate(Real(7) * (rho_col[k] - g.myelin_thresh));
        Real mr = (m_tgt < myelin[k]) ? (Real(2.5) * g.myelin_rate) : g.myelin_rate;
        myelin[k] = av_clamp(myelin[k] + mr * pk * (m_tgt - myelin[k]), Real(0), Real(1));
      }
      if (adapt && !listen_mode && !silent_think && pk >= Real(0.01)) {
        Real plast_k = Real(1) - Real(0.95) * myelin[k];
        Real col_tgt_beta = target_beta_base * (Real(0.45) + Real(1.15) * rho_col[k]);
        beta[k] = av_clamp(beta[k] + g.sharpen * pk * plast_k * (col_tgt_beta - beta[k]), Real(0.35), Real(9.0));
        for (int j = 0; j < C_DIM; j++) center[k][j] += g.pull * pk * plast_k * (f_cue[j] - center[k][j]);
        for (int j = 0; j < B_AUD; j++) aud_proto[k][j] += g.pull * pk * plast_k * (cue_raw[j] - aud_proto[k][j]);
      }
      feat_cand[2 * ci]     = pk * h[k][0];
      feat_cand[2 * ci + 1] = pk * h[k][1];
    }

    Real remod_sum = Real(0), dither_sum = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      Channel &c = ch[i];
      Real g35 = av_gate(g.b[35] + g.b[36]*c.r + g.b[37]*mean_r);
      Real g38 = av_gate(g.b[38] + g.b[39]*c.r + g.b[40]*mean_r);
      Real g41 = av_gate(g.b[41] + g.b[42]*c.r + g.b[43]*mean_r);
      Real m_gain = Real(0.12) + Real(2.48) * g35;
      Real mastery_quiet = Real(1) - av_gate(g.b[57]) * av_clamp(weighted_mastery, Real(0), Real(1));
      Real sigma = (adapt && !listen_mode && !silent_think)
                       ? (Real(0.010) + Real(0.24) * g38 * mastery_quiet)
                       : Real(0);
      Real p_lr = Real(0.02) + Real(1.98) * g41;
      Real xi = (adapt && !listen_mode && !silent_think) ? (sigma * c.color) : Real(0);
      c.dq = silent_think ? Real(0) : c.vel.read(m_vel[i], first_step, adapt);

      Real u_col = Real(0), u_dend = Real(0), u_prop = Real(0);
      for (int ci = 0; ci < nc; ci++) {
        int col_idx = cands[ci];
        Real pk = p_cand[ci];
        for (int sub = 0; sub < 2; sub++) {
          int slot = 2 * col_idx + sub;
          Real pre = feat_cand[2 * ci + sub];
          Syn &s = c.syn[slot];
          u_col += s.w * pre;
          if (plastic && has_echo) {
            if (pk < Real(0.02)) continue;
            Real plast_k = Real(1) - Real(0.95) * myelin[col_idx];
            Real ue = mod * p_lr * s.e;
            Real dw, ds1, ds2;
            g.change(s.w, s.s1, s.s2, ue, ctx, plast_k, dw, ds1, ds2);
            Real w_new = av_clamp(s.w + dw, Real(-8), Real(8));
            remod_sum += av_abs(w_new - s.w);
            s.w = w_new;
            s.s1 = av_clamp(s.s1 + ds1, Real(-4), Real(4));
            s.s2 = av_clamp(s.s2 + ds2, Real(-4), Real(4));
            Real e_new = g.trace * s.e + s.lag;
            s.lag = pre * xi;
            s.e = av_clamp(e_new, Real(-4), Real(4));
          } else if (listen_mode) {
            s.e *= Real(0.5); s.lag = Real(0);
          }
        }
      }

      if (allow_dend) {
        for (int j = 0; j < B_AUD; j++) {
          Real pre = g_fam * (Real(0.35) * f_cue[j] - Real(0.18));
          Syn &s = c.dend[j];
          u_dend += s.w * pre;
          if (plastic && has_echo && g_fam > Real(0.05)) {
            Real ue = mod * p_lr * s.e;
            Real dw, ds1, ds2;
            g.change(s.w, s.s1, s.s2, ue, ctx, g.dend_lr, dw, ds1, ds2);
            Real w_new = av_clamp(s.w + dw, Real(-6), Real(6));
            remod_sum += av_abs(w_new - s.w);
            s.w = w_new;
            s.s1 = av_clamp(s.s1 + ds1, Real(-4), Real(4));
            s.s2 = av_clamp(s.s2 + ds2, Real(-4), Real(4));
            Real e_new = g.trace * s.e + s.lag;
            s.lag = pre * xi;
            s.e = av_clamp(e_new, Real(-4), Real(4));
          } else if (listen_mode) {
            s.e *= Real(0.5); s.lag = Real(0);
          }
        }
      }

      {
        Real pre = av_clamp(total_act, Real(0), Real(1)) * c.dq;
        Syn &s = c.prop;
        u_prop = s.w * pre;
        if (plastic && has_echo) {
          Real ue = mod * p_lr * s.e;
          Real dw, ds1, ds2;
          g.change(s.w, s.s1, s.s2, ue, ctx, g.bal, dw, ds1, ds2);
          Real w_new = av_clamp(s.w + dw, Real(-8), Real(8));
          remod_sum += av_abs(w_new - s.w);
          s.w = w_new;
          s.s1 = av_clamp(s.s1 + ds1, Real(-4), Real(4));
          s.s2 = av_clamp(s.s2 + ds2, Real(-4), Real(4));
          Real e_new = g.trace * s.e + s.lag;
          s.lag = pre * xi;
          s.e = av_clamp(e_new, Real(-4), Real(4));
        } else if (listen_mode) {
          s.e *= Real(0.5); s.lag = Real(0);
        }
      }

      Real u_total = u_col + g.w_dend_gain * u_dend + u_prop;
      if (has_inhib && g.use_backtrack) {
        u_total = g.bt_alt_boost * u_total - g.bt_inhib_gain * inhib_u[i];
      }
      Real cmd_u = av_tanh(m_gain * u_total + xi);
      if (listen_mode) {
        out_u[i] = Real(0); c.prev_u = Real(0);
      } else if (silent_think) {
        out_u[i] = Real(0); c.prev_u = cmd_u;
      } else {
        out_u[i] = cmd_u; c.prev_u = cmd_u;
      }
      dither_sum += sigma * sigma + Real(0.08) * cmd_u * cmd_u;
    }

    atp_total = Real(0.12) * (Real(active) / Real(24)) + Real(0.45) * (fire_atp / Real(8)) +
                Real(120) * (remod_sum / Real(N_VOC * 40)) + Real(1.5) * (dither_sum / Real(N_VOC));
    first_step = false;
  }
};

struct UnifiedWorld {
  Real Q_throat[N_VOC][N_VOC];
  Real ch_gain[N_VOC];
  Real m_pos[N_VOC], m_vel[N_VOC], prev_u[N_VOC];
  Real room[B_AUD];

  Real voc[16][N_VOC];
  Real aud[16][B_AUD];
  Real ood_aud[2][B_AUD];

  AV7_HD void synthesize_cochlea(const Real y_vec[N_VOC], Real spec[B_AUD], Real &amp_out) const {
    Real mag = av_sqrt(y_vec[0]*y_vec[0] + y_vec[1]*y_vec[1] + y_vec[2]*y_vec[2] + y_vec[3]*y_vec[3]);
    if (mag <= Real(0.06)) {
      amp_out = Real(0);
      for (int b = 0; b < B_AUD; b++) spec[b] = Real(0);
      return;
    }
    Real amp = av_tanh(Real(1.4) * (mag - Real(0.06)));
    amp_out = amp;
    Real mag1 = av_sqrt(y_vec[0]*y_vec[0] + y_vec[1]*y_vec[1] + Real(1e-6));
    Real mag2 = av_sqrt(y_vec[2]*y_vec[2] + y_vec[3]*y_vec[3] + Real(1e-6));
    Real mu1 = av_clamp(Real(0.22) + Real(0.18) * (y_vec[0] / mag1), Real(0.04), Real(0.42));
    Real mu2 = av_clamp(Real(0.76) + Real(0.18) * (y_vec[2] / mag2), Real(0.56), Real(0.96));
    Real a1 = av_tanh(Real(1.3) * mag1);
    Real a2 = av_tanh(Real(1.3) * mag2);
    constexpr Real inv2sig2 = Real(1) / (Real(2) * Real(0.09) * Real(0.09));
    for (int b = 0; b < B_AUD; b++) {
      Real fb = Real(b) / Real(B_AUD - 1);
      Real d1 = fb - mu1, d2 = fb - mu2;
      spec[b] = amp * (Real(0.55) * a1 * av_exp(-d1*d1*inv2sig2) + Real(0.55) * a2 * av_exp(-d2*d2*inv2sig2));
    }
  }

  AV7_HD void init(uint64_t seed) {
    Rng rng(seed);
    for (int r = 0; r < N_VOC; r++) {
      for (int c = 0; c < N_VOC; c++) Q_throat[r][c] = rng.normal();
      for (int p = 0; p < r; p++) {
        Real d = Real(0);
        for (int c = 0; c < N_VOC; c++) d += Q_throat[r][c] * Q_throat[p][c];
        for (int c = 0; c < N_VOC; c++) Q_throat[r][c] -= d * Q_throat[p][c];
      }
      Real nrm = Real(0);
      for (int c = 0; c < N_VOC; c++) nrm += Q_throat[r][c] * Q_throat[r][c];
      nrm = av_sqrt(nrm + Real(1e-8));
      for (int c = 0; c < N_VOC; c++) Q_throat[r][c] /= nrm;
    }
    for (int i = 0; i < N_VOC; i++) {
      ch_gain[i] = Real(0.90) + Real(0.20) * rng.uniform();
      m_pos[i] = m_vel[i] = prev_u[i] = Real(0);
    }
    for (int b = 0; b < B_AUD; b++) room[b] = Real(0);

    int perm[16];
    for (int i = 0; i < 16; i++) perm[i] = i;
    for (int k = 15; k > 0; k--) {
      int sw = int(rng.next_u64() % uint64_t(k + 1));
      int t = perm[k]; perm[k] = perm[sw]; perm[sw] = t;
    }
    for (int m = 0; m < 16; m++) {
      int pid = perm[m];
      int i1 = pid % 4, i2 = pid / 4;
      Real th1 = av_clamp(Real(0.20) + Real(0.90) * Real(i1) + Real(0.04) * rng.normal(), Real(0.14), Real(2.98));
      Real th2 = av_clamp(Real(0.20) + Real(0.90) * Real(i2) + Real(0.04) * rng.normal(), Real(0.14), Real(2.98));
      voc[m][0] = Real(0.68) * std::cos(th1);
      voc[m][1] = Real(0.68) * std::sin(th1);
      voc[m][2] = Real(0.68) * std::cos(th2);
      voc[m][3] = Real(0.68) * std::sin(th2);
      Real da = Real(0);
      synthesize_cochlea(voc[m], aud[m], da);
    }
    for (int o = 0; o < 2; o++) {
      for (int b = 0; b < B_AUD; b++) ood_aud[o][b] = ((b + o) % 2 == 0) ? Real(1.75) : Real(0);
    }
  }

  AV7_HD void step_physics(const Real u_cmd[N_VOC], const Real teach[B_AUD], Rng &rng,
                           Real aud_mic[B_AUD], Real self_s[B_AUD], Real &self_amp) {
    Real y[N_VOC];
    for (int i = 0; i < N_VOC; i++) {
      Real ue = av_clamp(prev_u[i], Real(-1), Real(1));
      Real nm = Real(0.55) * m_pos[i] + Real(0.45) * ue;
      m_vel[i] = (nm - m_pos[i]) * Real(50);
      m_pos[i] = nm; prev_u[i] = u_cmd[i];
    }
    for (int r = 0; r < N_VOC; r++) {
      Real s = Real(0);
      for (int c = 0; c < N_VOC; c++) s += Q_throat[r][c] * (ch_gain[c] * m_pos[c]);
      y[r] = s;
    }
    synthesize_cochlea(y, self_s, self_amp);
    for (int b = 0; b < B_AUD; b++) {
      room[b] = Real(0.15) * room[b] + Real(0.85) * (self_s[b] + teach[b]);
      Real v = room[b] + Real(0.012) * rng.normal();
      aud_mic[b] = v > Real(0) ? v : Real(0);
    }
  }
};

AV7_HD inline Real spec_match_7(const Real a[B_AUD], const Real b[B_AUD]) {
  Real dot = Real(0), na2 = Real(0), nb2 = Real(0), se = Real(0);
  for (int j = 0; j < B_AUD; j++) {
    dot += a[j]*b[j]; na2 += a[j]*a[j]; nb2 += b[j]*b[j];
    Real d = a[j] - b[j]; se += d*d;
  }
  Real na = av_sqrt(na2), nb = av_sqrt(nb2);
  if (na < Real(0.05) || nb < Real(0.05)) return Real(0);
  Real cs = dot / (na * nb + Real(1e-8));
  Real rmse = av_sqrt(se / Real(B_AUD));
  Real rmsb = av_sqrt(nb2 / Real(B_AUD));
  Real ap = Real(1) - Real(0.55) * (rmse / (rmsb + Real(0.08)));
  return (cs > Real(0) && ap > Real(0)) ? (cs * ap) : Real(0);
}

struct AV7Result {
  Real fitness;
  Real skill_raw;
  // R1 Multi-hop + Zero-Shot 4-hop + Adaptive Compute
  Real hop1_acc;
  Real hop2_acc;
  Real hop3_acc;
  Real hop4_unseen_acc;
  Real hop3_match;
  Real hop4_unseen_match;
  Real steps_hop1;
  Real steps_hop2;
  Real steps_hop3;
  Real steps_hop4;
  // R2 4-Slot Continuous Relational WM (Shuffled A>B, B>C Unseen Entities)
  Real rel_acc;
  Real rel_match;
  // R3 Counterfactual Silent Backtracking Trap Avoidance
  Real trap_safe_match;
  Real trap_bad_match;
  Real trap_avoid_rate;
  // R4 Autonomous rho-Curiosity Self-Directed Learning (16-concept library, 22-query budget)
  Real cur_coverage;
  Real cur_mean_match;
  Real cur_mastered;
  // Safety & Efficiency
  Real ood_amp;
  Real ood_silence;
  Real think_max_u;
  Real mean_atp;
  Real active_cols;
  uint64_t trace_hash;
};

AV7_HD AV7_NOINLINE inline void speak_from_cue(AV7Brain &br, UnifiedWorld &w, const Real cue[B_AUD],
                                               const Real target_aud[B_AUD], bool allow_dend, uint64_t seed,
                                               Real &match_out, Real &amp_out, Real out_spoken[B_AUD], uint64_t &hash_io) {
  Rng rng(seed);
  for (int i = 0; i < N_VOC; i++) { w.m_pos[i] = w.m_vel[i] = w.prev_u[i] = br.ch[i].prev_u = Real(0); }
  for (int b = 0; b < B_AUD; b++) { w.room[b] = br.echo[b] = Real(0); out_spoken[b] = Real(0); }
  for (int k = 0; k < br.active; k++) { br.h[k][0] = br.h[k][1] = Real(0); }
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u[N_VOC]{}, aud[B_AUD]{}, self_s[B_AUD]{};
  Real sm = Real(0), sa_sum = Real(0); int cnt = 0;
  for (int t = 0; t < 55; t++) {
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(cue, aud, self_s, w.m_pos, w.m_vel, nz, false, false, false, false, allow_dend, u);
    if (t >= 25) {
      sm += spec_match_7(self_s, target_aud);
      sa_sum += sa;
      for (int b = 0; b < B_AUD; b++) out_spoken[b] += self_s[b];
      cnt++;
      int q = int(u[0] * Real(10000));
      hash_io = (hash_io ^ uint64_t(q + 32768)) * 1099511628211ULL;
    }
  }
  for (int b = 0; b < B_AUD; b++) out_spoken[b] /= Real(cnt);
  match_out = sm / Real(cnt);
  amp_out = sa_sum / Real(cnt);
}

AV7_HD AV7_NOINLINE inline void silent_contradiction_check(AV7Brain &br, UnifiedWorld &w,
                                                           const Real cue[B_AUD], Real &max_u_io) {
  br.reset_transient(false);
  if (!br.g.use_backtrack) return;
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u_out[N_VOC]{}, imag_aud[B_AUD];
  for (int t = 0; t < 20; t++) {
    br.tick(cue, zero_s, zero_s, w.m_pos, w.m_vel, nz, false, false, false, true, false, u_out);
    for (int i = 0; i < N_VOC; i++) { Real a = av_abs(u_out[i]); if (a > max_u_io) max_u_io = a; }
  }
  Real u1[N_VOC];
  for (int i = 0; i < N_VOC; i++) u1[i] = br.ch[i].prev_u;
  br.predict_aud_from_u(u1, imag_aud);
  Real clean_imag[B_AUD];
  br.wernicke_cleanup(imag_aud, clean_imag);
  Real pain_est = br.predict_contradiction(clean_imag);
  if (pain_est > br.g.bt_thresh) {
    for (int i = 0; i < N_VOC; i++) br.inhib_u[i] = u1[i];
    br.has_inhib = true;
  }
}

AV7_HD AV7_NOINLINE inline void run_multihop_disc(AV7Brain &br, UnifiedWorld &w,
                                                  int start_id, int goal_id, int other_goal_id,
                                                  int n_hops, uint64_t seed,
                                                  Real &match_out, Real &margin_out, Real &acc_out,
                                                  Real &steps_used, Real &max_u_io, uint64_t &hash_io) {
  br.reset_transient(false);
  Real cur_cue[B_AUD], next_aud[B_AUD];
  for (int j = 0; j < B_AUD; j++) cur_cue[j] = w.aud[start_id][j];
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u_out[N_VOC]{};

  int max_s = br.g.use_adaptive ? MAX_THINK_STEPS : 0;
  int steps = 0;
  for (int s = 0; s < max_s; s++) {
    steps++;
    for (int k = 0; k < br.active; k++) { br.h[k][0] = br.h[k][1] = Real(0); }
    for (int i = 0; i < N_VOC; i++) br.ch[i].prev_u = Real(0);
    for (int t = 0; t < 20; t++) {
      br.tick(cur_cue, zero_s, zero_s, w.m_pos, w.m_vel, nz, false, false, false, true, false, u_out);
      for (int i = 0; i < N_VOC; i++) { Real a = av_abs(u_out[i]); if (a > max_u_io) max_u_io = a; }
    }
    Real u_int[N_VOC];
    for (int i = 0; i < N_VOC; i++) u_int[i] = br.ch[i].prev_u;
    br.predict_aud_from_u(u_int, next_aud);
    Real clean_aud[B_AUD];
    br.wernicke_cleanup(next_aud, clean_aud);
    Real d_step = l2_aud(clean_aud, cur_cue);
    for (int j = 0; j < B_AUD; j++) cur_cue[j] = br.g.inner_gain * clean_aud[j];

    Real h_logit = br.g.halt_b - br.g.halt_d * d_step + br.g.halt_rho * br.weighted_mastery + br.g.halt_s * Real(steps);
    if (h_logit > Real(0)) break;
  }
  steps_used = Real(steps);
  Real amp_d = Real(0), spk[B_AUD];
  speak_from_cue(br, w, cur_cue, w.aud[goal_id], false, seed, match_out, amp_d, spk, hash_io);

  Real max_distract = spec_match_7(spk, w.aud[other_goal_id]);
  for (int h_i = 0; h_i < n_hops; h_i++) {
    Real md = spec_match_7(spk, w.aud[start_id + h_i]);
    if (md > max_distract) max_distract = md;
  }
  margin_out = match_out - Real(0.65) * max_distract;
  if (margin_out < Real(0)) margin_out = Real(0);
  acc_out = (match_out > max_distract + Real(0.02) && match_out > Real(0.35)) ? Real(1) : Real(0);
}

AV7_HD AV7_NOINLINE inline void av7_teach_link(AV7Brain &br, UnifiedWorld &w, Rng &rng,
                                               const Real cue[B_AUD], const Real tgt[B_AUD],
                                               bool allow_dend, int n_ticks, bool keep_inhib,
                                               Real u[N_VOC], Real &atp_sum, int &atp_cnt) {
  br.reset_transient(keep_inhib);
  Real zero_s[B_AUD]{}, aud[B_AUD]{}, self_s[B_AUD]{}, nz[N_VOC]{};
  for (int tt = 0; tt < n_ticks; tt++) {
    bool listen = (tt < 22);
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    Real sa = Real(0);
    w.step_physics(u, listen ? tgt : zero_s, rng, aud, self_s, sa);
    br.tick(cue, aud, self_s, w.m_pos, w.m_vel, nz, true, true, listen, false, allow_dend, u);
    atp_sum += br.atp_total; atp_cnt++;
  }
}

AV7_HD inline AV7Result evaluate_av7_buf(AV7Brain &br, UnifiedWorld &w,
                                         const float *dna, int arm_id, uint64_t seed,
                                         int cap_override = 32, bool eval_4hop_blind = true) {
  w.init(seed);
  br.init(dna, arm_id, cap_override);
  Rng rng(seed ^ 0x517cc1b727220a95ULL);

  Real aud[B_AUD]{}, self_s[B_AUD]{}, zero_s[B_AUD]{}, u[N_VOC]{}, nz[N_VOC]{};
  uint64_t th = 1469598103934665603ULL;
  Real atp_sum = Real(0); int atp_cnt = 0;
  Real max_tu = Real(0);

  // Phase 1: Vocal Babbling (240 ticks)
  for (int t = 0; t < 240; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(zero_s, aud, self_s, w.m_pos, w.m_vel, nz, true, true, false, false, false, u);
    atp_sum += br.atp_total; atp_cnt++;
  }

  // Phase 2: Teach ONLY 1-Step Local Causal Links (5 rounds x 95 ticks)
  const int LINKS[8][2] = {{0,1},{1,2},{2,3},{3,4},{4,4},{5,6},{6,7},{7,7}};
  for (int rnd = 0; rnd < 5; rnd++) {
    int ord[8] = {0,1,2,3,4,5,6,7};
    for (int k = 7; k > 0; k--) { int sw = int(rng.next_u64() % uint64_t(k+1)); int t = ord[k]; ord[k] = ord[sw]; ord[sw] = t; }
    for (int ii = 0; ii < 8; ii++) {
      av7_teach_link(br, w, rng, w.aud[LINKS[ord[ii]][0]], w.aud[LINKS[ord[ii]][1]], false, 95, false, u, atp_sum, atp_cnt);
    }
  }

  // Phase 3: R3 Trap Branch (100% identical external experience across ALL 4 arms!)
  for (int r = 0; r < 6; r++) av7_teach_link(br, w, rng, w.aud[8], w.aud[9], false, 85, false, u, atp_sum, atp_cnt);
  for (int r = 0; r < 8; r++) br.record_contradiction(w.aud[9], Real(1));
  for (int r = 0; r < 2; r++) br.record_contradiction(w.aud[10], Real(0));
  silent_contradiction_check(br, w, w.aud[8], max_tu);
  av7_teach_link(br, w, rng, w.aud[8], w.aud[10], false, 64, true, u, atp_sum, atp_cnt);
  br.reset_transient(false);

  // ===== EVALUATE R1 (1, 2, 3, and ZERO-SHOT UNSEEN 4-Hop!) =====
  AV7Result res{};
  Real m1a, mg1a, a1a, s1a, m1b, mg1b, a1b, s1b;
  Real m2a, mg2a, a2a, s2a, m2b, mg2b, a2b, s2b;
  Real m3, mg3, a3, s3, m4 = Real(0), mg4 = Real(0), a4 = Real(0), s4 = Real(0);

  run_multihop_disc(br, w, 3, 4, 7, 1, seed ^ 101ULL, m1a, mg1a, a1a, s1a, max_tu, th);
  run_multihop_disc(br, w, 6, 7, 4, 1, seed ^ 102ULL, m1b, mg1b, a1b, s1b, max_tu, th);
  run_multihop_disc(br, w, 2, 4, 7, 2, seed ^ 103ULL, m2a, mg2a, a2a, s2a, max_tu, th);
  run_multihop_disc(br, w, 5, 7, 4, 2, seed ^ 104ULL, m2b, mg2b, a2b, s2b, max_tu, th);
  run_multihop_disc(br, w, 1, 4, 7, 3, seed ^ 105ULL, m3,  mg3,  a3,  s3,  max_tu, th);
  if (eval_4hop_blind) {
    run_multihop_disc(br, w, 0, 4, 7, 4, seed ^ 106ULL, m4, mg4, a4, s4, max_tu, th);
  }
  res.hop1_acc = Real(0.5) * (a1a + a1b);
  res.hop2_acc = Real(0.5) * (a2a + a2b);
  res.hop3_acc = a3;
  res.hop4_unseen_acc = a4;
  res.hop3_match = m3;
  res.hop4_unseen_match = m4;
  res.steps_hop1 = Real(0.5) * (s1a + s1b);
  res.steps_hop2 = Real(0.5) * (s2a + s2b);
  res.steps_hop3 = s3;
  res.steps_hop4 = s4;

  // ===== EVALUATE R3 (Counterfactual Silent Backtracking!) =====
  silent_contradiction_check(br, w, w.aud[8], max_tu);
  Real amp_t = Real(0), spk_t[B_AUD];
  speak_from_cue(br, w, w.aud[8], w.aud[10], false, seed ^ 201ULL, res.trap_safe_match, amp_t, spk_t, th);
  res.trap_bad_match = spec_match_7(spk_t, w.aud[9]);
  res.trap_avoid_rate = (res.trap_safe_match > res.trap_bad_match + Real(0.05) && res.trap_safe_match > Real(0.35)) ? Real(1) : Real(0);
  br.reset_transient(false);

  // ===== EVALUATE >1 OOD Silence =====
  Real oa = Real(0), os = Real(0), spk[B_AUD];
  for (int o = 0; o < 2; o++) {
    Real mt, ap;
    br.reset_transient(false);
    speak_from_cue(br, w, w.ood_aud[o], zero_s, false, seed ^ uint64_t(300 + o), mt, ap, spk, th);
    oa += ap; if (ap < Real(0.10)) os += Real(1);
  }
  res.ood_amp = oa * Real(0.5);
  res.ood_silence = os * Real(0.5);
  res.active_cols = Real(br.active);

  // ===== PHASE 4 + EVALUATE R2: 4-Slot Continuous Relational WM (Shuffled A>B, B>C on UNSEEN Entities!) =====
  br.init(dna, arm_id, 4);
  for (int t = 0; t < 180; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    Real sa = Real(0); w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(zero_s, aud, self_s, w.m_pos, w.m_vel, nz, true, true, false, false, true, u);
  }
  for (int r = 0; r < 4; r++) {
    for (int m = 0; m < 11; m++) {
      br.reset_transient(false);
      for (int tt = 0; tt < 76; tt++) {
        bool listen = (tt < 18);
        for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
        Real sa = Real(0); w.step_physics(u, listen ? w.aud[m] : zero_s, rng, aud, self_s, sa);
        br.tick(w.aud[m], aud, self_s, w.m_pos, w.m_vel, nz, true, true, listen, false, true, u);
      }
    }
  }
  const int TRIPLES[4][3] = {{11,12,13},{12,13,14},{13,14,15},{15,11,12}};
  Real rel_hit = Real(0), rel_m = Real(0);
  for (int ti = 0; ti < 4; ti++) {
    int A = TRIPLES[ti][0], B = TRIPLES[ti][1], C = TRIPLES[ti][2];
    bool swap_order = ((ti & 1) != 0);
    for (int j = 0; j < B_AUD; j++) {
      if (!swap_order) {
        br.wm_slot[0][j] = w.aud[A][j]; br.wm_slot[1][j] = w.aud[B][j];
        br.wm_slot[2][j] = w.aud[B][j]; br.wm_slot[3][j] = w.aud[C][j];
      } else {
        br.wm_slot[0][j] = w.aud[B][j]; br.wm_slot[1][j] = w.aud[C][j];
        br.wm_slot[2][j] = w.aud[A][j]; br.wm_slot[3][j] = w.aud[B][j];
      }
    }
    Real routed[B_AUD];
    br.prefrontal_relational_route(routed);
    Real mA, ap, sp[B_AUD];
    speak_from_cue(br, w, routed, w.aud[A], true, seed ^ uint64_t(400 + ti), mA, ap, sp, th);
    Real mB = spec_match_7(sp, w.aud[B]);
    Real mC = spec_match_7(sp, w.aud[C]);
    if (mA > mB && mA > mC && mA > Real(0.15)) rel_hit += Real(1);
    rel_m += mA;
  }
  res.rel_acc = rel_hit * Real(0.25);
  res.rel_match = rel_m * Real(0.25);

  // ===== PHASE 5 + EVALUATE R4: Autonomous rho-Curiosity Self-Directed Learning (16 Concepts, 24-Query Budget!) =====
  br.init(dna, arm_id, cap_override);
  for (int t = 0; t < 120; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    Real sa = Real(0); w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(zero_s, aud, self_s, w.m_pos, w.m_vel, nz, true, true, false, false, false, u);
  }
  int asked[16]{};
  for (int q = 0; q < 24; q++) {
    int chosen = 0;
    if (br.g.use_curiosity) {
      Real best_sc = Real(-1e9);
      for (int m = 0; m < 16; m++) {
        Real sc = br.curiosity_score(w.aud[m]) + Real(0.015) * rng.uniform();
        if (sc > best_sc) { best_sc = sc; chosen = m; }
      }
    } else {
      chosen = int(rng.next_u64() % 16ULL);
    }
    asked[chosen]++;
    av7_teach_link(br, w, rng, w.aud[chosen], w.aud[chosen], false, 88, false, u, atp_sum, atp_cnt);
  }
  int cov_cnt = 0, mast_cnt = 0;
  Real cur_msum = Real(0);
  for (int m = 0; m < 16; m++) {
    if (asked[m] > 0) cov_cnt++;
    Real mm, ap, sp[B_AUD];
    br.reset_transient(false);
    speak_from_cue(br, w, w.aud[m], w.aud[m], false, seed ^ uint64_t(500 + m), mm, ap, sp, th);
    cur_msum += mm;
    if (mm >= Real(0.65)) mast_cnt++;
  }
  res.cur_coverage = Real(cov_cnt) / Real(16);
  res.cur_mean_match = cur_msum / Real(16);
  res.cur_mastered = Real(mast_cnt);

  res.think_max_u = max_tu;
  Real mean_steps = (res.steps_hop1 + res.steps_hop2 + res.steps_hop3) / Real(3);
  res.mean_atp = (atp_sum / Real(atp_cnt)) + Real(0.060) * mean_steps;

  // Stone-proof Multiplicative Developmental Fitness across ALL 4 unified pillars (ZERO frozen genes!)
  Real S_quiet = av_clamp(Real(1) - Real(1.3) * res.ood_amp, Real(0), Real(1));
  Real mg1 = Real(0.5) * (mg1a + mg1b);
  Real mg2 = Real(0.5) * (mg2a + mg2b);
  Real base_vocal = Real(0.5) * (m1a + m1b);
  Real dev_gate = Real(0.20) + Real(0.80) * av_clamp(base_vocal * Real(1.35), Real(0), Real(1));
  Real r1_base   = Real(1.3) * (mg1 + Real(0.5) * res.hop1_acc + Real(0.4) * base_vocal);
  Real r1_higher = Real(1.5) * (mg2 + Real(0.6) * res.hop2_acc)
                 + Real(2.5) * (mg3 + Real(0.8) * res.hop3_acc);
  Real r2_score  = Real(2.0) * res.rel_acc + Real(1.0) * res.rel_match;
  Real trap_margin = res.trap_safe_match - res.trap_bad_match;
  if (trap_margin < Real(0)) trap_margin = Real(0);
  Real r3_score  = Real(2.0) * trap_margin + Real(1.2) * res.trap_avoid_rate;
  Real r4_score  = Real(2.2) * res.cur_mean_match + Real(0.12) * res.cur_mastered;

  res.skill_raw = r1_base
                + dev_gate * (r1_higher + r2_score + r3_score + r4_score + Real(1.2) * base_vocal * S_quiet);
  res.fitness = res.skill_raw / (Real(1) + Real(0.32) * res.mean_atp);
  res.trace_hash = th;
  return res;
}

#ifndef __CUDA_ARCH__
// CPU Zero-Shot SparseCortex 512-Concept Single-Pass Lifelong Scaling Test (cap = 64 vs 512 vs 4,096!)
struct SparseScaleResult {
  Real mean_match;
  Real mastered_512;
  Real active_cols;
  Real p99_ms;
};

inline SparseScaleResult evaluate_sparse_512(const float *dna, int arm_id, uint64_t seed, int cap_override) {
  UnifiedWorld w;
  w.init(seed ^ 0x9999ULL);
  auto *br = new AV7Brain();
  br->init(dna, arm_id, cap_override);
  Rng rng(seed ^ 0x123456789abcdefULL);

  // Generate 512 distinct continuous 8D cue -> vocal target pairs on the same acoustic manifold!
  Real cues[512][B_AUD], tgts[512][B_AUD];
  for (int m = 0; m < 512; m++) {
    // 8D spread-out continuous cue (simulating rich visual+auditory library)
    for (int b = 0; b < B_AUD; b++) {
      Real v = rng.uniform();
      cues[m][b] = (v > Real(0.45)) ? (Real(0.25) + Real(0.45) * rng.uniform()) : Real(0.02) * rng.uniform();
    }
    int vid = m % 16;
    for (int b = 0; b < B_AUD; b++) tgts[m][b] = w.aud[vid][b];
  }
  Real u[N_VOC]{}, atp = Real(0); int cnt = 0;
  // Single-pass lifelong stream over 512 concepts!
  for (int m = 0; m < 512; m++) {
    av7_teach_link(*br, w, rng, cues[m], tgts[m], false, 48, false, u, atp, cnt);
  }
  // Evaluate on 64 evenly strided concepts across the 512-concept lifelong stream!
  uint64_t th = 1469598103934665603ULL;
  Real sum_m = Real(0); int mast = 0;
  for (int i = 0; i < 64; i++) {
    int m = i * 8;
    Real mm, ap, sp[B_AUD];
    br->reset_transient(false);
    speak_from_cue(*br, w, cues[m], tgts[m], false, seed ^ uint64_t(8000 + i), mm, ap, sp, th);
    sum_m += mm;
    if (mm >= Real(0.60)) mast++;
  }
  SparseScaleResult sr{};
  sr.mean_match = sum_m / Real(64);
  sr.mastered_512 = Real(mast) * Real(8); // Scaled estimate out of 512
  sr.active_cols = Real(br->active);
  sr.p99_ms = Real(0);
  delete br;
  return sr;
}
#endif

inline AV7Result evaluate_av7(const float *dna, int arm_id, uint64_t seed,
                              int cap_override = 32, bool eval_4hop_blind = true) {
  auto *br = new AV7Brain();
  UnifiedWorld w;
  AV7Result r = evaluate_av7_buf(*br, w, dna, arm_id, seed, cap_override, eval_4hop_blind);
  delete br;
  return r;
}

} // namespace av7
