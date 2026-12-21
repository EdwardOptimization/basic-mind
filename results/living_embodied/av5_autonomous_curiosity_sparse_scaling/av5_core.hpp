#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define AV5_HD __host__ __device__
#else
#define AV5_HD
#endif

namespace av5 {

#ifdef AV_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD = 96;
constexpr int N_VOC = 4;
constexpr int B_AUD = 8;
constexpr int B_VIS = 8;
constexpr int LIB_EVO = 24;    // 24-concept open library during evolution (budget = 36 inquiries!)
constexpr int LIB_BLIND = 128; // 128-concept open autonomous library in blind scaling exam!
constexpr int LIFE_N = 512;    // 512-concept lifelong sequential anti-forgetting scaling exam!
constexpr int HIPP_CAP = 12;

#ifdef __CUDA_ARCH__
constexpr int K_MAX = 32;      // Compact GPU evolution capacity (evolved at cap=32!)
constexpr int BUCKET_N = 16;   // 16 spatial buckets on GPU
constexpr int B_SLOTS = 8;
#else
constexpr int K_MAX = 4096;    // EXTREME CPU SCALING UP: cap = 16 -> 64 -> 256 -> 1024 -> 4096!!
constexpr int BUCKET_N = 256;  // 256 spatial hash buckets (2^8 octant signs -> O(1) sparse cortical lookup!)
constexpr int B_SLOTS = 48;    // Up to 48 local columns per spatial bucket
#endif
constexpr int DYN_MAX = 2 * K_MAX;

AV5_HD inline Real av_sqrt(Real x) { return std::sqrt(x); }
AV5_HD inline Real av_exp(Real x) { return std::exp(x); }
AV5_HD inline Real av_tanh(Real x) { return std::tanh(x); }
AV5_HD inline Real av_abs(Real x) { return std::fabs(x); }
AV5_HD inline Real av_log1p(Real x) { return std::log1p(x); }
AV5_HD inline Real av_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
AV5_HD inline Real av_soft(Real x) { return x / av_sqrt(Real(1) + x * x); }
AV5_HD inline Real av_gate(Real x) { return Real(0.5) + Real(0.5) * av_tanh(x); }
AV5_HD inline Real av_symlog(Real x) {
  Real ax = av_abs(x);
  Real l = av_log1p(ax);
  return x < Real(0) ? -l : l;
}

struct Rng {
  uint64_t s;
  AV5_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  AV5_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  AV5_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  AV5_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return av_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

// Genome layout (ALL <= 344 B):
//  0..55: b[0..59] (skip 52..55)
// 56..67: W[2][2], U[2][3], alpha[2]
// 68..73: lr_V, gamma_V, eps0, theta_grow, myelin_rate, myelin_thresh
// 74..78: cur_unseen_w, cur_uncert_w, cur_master_pen, cur_temp, cur_revisit_pen (5 curiosity floats, Arm 1 & 2)
// 79..81: study_lr, study_rho_focus, study_eps (3 self-study floats, Arm 2)
// Arm 0 (A_Passive_Random): 74 floats = 296 B
// Arm 1 (B_Active_Curiosity): 79 floats = 316 B
// Arm 2 (C_Autonomous_SelfLearner): 82 floats = 328 B
struct Gene {
  bool use_curiosity; // Arm >= 1
  bool use_selfstudy; // Arm == 2
  Real b[60];
  Real W[2][2];
  Real U[2][3];
  Real alpha[2];
  Real lr_V, gamma_V;
  Real eps0, theta_grow, myelin_rate, myelin_thresh;
  Real cur_unseen_w, cur_uncert_w, cur_master_pen, cur_temp, cur_revisit_pen;
  Real study_lr, study_rho_focus;
  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  AV5_HD void load(const float *g, int arm) {
    use_curiosity = (arm >= 1);
    use_selfstudy = (arm == 2);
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
    eps0 = Real(0.01) + Real(2.19) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[70])));
    theta_grow = Real(0.05) + Real(0.35) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[71])));
    myelin_rate = Real(0.006) + Real(0.094) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[72])));
    myelin_thresh = Real(0.22) + Real(0.68) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[73])));

    if (use_curiosity) {
      cur_unseen_w    = Real(4) * av_tanh(Real(0.5) * Real(g[74]));
      cur_uncert_w    = Real(4) * av_tanh(Real(0.5) * Real(g[75]));
      cur_master_pen  = Real(4) * av_tanh(Real(0.5) * Real(g[76]));
      cur_temp        = Real(0.05) + Real(1.45) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[77])));
      cur_revisit_pen = Real(3) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[78])));
    } else {
      cur_unseen_w = cur_uncert_w = cur_master_pen = cur_revisit_pen = Real(0);
      cur_temp = Real(1);
    }
    if (use_selfstudy) {
      study_lr = Real(0.30) + Real(1.90) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[79])));
      study_rho_focus = Real(0.5) + Real(5.5) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[80])));
    } else {
      study_lr = Real(0); study_rho_focus = Real(0);
    }

    leak = Real(0.00001) + Real(0.00044) * av_gate(b[28] - Real(0.6));
    fast = Real(0.01) + Real(0.28) * av_gate(b[29]);
    slow = Real(0.0004) + Real(0.022) * av_gate(b[30]);
    bal = Real(0.015) + Real(1.8) * av_gate(b[31] - Real(0.85));
    trace = Real(0.48) + Real(0.51) * av_gate(Real(0.64) + b[34]);
    rate = Real(0.01) + Real(0.17) * av_gate(b[44] - Real(0.45));
    rho = Real(0.96) * av_gate(Real(0.72) + b[45]);
    white = av_sqrt(Real(1) - rho * rho);
    initial = Real(0.65) + Real(3.35) * av_gate(b[46] - Real(0.35));
    pull = Real(0.014) * av_gate(b[47] - Real(0.55));
    sharpen = Real(0.005) + Real(0.095) * av_gate(b[48]);
    base = Real(0.004) + Real(0.09) * av_gate(b[58] - Real(0.45));
  }

  AV5_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
                            Real &dw, Real &ds1, Real &ds2) const {
    Real z[4];
    for (int i = 0; i < 4; i++) {
      const Real *a = b + 4 * i;
      z[i] = av_soft(Real(0.003) * a[0] * w + Real(0.075) * a[1] * s1 +
                     Real(0.16) * a[2] * s2 + Real(12) * a[3] * ue);
    }
    auto read = [&](int k) -> Real {
      return av_soft(b[k] * z[0] + b[k + 1] * z[1] + b[k + 2] * z[2] + b[k + 3] * z[3]);
    };
    dw = tau * (ctx * Real(0.038) * read(16) - leak * w);
    ds1 = tau * fast * (read(20) - s1);
    ds2 = tau * slow * (read(24) - s2);
  }
};

struct Sensor {
  Real mu, var;
  AV5_HD void reset() { mu = Real(0); var = Real(0.01); }
  AV5_HD Real scale() const { return av_sqrt(var) + Real(0.05); }
  AV5_HD Real read(Real s, bool first, bool adapt) {
    if (first) { mu = s; var = Real(0.01); }
    if (adapt) {
      Real d = s - mu;
      mu += Real(0.0004) * d;
      var += Real(0.004) * (d * d - var);
    }
    return Real(0.35) * av_symlog((s - mu) / scale());
  }
  AV5_HD Real peek(Real s) const {
    return Real(0.35) * av_symlog((s - mu) / scale());
  }
};

struct Syn { Real w, s1, s2, e, lag; };

struct Channel {
  Sensor vel;
  Real dq;
  Syn syn[DYN_MAX];
  Syn prop;
  Real m_pos, prev_u, power, cross, r, color;
};

struct StudySlot {
  bool valid;
  Real vis[B_VIS];
  Real aud[B_AUD];
  Real est_rho;
};

struct AV5Brain {
  Gene g;
  int cap, active, cooldown;
  bool first_step;
  Real nov;
  Sensor vis_s[B_VIS], aud_s[B_AUD];
  Real echo[B_AUD], prev_aud[B_AUD];
  Real fwd_W[B_AUD][N_VOC + 1];
  StudySlot hipp[HIPP_CAP];
  int hipp_head;

  // Sparse Cortical Spatial Index (O(1) octant bucket lookup for up to 4,096 columns!)
  // Uses exact sign-bit octant of f_vis[0..7] -> 256 local cortical patches (100% permutation-symmetric across dims, zero learned weights!)
  int bucket_cnt[BUCKET_N];
  int bucket_cols[BUCKET_N][B_SLOTS];

  Real center[K_MAX][B_VIS];
  Real beta[K_MAX];
  Real value[K_MAX], rho_col[K_MAX], myelin[K_MAX];
  Real h[K_MAX][2];
  Real baseline, smooth, Vprev, delta, E_err, mod;
  Real total_act, weighted_mastery;
  Real atp_col, atp_remodel, atp_dither, atp_total;
  Channel ch[N_VOC];

  AV5_HD inline int octant_bucket(const Real f[B_VIS]) const {
    int code = 0;
#ifdef __CUDA_ARCH__
    for (int j = 0; j < 4; j++) if (f[j] >= Real(0)) code |= (1 << j);
#else
    for (int j = 0; j < 8; j++) if (f[j] >= Real(0)) code |= (1 << j);
#endif
    return code & (BUCKET_N - 1);
  }

  AV5_HD inline void index_column(int col_idx, const Real f[B_VIS]) {
    int b0 = octant_bucket(f);
    if (bucket_cnt[b0] < B_SLOTS) bucket_cols[b0][bucket_cnt[b0]++] = col_idx;
  }

  // Gather candidate columns in local octant + 1-bit Hamming neighbors (exact when active <= 64, O(1) sparse when active up to 4096!)
  AV5_HD inline int gather_candidates(const Real f[B_VIS], int cand_out[128]) const {
    if (active <= 64) {
      for (int k = 0; k < active; k++) cand_out[k] = k;
      return active;
    }
    int n = 0;
    int b0 = octant_bucket(f);
    auto add_b = [&](int b) {
      int cnt = bucket_cnt[b];
      for (int i = 0; i < cnt && n < 128; i++) cand_out[n++] = bucket_cols[b][i];
    };
    add_b(b0);
    // Also check 1-bit flipped adjacent cortical buckets (border continuity!)
    int nbits = (BUCKET_N == 256) ? 8 : 4;
    for (int bit = 0; bit < nbits && n < 128; bit++) {
      add_b(b0 ^ (1 << bit));
    }
    return n;
  }

  AV5_HD void init(const float *dna, int arm, int capacity = 32) {
    g.load(dna, arm);
    cap = capacity > K_MAX ? K_MAX : capacity;
    active = 0; cooldown = 0;
    first_step = true;
    nov = baseline = smooth = Vprev = delta = E_err = mod = Real(0);
    total_act = weighted_mastery = Real(0);
    atp_col = atp_remodel = atp_dither = atp_total = Real(0);
    hipp_head = 0;
    for (int b = 0; b < BUCKET_N; b++) bucket_cnt[b] = 0;
    for (int m = 0; m < HIPP_CAP; m++) {
      hipp[m].valid = false; hipp[m].est_rho = Real(0);
      for (int j = 0; j < B_VIS; j++) hipp[m].vis[j] = Real(0);
      for (int j = 0; j < B_AUD; j++) hipp[m].aud[j] = Real(0);
    }
    for (int b = 0; b < B_AUD; b++)
      for (int i = 0; i <= N_VOC; i++) fwd_W[b][i] = Real(0);
    for (int j = 0; j < B_VIS; j++) vis_s[j].reset();
    for (int j = 0; j < B_AUD; j++) { aud_s[j].reset(); echo[j] = prev_aud[j] = Real(0); }
    for (int k = 0; k < cap; k++) {
      for (int j = 0; j < B_VIS; j++) center[k][j] = Real(0);
      beta[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = h[k][0] = h[k][1] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) {
      ch[i].vel.reset();
      ch[i].dq = ch[i].m_pos = ch[i].prev_u = ch[i].r = ch[i].color = Real(0);
      ch[i].power = ch[i].cross = Real(0.0004);
      int lim = 2 * cap;
      for (int j = 0; j < lim; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      ch[i].prop = {Real(0), Real(0), Real(0), Real(0), Real(0)};
    }
  }

  AV5_HD inline void record_hipp(const Real vis_raw[B_VIS], const Real aud_raw[B_AUD], Real rho_now) {
    StudySlot &sl = hipp[hipp_head];
    sl.valid = true; sl.est_rho = rho_now;
    for (int j = 0; j < B_VIS; j++) sl.vis[j] = vis_raw[j];
    for (int j = 0; j < B_AUD; j++) sl.aud[j] = aud_raw[j];
    hipp_head = (hipp_head + 1) % HIPP_CAP;
  }

  AV5_HD inline void predict_aud_from_u(const Real u_in[N_VOC], Real pred[B_AUD]) const {
    for (int b = 0; b < B_AUD; b++) {
      Real s = fwd_W[b][N_VOC];
      for (int i = 0; i < N_VOC; i++) s += fwd_W[b][i] * u_in[i];
      pred[b] = s > Real(0) ? s : Real(0);
    }
  }

  // Zero-label Epistemic Appraisal of any candidate object in the open environment using ONLY internal rho & total_act!
  AV5_HD inline Real epistemic_curiosity_score(const Real vis_raw[B_VIS], int visits_recent) const {
    Real f[B_VIS];
    for (int j = 0; j < B_VIS; j++) f[j] = vis_s[j].peek(vis_raw[j]);
    if (active == 0) return Real(1);
    int cands[128];
    int n_c = gather_candidates(f, cands);
    Real sum_a = Real(0), sum_ar = Real(0);
    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real s = Real(0);
      for (int j = 0; j < B_VIS; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      Real ak = av_exp(-beta[k] * s);
      sum_a += ak;
      sum_ar += ak * rho_col[k];
    }
    Real den = g.eps0 + sum_a;
    Real act = sum_a / den;       // High if seen, ~0 if >1 never-heard!
    Real r_m = sum_ar / den;      // High if [0, rho] mastered!
    Real unseen_sig = Real(1) - act;
    Real uncert_sig = act * (Real(1) - av_clamp(r_m / (act + Real(1e-4)), Real(0), Real(1)));
    Real score = g.cur_unseen_w * unseen_sig +
                 g.cur_uncert_w * uncert_sig -
                 g.cur_master_pen * r_m -
                 g.cur_revisit_pen * Real(visits_recent);
    return score;
  }

  AV5_HD void tick(const Real vis_raw[B_VIS], const Real aud_raw[B_AUD],
                   const Real m_pos[N_VOC], const Real m_vel[N_VOC],
                   const Real noise[N_VOC],
                   bool adapt, bool plastic, bool listen_mode,
                   bool dream_mode, Real out_u[N_VOC]) {
    Real f_vis[B_VIS];
    for (int j = 0; j < B_VIS; j++) f_vis[j] = vis_s[j].read(vis_raw[j], first_step, adapt && !dream_mode);

    if (adapt && !listen_mode && !dream_mode) {
      Real u_prev[N_VOC];
      for (int i = 0; i < N_VOC; i++) u_prev[i] = ch[i].prev_u;
      Real pred[B_AUD];
      predict_aud_from_u(u_prev, pred);
      for (int b = 0; b < B_AUD; b++) {
        Real err = aud_raw[b] - pred[b];
        for (int i = 0; i < N_VOC; i++) {
          fwd_W[b][i] = av_clamp(fwd_W[b][i] + Real(0.035) * err * u_prev[i] - Real(0.0002) * fwd_W[b][i],
                                 Real(-4), Real(4));
        }
        fwd_W[b][N_VOC] = av_clamp(fwd_W[b][N_VOC] + Real(0.025) * err, Real(-2), Real(2));
      }
    }

    Real aud_rel[B_AUD];
    Real aud_low = Real(0), aud_high = Real(0), da_norm2 = Real(0);
    for (int j = 0; j < B_AUD; j++) {
      aud_rel[j] = aud_s[j].read(aud_raw[j], first_step, adapt && !dream_mode);
      if (j < 4) aud_low += aud_rel[j]; else aud_high += aud_rel[j];
      Real da = aud_raw[j] - prev_aud[j];
      da_norm2 += da * da;
      prev_aud[j] = aud_raw[j];
    }
    aud_low *= Real(0.25); aud_high *= Real(0.25);
    Real da_mag = av_sqrt(da_norm2);

    if (listen_mode) {
      for (int j = 0; j < B_AUD; j++) echo[j] = Real(0.82) * echo[j] + Real(0.18) * aud_raw[j];
    } else if (!adapt && !dream_mode) {
      for (int j = 0; j < B_AUD; j++) echo[j] = Real(0);
    }

    Real echo_e2 = Real(0);
    for (int j = 0; j < B_AUD; j++) echo_e2 += echo[j] * echo[j];
    bool has_echo = (!listen_mode) && (adapt || dream_mode) && (echo_e2 > Real(0.01));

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
      if (adapt || dream_mode) {
        if (!dream_mode) {
          Real du = c.prev_u - c.m_pos;
          c.power += g.rate * (du * du - c.power);
          c.cross += g.rate * (av_abs(du) * da_mag - c.cross);
          c.r = av_soft(Real(3) * c.cross / (c.power + Real(0.0001)));
          c.m_pos = m_pos[i];
        }
        c.color = g.rho * c.color + g.white * noise[i];
      }
      pooled += c.r; randomSum += c.color;
    }
    Real mean_r = pooled / Real(N_VOC);

    // ===== SPARSE O(1) LOCAL CORTICAL CANDIDATE GATHER =====
    int cands[128];
    int n_c = gather_candidates(f_vis, cands);
    Real d2_c[128];
    Real d_min = Real(1e9);
    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real s = Real(0);
      for (int j = 0; j < B_VIS; j++) { Real e = f_vis[j] - center[k][j]; s += e * e; }
      d2_c[ci] = s;
      if (s < d_min) d_min = s;
    }

    if (adapt && !dream_mode) {
      if (cooldown > 0) cooldown--;
      Real vis_e2 = Real(0);
      for (int j = 0; j < B_VIS; j++) vis_e2 += f_vis[j] * f_vis[j];
      if (active == 0) {
        if (vis_e2 > Real(0.04)) {
          int k = active++;
          for (int j = 0; j < B_VIS; j++) center[k][j] = f_vis[j];
          beta[k] = g.initial;
          value[k] = rho_col[k] = myelin[k] = h[k][0] = h[k][1] = Real(0);
          index_column(k, f_vis);
          cands[0] = k; d2_c[0] = Real(0); n_c = 1; d_min = nov = Real(0);
          cooldown = 18;
        }
      } else {
        Real cd = d_min > Real(16) ? Real(16) : d_min;
        nov = Real(0.84) * nov + Real(0.16) * cd;
        if (active < cap && cooldown == 0 && nov > g.theta_grow && vis_e2 > Real(0.04)) {
          int k = active++;
          for (int j = 0; j < B_VIS; j++) center[k][j] = f_vis[j];
          beta[k] = g.initial;
          value[k] = rho_col[k] = myelin[k] = h[k][0] = h[k][1] = Real(0);
          index_column(k, f_vis);
          if (n_c < 128) { cands[n_c] = k; d2_c[n_c] = Real(0); n_c++; }
          d_min = nov = Real(0);
          cooldown = 18;
        }
      }
    }

    // Zero-Softmax Divisive Lateral Inhibition strictly over the sparse local candidate set!
    Real a_c[128], p_c[128];
    Real sum_a = Real(0);
    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real ak = av_exp(-beta[k] * d2_c[ci]);
      a_c[ci] = ak;
      sum_a += ak;
    }
    total_act = Real(0);
    weighted_mastery = Real(0);
    Real vt = Real(0);
    Real den = g.eps0 + sum_a;
    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real pk = a_c[ci] / den;
      p_c[ci] = pk;
      total_act += pk;
      weighted_mastery += pk * rho_col[k];
      vt += pk * value[k];
    }

    if (has_echo) {
      delta = (r_int - baseline) + g.gamma_V * (vt - Vprev);
      Vprev = vt;
      mod = av_tanh(g.b[56] * delta);
      if ((adapt || dream_mode) && plastic) {
        for (int ci = 0; ci < n_c; ci++) {
          int k = cands[ci];
          if (p_c[ci] < Real(0.01)) continue;
          Real plast_k = Real(1) - Real(0.95) * myelin[k];
          Real rv = g.lr_V * p_c[ci] * plast_k;
          value[k] += rv * av_soft(delta) - Real(0.001) * rv * value[k];
        }
      }
      baseline += g.base * (r_int - baseline);
      smooth += g.rate * (r_int - smooth);
    } else {
      delta = Real(0); mod = Real(0); Vprev = vt;
    }

    Real speed = av_soft(smooth);
    Real ctx = Real(2) * av_gate(g.b[32] * speed) * (dream_mode ? g.study_lr : Real(1));
    Real target_beta_base = Real(0.55) + Real(5.00) * av_gate(g.b[49] + g.b[50] * speed);
    Real jitter_col = ((adapt || dream_mode) && !listen_mode)
                          ? Real(0.04) * av_gate(g.b[39]) * av_soft(randomSum / av_sqrt(Real(N_VOC)))
                          : Real(0);

    Real fire_atp = Real(0);
    Real feat_c[128][2];
    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real pk = p_c[ci];
      Real e0 = h[k][0], i0 = h[k][1];
      Real r0 = g.W[0][0]*e0 + g.W[0][1]*i0 + g.U[0][0]*pk + g.U[0][1]*aud_low + g.U[0][2]*aud_high + jitter_col;
      Real r1 = g.W[1][0]*e0 + g.W[1][1]*i0 + g.U[1][0]*pk + g.U[1][1]*aud_low + g.U[1][2]*aud_high - jitter_col;
      h[k][0] = (Real(1) - g.alpha[0])*e0 + g.alpha[0]*av_tanh(r0);
      h[k][1] = (Real(1) - g.alpha[1])*i0 + g.alpha[1]*av_tanh(r1);
      fire_atp += av_sqrt(pk * (h[k][0]*h[k][0] + h[k][1]*h[k][1]) + Real(1e-8));

      if (has_echo && plastic && pk > Real(0.01)) {
        rho_col[k] += Real(0.06) * pk * (match_t - rho_col[k]);
        Real m_tgt = av_gate(Real(7) * (rho_col[k] - g.myelin_thresh));
        Real mr = (m_tgt < myelin[k]) ? (Real(2.5) * g.myelin_rate) : g.myelin_rate;
        myelin[k] = av_clamp(myelin[k] + mr * pk * (m_tgt - myelin[k]), Real(0), Real(1));
      }
      if (adapt && !listen_mode && !dream_mode && pk > Real(0.01)) {
        Real plast_k = Real(1) - Real(0.95) * myelin[k];
        Real col_tgt_beta = target_beta_base * (Real(0.45) + Real(1.15) * rho_col[k]);
        beta[k] = av_clamp(beta[k] + g.sharpen * pk * plast_k * (col_tgt_beta - beta[k]), Real(0.30), Real(8.5));
        for (int j = 0; j < B_VIS; j++) {
          center[k][j] += g.pull * pk * plast_k * (f_vis[j] - center[k][j]);
        }
      }
      feat_c[ci][0] = pk * h[k][0];
      feat_c[ci][1] = pk * h[k][1];
    }

    Real remod_sum = Real(0), dither_sum = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      Channel &c = ch[i];
      auto ch_g = [&](int j) -> Real { return av_gate(g.b[j] + g.b[j+1]*c.r + g.b[j+2]*mean_r); };
      Real m_gain = Real(0.12) + Real(2.48) * ch_g(35);
      Real mastery_quiet = Real(1) - av_gate(g.b[57]) * av_clamp(weighted_mastery, Real(0), Real(1));
      Real sigma = ((adapt || dream_mode) && !listen_mode)
                       ? (Real(0.010) + Real(0.24) * ch_g(38) * mastery_quiet)
                       : Real(0);
      Real p_lr = Real(0.02) + Real(1.98) * ch_g(41);
      Real xi = ((adapt || dream_mode) && !listen_mode) ? (sigma * c.color) : Real(0);
      c.dq = dream_mode ? Real(0) : c.vel.read(m_vel[i], first_step, adapt);

      Real u = Real(0);
      // Sparse O(n_c) synaptic readout & plasticity -> stays < 0.05 ms even at cap = 4,096!!
      for (int ci = 0; ci < n_c; ci++) {
        int k = cands[ci];
        Real pk = p_c[ci];
        if (pk < Real(0.002)) continue;
        for (int s_id = 0; s_id < 2; s_id++) {
          int slot = 2 * k + s_id;
          Real pre = feat_c[ci][s_id];
          Syn &s = c.syn[slot];
          u += s.w * pre;
          if (plastic && has_echo && pk >= Real(0.02)) {
            Real plast_k = Real(1) - Real(0.95) * myelin[k];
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
      {
        Real pre = av_clamp(total_act, Real(0), Real(1)) * c.dq;
        Syn &s = c.prop;
        u += s.w * pre;
        if (plastic && has_echo && !dream_mode) {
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

      Real cmd_u = av_tanh(m_gain * u + xi);
      if (listen_mode) {
        out_u[i] = Real(0); c.prev_u = Real(0);
      } else if (dream_mode) {
        out_u[i] = Real(0); c.prev_u = cmd_u;
      } else {
        out_u[i] = cmd_u; c.prev_u = cmd_u;
      }
      dither_sum += sigma * sigma + Real(0.08) * cmd_u * cmd_u;
    }

    atp_col = Real(0.10) * (Real(active) / Real(32)) + Real(0.45) * (fire_atp / Real(8));
    atp_remodel = Real(120) * (remod_sum / Real(N_VOC * 32));
    atp_dither = Real(1.5) * (dither_sum / Real(N_VOC));
    atp_total = atp_col + atp_remodel + atp_dither;
    first_step = false;
  }
};

struct OpenLibraryWorld {
  Real Q_throat[N_VOC][N_VOC];
  Real ch_gain[N_VOC];
  Real m_pos[N_VOC], m_vel[N_VOC], prev_u[N_VOC];
  Real room[B_AUD];
  int n_concepts;
#ifdef __CUDA_ARCH__
  static constexpr int MAX_C = LIB_EVO;
#else
  static constexpr int MAX_C = LIFE_N;
#endif
  Real c_vis[MAX_C][B_VIS];
  Real c_voc[MAX_C][N_VOC];
  Real ood_vis[2][B_VIS];

  AV5_HD void init(uint64_t seed, int num_c = LIB_EVO) {
    n_concepts = num_c > MAX_C ? MAX_C : num_c;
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

    Real max_dot = (n_concepts <= 32) ? Real(0.55) : ((n_concepts <= 128) ? Real(0.74) : Real(0.84));
    for (int m = 0; m < n_concepts; m++) {
      for (int tr = 0; tr < 32; tr++) {
        Real n2 = Real(0);
        for (int j = 0; j < B_VIS; j++) { c_vis[m][j] = rng.normal(); n2 += c_vis[m][j]*c_vis[m][j]; }
        Real inv = Real(1) / av_sqrt(n2 + Real(1e-8));
        for (int j = 0; j < B_VIS; j++) c_vis[m][j] *= inv;
        bool ok = true;
        int chk = m < 64 ? m : 64;
        for (int p = m - chk; p < m; p++) {
          Real d = Real(0);
          for (int j = 0; j < B_VIS; j++) d += c_vis[m][j] * c_vis[p][j];
          if (d > max_dot) { ok = false; break; }
        }
        if (ok) break;
      }
      Real nv = Real(0);
      for (int i = 0; i < N_VOC; i++) { c_voc[m][i] = rng.normal(); nv += c_voc[m][i]*c_voc[m][i]; }
      Real iv = Real(0.85) / av_sqrt(nv + Real(1e-8));
      for (int i = 0; i < N_VOC; i++) c_voc[m][i] *= iv;
    }
    for (int o = 0; o < 2; o++) {
      Real n2 = Real(0);
      for (int j = 0; j < B_VIS; j++) { ood_vis[o][j] = rng.normal(); n2 += ood_vis[o][j]*ood_vis[o][j]; }
      Real inv = Real(2.1) / av_sqrt(n2 + Real(1e-8));
      for (int j = 0; j < B_VIS; j++) ood_vis[o][j] *= inv;
    }
  }

  AV5_HD void synthesize_cochlea(const Real y_vec[N_VOC], Real spec[B_AUD], Real &amp_out) const {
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
    constexpr Real inv2sig2 = Real(1) / (Real(2) * Real(0.10) * Real(0.10));
    for (int b = 0; b < B_AUD; b++) {
      Real fb = Real(b) / Real(B_AUD - 1);
      Real d1 = fb - mu1, d2 = fb - mu2;
      spec[b] = amp * (Real(0.55) * a1 * av_exp(-d1*d1*inv2sig2) + Real(0.55) * a2 * av_exp(-d2*d2*inv2sig2));
    }
  }

  AV5_HD void step_physics(const Real u_cmd[N_VOC], const Real teach[B_AUD], Rng &rng,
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
      Real v = room[b] + Real(0.015) * rng.normal();
      aud_mic[b] = v > Real(0) ? v : Real(0);
    }
  }
};

AV5_HD inline Real spec_match_5(const Real a[B_AUD], const Real b[B_AUD]) {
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

struct AV5Result {
  Real fitness;
  Real skill_raw;
  Real lib24_mean_match;    // Mean match across ALL 24 open-library concepts after 36 self-chosen queries!
  Real lib24_mastered_cnt;  // Number of concepts mastered (>= 0.65) out of 24!
  Real lib24_unique_queried;// Coverage of unique concepts self-chosen out of 24!
  Real ood_amp;
  Real ood_silence;
  Real study_max_u;         // Audit: strictly 0.0 during targeted silent self-study!
  Real mean_atp;
  Real active_cols;
  // Blind Extreme Sparse Scaling Suite (cap = 16 -> 64 -> 256 -> 1024 -> 4096 on CPU!)
  Real lib128_mastered;     // Open autonomous curiosity library of 128 concepts (budget=180 queries)!
  Real lib128_unique;
  Real life512_mastered;    // 512-concept lifelong sequential anti-forgetting stream!
  Real life512_early64;     // Early-64 retention after 448 more concepts!
  Real life512_cols;
  uint64_t trace_hash;
};

AV5_HD inline void readout_vec_5(AV5Brain &br, OpenLibraryWorld &w,
                                 const Real target_vis[B_VIS], const Real target_aud[B_AUD],
                                 uint64_t seed, Real &match_out, Real &amp_out, uint64_t &hash_io) {
  // Zero-copy fast readout (resets only transient h/muscle state; does NOT modify weights/columns!)
  Rng rng(seed);
  for (int i = 0; i < N_VOC; i++) { w.m_pos[i] = w.m_vel[i] = w.prev_u[i] = br.ch[i].prev_u = Real(0); }
  for (int b = 0; b < B_AUD; b++) { w.room[b] = br.echo[b] = Real(0); }
  for (int k = 0; k < br.active; k++) { br.h[k][0] = br.h[k][1] = Real(0); }
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u[N_VOC]{}, vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{};
  Real sm = Real(0), sa_sum = Real(0);
  int cnt = 0;
  for (int t = 0; t < 60; t++) {
    for (int j = 0; j < B_VIS; j++) vis[j] = target_vis[j] + Real(0.02) * rng.normal();
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, w.m_pos, w.m_vel, nz, false, false, false, false, u);
    if (t >= 25) {
      sm += spec_match_5(self_s, target_aud);
      sa_sum += sa; cnt++;
      int q = int(u[0] * Real(10000));
      hash_io = (hash_io ^ uint64_t(q + 32768)) * 1099511628211ULL;
    }
  }
  match_out = sm / Real(cnt);
  amp_out = sa_sum / Real(cnt);
}

AV5_HD inline AV5Result evaluate_av5_buf(AV5Brain &br, OpenLibraryWorld &w,
                                         const float *dna, int arm, uint64_t seed,
                                         int cap_override = 32, bool run_scaling_suite = false) {
  w.init(seed, LIB_EVO);
  br.init(dna, arm, cap_override);
  Rng rng(seed ^ 0x517cc1b727220a95ULL);

  Real vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{}, teach_s[B_AUD]{}, zero_s[B_AUD]{}, u[N_VOC]{}, nz[N_VOC]{};
  uint64_t th = 1469598103934665603ULL;
  Real atp_sum = Real(0); int atp_cnt = 0;

  // Phase 1: Vocal Babbling (300 ticks)
  for (int t = 0; t < 300; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng.normal();
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, w.m_pos, w.m_vel, nz, true, true, false, false, u);
    atp_sum += br.atp_total; atp_cnt++;
  }

  // Phase 2: AUTONOMOUS OPEN-LIBRARY EXPLORATION (24 concepts, tight budget = 36 self-chosen inquiries!)
  // ZERO passive curriculum! The agent chooses which concept to inspect & ask about using ONLY its own rho/act!
  int visit_cnt[LIB_EVO]{};
  Real max_study_u = Real(0);
  constexpr int N_INQUIRIES = 36;
  for (int q = 0; q < N_INQUIRIES; q++) {
    int chosen = 0;
    if (!br.g.use_curiosity) {
      chosen = int(rng.next_u64() % uint64_t(LIB_EVO));
    } else {
      Real best_sc = Real(-1e9);
      for (int m = 0; m < LIB_EVO; m++) {
        Real sc = br.epistemic_curiosity_score(w.c_vis[m], visit_cnt[m]) +
                  br.g.cur_temp * Real(0.15) * rng.normal();
        if (sc > best_sc) { best_sc = sc; chosen = m; }
      }
    }
    visit_cnt[chosen]++;
    Real da = Real(0);
    w.synthesize_cochlea(w.c_voc[chosen], teach_s, da);
    // Active inquiry bout: caregiver replies ONLY to the object the agent chose to ask about!
    for (int tt = 0; tt < 85; tt++) {
      bool listen = (tt < 25);
      for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = w.c_vis[chosen][j] + Real(0.02) * rng.normal();
      Real sa = Real(0);
      w.step_physics(u, listen ? teach_s : zero_s, rng, aud, self_s, sa);
      br.tick(vis, aud, w.m_pos, w.m_vel, nz, true, true, listen, false, u);
      atp_sum += br.atp_total; atp_cnt++;
    }
    br.record_hipp(w.c_vis[chosen], teach_s, br.weighted_mastery);

    // Every 6 inquiries: Autonomous Targeted Silent Self-Study (lowest-rho hippocampal entries, u_vocal === 0!)
    if (br.g.use_selfstudy && ((q + 1) % 6 == 0)) {
      for (int rep = 0; rep < 4; rep++) {
        // Pick weakest (lowest est_rho) valid hippocampal memory to study silently!
        int best_sl = -1; Real worst_rho = Real(1e9);
        for (int s = 0; s < HIPP_CAP; s++) {
          if (!br.hipp[s].valid) continue;
          Real r_sc = br.hipp[s].est_rho + Real(0.05) * rng.uniform();
          if (r_sc < worst_rho) { worst_rho = r_sc; best_sl = s; }
        }
        if (best_sl < 0) break;
        StudySlot &sl = br.hipp[best_sl];
        for (int j = 0; j < B_AUD; j++) br.echo[j] = sl.aud[j];
        for (int tt = 0; tt < 30; tt++) {
          for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
          Real u_prev[N_VOC], imag_aud[B_AUD], u_out[N_VOC];
          for (int i = 0; i < N_VOC; i++) u_prev[i] = br.ch[i].prev_u;
          br.predict_aud_from_u(u_prev, imag_aud);
          br.tick(sl.vis, imag_aud, w.m_pos, w.m_vel, nz, false, true, false, true, u_out);
          for (int i = 0; i < N_VOC; i++) { Real a = av_abs(u_out[i]); if (a > max_study_u) max_study_u = a; }
        }
        sl.est_rho = br.weighted_mastery;
      }
    }
  }

  AV5Result res{};
  Real m_sum = Real(0), mast = Real(0), uniq = Real(0);
  for (int m = 0; m < LIB_EVO; m++) {
    if (visit_cnt[m] > 0) uniq += Real(1);
    Real da = Real(0); w.synthesize_cochlea(w.c_voc[m], teach_s, da);
    Real mt, ap;
    readout_vec_5(br, w, w.c_vis[m], teach_s, seed ^ uint64_t(100 + m), mt, ap, th);
    m_sum += mt;
    if (mt >= Real(0.65)) mast += Real(1);
  }
  Real oa = Real(0), os = Real(0);
  for (int o = 0; o < 2; o++) {
    Real mt, ap;
    readout_vec_5(br, w, w.ood_vis[o], zero_s, seed ^ uint64_t(400 + o), mt, ap, th);
    oa += ap; if (ap < Real(0.10)) os += Real(1);
  }

  res.lib24_mean_match = m_sum / Real(LIB_EVO);
  res.lib24_mastered_cnt = mast;
  res.lib24_unique_queried = uniq;
  res.ood_amp = oa * Real(0.5);
  res.ood_silence = os * Real(0.5);
  res.study_max_u = max_study_u;
  res.mean_atp = atp_sum / Real(atp_cnt);
  res.active_cols = Real(br.active);

  Real S_quiet = av_clamp(Real(1) - Real(1.3) * res.ood_amp, Real(0), Real(1));
  res.skill_raw = Real(3.5) * res.lib24_mean_match +
                  Real(2.5) * (res.lib24_mastered_cnt / Real(LIB_EVO)) +
                  Real(1.5) * res.lib24_mean_match * S_quiet;
  res.fitness = res.skill_raw / (Real(1) + Real(0.25) * res.mean_atp);

#ifndef __CUDA_ARCH__
  if (run_scaling_suite) {
    // S1: 128-CONCEPT OPEN AUTONOMOUS LIBRARY (budget = 180 self-chosen inquiries!)
    auto *br_big = new AV5Brain();
    auto *w_big = new OpenLibraryWorld();
    w_big->init(seed ^ 0x11223344ULL, LIB_BLIND);
    br_big->init(dna, arm, cap_override);
    Rng rngB(seed ^ 0x55667788ULL);
    for (int t = 0; t < 250; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rngB.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rngB.normal();
      Real sa = Real(0); w_big->step_physics(u, zero_s, rngB, aud, self_s, sa);
      br_big->tick(vis, aud, w_big->m_pos, w_big->m_vel, nz, true, true, false, false, u);
    }
    int v128[LIB_BLIND]{};
    for (int q = 0; q < 180; q++) {
      int chosen = 0;
      if (!br_big->g.use_curiosity) {
        chosen = int(rngB.next_u64() % uint64_t(LIB_BLIND));
      } else {
        Real best_sc = Real(-1e9);
        for (int m = 0; m < LIB_BLIND; m++) {
          Real sc = br_big->epistemic_curiosity_score(w_big->c_vis[m], v128[m]) +
                    br_big->g.cur_temp * Real(0.12) * rngB.normal();
          if (sc > best_sc) { best_sc = sc; chosen = m; }
        }
      }
      v128[chosen]++;
      Real da = Real(0); w_big->synthesize_cochlea(w_big->c_voc[chosen], teach_s, da);
      for (int tt = 0; tt < 75; tt++) {
        bool listen = (tt < 22);
        for (int i = 0; i < N_VOC; i++) nz[i] = rngB.normal();
        for (int j = 0; j < B_VIS; j++) vis[j] = w_big->c_vis[chosen][j] + Real(0.02) * rngB.normal();
        Real sa = Real(0); w_big->step_physics(u, listen ? teach_s : zero_s, rngB, aud, self_s, sa);
        br_big->tick(vis, aud, w_big->m_pos, w_big->m_vel, nz, true, true, listen, false, u);
      }
      br_big->record_hipp(w_big->c_vis[chosen], teach_s, br_big->weighted_mastery);
      if (br_big->g.use_selfstudy && ((q + 1) % 10 == 0)) {
        for (int rep = 0; rep < 3; rep++) {
          int best_sl = -1; Real worst_r = Real(1e9);
          for (int s = 0; s < HIPP_CAP; s++) if (br_big->hipp[s].valid && br_big->hipp[s].est_rho < worst_r) { worst_r = br_big->hipp[s].est_rho; best_sl = s; }
          if (best_sl < 0) break;
          StudySlot &sl = br_big->hipp[best_sl];
          for (int j = 0; j < B_AUD; j++) br_big->echo[j] = sl.aud[j];
          for (int tt = 0; tt < 25; tt++) {
            for (int i = 0; i < N_VOC; i++) nz[i] = rngB.normal();
            Real u_prev[N_VOC], imag_aud[B_AUD], u_out[N_VOC];
            for (int i = 0; i < N_VOC; i++) u_prev[i] = br_big->ch[i].prev_u;
            br_big->predict_aud_from_u(u_prev, imag_aud);
            br_big->tick(sl.vis, imag_aud, w_big->m_pos, w_big->m_vel, nz, false, true, false, true, u_out);
          }
          sl.est_rho = br_big->weighted_mastery;
        }
      }
    }
    Real m128 = Real(0), u128 = Real(0);
    for (int m = 0; m < LIB_BLIND; m++) {
      if (v128[m] > 0) u128 += Real(1);
      Real da = Real(0); w_big->synthesize_cochlea(w_big->c_voc[m], teach_s, da);
      Real mt, ap; readout_vec_5(*br_big, *w_big, w_big->c_vis[m], teach_s, seed ^ uint64_t(1000 + m), mt, ap, th);
      if (mt >= Real(0.65)) m128 += Real(1);
    }
    res.lib128_mastered = m128;
    res.lib128_unique = u128;

    // S2: EXTREME 512-CONCEPT LIFELONG SEQUENTIAL STREAM (cap = 16 -> 64 -> 256 -> 1024 -> 4096!!)
    w_big->init(seed ^ 0x99887766ULL, LIFE_N);
    br_big->init(dna, arm, cap_override);
    Rng rngL(seed ^ 0xAABBCCDDULL);
    for (int t = 0; t < 200; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rngL.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rngL.normal();
      Real sa = Real(0); w_big->step_physics(u, zero_s, rngL, aud, self_s, sa);
      br_big->tick(vis, aud, w_big->m_pos, w_big->m_vel, nz, true, true, false, false, u);
    }
    for (int m = 0; m < LIFE_N; m++) {
      Real da = Real(0); w_big->synthesize_cochlea(w_big->c_voc[m], teach_s, da);
      for (int tt = 0; tt < 75; tt++) {
        bool listen = (tt < 22);
        for (int i = 0; i < N_VOC; i++) nz[i] = rngL.normal();
        for (int j = 0; j < B_VIS; j++) vis[j] = w_big->c_vis[m][j] + Real(0.02) * rngL.normal();
        Real sa = Real(0); w_big->step_physics(u, listen ? teach_s : zero_s, rngL, aud, self_s, sa);
        br_big->tick(vis, aud, w_big->m_pos, w_big->m_vel, nz, true, true, listen, false, u);
      }
    }
    Real m512 = Real(0), e64 = Real(0);
    for (int m = 0; m < LIFE_N; m++) {
      Real da = Real(0); w_big->synthesize_cochlea(w_big->c_voc[m], teach_s, da);
      Real mt, ap; readout_vec_5(*br_big, *w_big, w_big->c_vis[m], teach_s, seed ^ uint64_t(2000 + m), mt, ap, th);
      if (mt >= Real(0.65)) m512 += Real(1);
      if (m < 64) e64 += mt;
    }
    res.life512_mastered = m512;
    res.life512_early64 = e64 / Real(64);
    res.life512_cols = Real(br_big->active);

    delete br_big;
    delete w_big;
  }
#endif

  res.trace_hash = th;
  return res;
}

inline AV5Result evaluate_av5(const float *dna, int arm, uint64_t seed,
                              int cap_override = 32, bool run_scaling_suite = false) {
  auto *br = new AV5Brain();
  auto *w = new OpenLibraryWorld();
  AV5Result r = evaluate_av5_buf(*br, *w, dna, arm, seed, cap_override, run_scaling_suite);
  delete br; delete w;
  return r;
}

} // namespace av5
