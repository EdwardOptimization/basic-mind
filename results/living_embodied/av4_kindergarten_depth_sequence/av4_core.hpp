#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define AV4_HD __host__ __device__
#else
#define AV4_HD
#endif

namespace av4 {

#ifdef AV_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD = 96;
constexpr int N_VOC = 4;
constexpr int B_AUD = 8;
constexpr int B_VIS = 8;
constexpr int Z_JOIN = 16;  // L2 Joint Visual-Auditory-Temporal Association Space: [z1_vis(8), a_trace(8)]!
constexpr int K1_MAX = 16;  // L1 Primary Sensory Microcolumns
#ifdef __CUDA_ARCH__
constexpr int K2_MAX = 32;  // Fast compact GPU evolution buffer (evolved at cap=24 <= 32!)
#else
constexpr int K2_MAX = 128; // Extreme CPU Scaling Up: cap = 8 -> 16 -> 32 -> 64 -> 128!
#endif
constexpr int DYN2_MAX = 2 * K2_MAX;
constexpr int MAX_GLYPHS = 64;

AV4_HD inline Real av_sqrt(Real x) { return std::sqrt(x); }
AV4_HD inline Real av_exp(Real x) { return std::exp(x); }
AV4_HD inline Real av_tanh(Real x) { return std::tanh(x); }
AV4_HD inline Real av_abs(Real x) { return std::fabs(x); }
AV4_HD inline Real av_log1p(Real x) { return std::log1p(x); }
AV4_HD inline Real av_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
AV4_HD inline Real av_soft(Real x) { return x / av_sqrt(Real(1) + x * x); }
AV4_HD inline Real av_gate(Real x) { return Real(0.5) + Real(0.5) * av_tanh(x); }
AV4_HD inline Real av_symlog(Real x) {
  Real ax = av_abs(x);
  Real l = av_log1p(ax);
  return x < Real(0) ? -l : l;
}

struct Rng {
  uint64_t s;
  AV4_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  AV4_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  AV4_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  AV4_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return av_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

// Genome layout (ALL < 368 B):
//  0..55: b[0..59] (skip 52..55)
// 56..67: W[2][2], U[2][3], alpha[2]
// 68..73: lr_V, gamma_V, eps0, theta_grow, myelin_rate, myelin_thresh
// 74..76: w_dend_gain, dend_lr, eps_fam
// 77..81: l1_beta, l1_mix, a_trace_decay, a_trace_gain, l2_aud_weight (Depth-2 hierarchical params!)
// 82..83: inner_gain, inner_steps_mix (Inner-speech silent thinking loop!)
// Arm 0 (A_Depth1_Flat): 77 floats = 308 B (Depth=1, no L2 temporal association, no inner speech)
// Arm 1 (B_Depth2_NoInner): 82 floats = 328 B (Depth=2 L1->L2 temporal cortex, no silent inner-speech loop)
// Arm 2 (C_Depth2_Kindergarten): 84 floats = 336 B (Full Depth=2 + temporal sequence + silent inner-speech loop!)
struct Gene {
  int depth;       // 1 for Arm 0, 2 for Arm 1 & 2
  bool use_inner;  // true for Arm 2
  Real b[60];
  Real W[2][2];
  Real U[2][3];
  Real alpha[2];
  Real lr_V, gamma_V;
  Real eps0, theta_grow, myelin_rate, myelin_thresh;
  Real w_dend_gain, dend_lr, eps_fam;
  Real l1_beta, l1_mix, a_trace_decay, a_trace_gain, l2_aud_weight;
  Real inner_gain, inner_mix;
  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  AV4_HD void load(const float *g, int arm) {
    depth = (arm == 0) ? 1 : 2;
    use_inner = (arm == 2);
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
    // Strictly inside real inter-concept distance range so scaling 8->128 stays wide open!
    theta_grow = Real(0.05) + Real(0.37) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[71])));
    myelin_rate = Real(0.005) + Real(0.095) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[72])));
    myelin_thresh = Real(0.22) + Real(0.68) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[73])));
    w_dend_gain = Real(0.15) + Real(2.65) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[74])));
    dend_lr = Real(0.05) + Real(0.85) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[75])));
    eps_fam = Real(0.05) + Real(1.35) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[76])));

    if (depth >= 2) {
      l1_beta = Real(0.80) + Real(3.20) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[77])));
      l1_mix = Real(0.15) + Real(0.75) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[78])));
      a_trace_decay = Real(0.80) + Real(0.17) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[79])));
      a_trace_gain = Real(0.35) + Real(1.65) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[80])));
      l2_aud_weight = Real(0.30) + Real(1.70) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[81])));
    } else {
      l1_beta = Real(1); l1_mix = Real(0); a_trace_decay = Real(0); a_trace_gain = Real(0); l2_aud_weight = Real(0);
    }
    if (use_inner) {
      inner_gain = Real(0.40) + Real(1.60) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[82])));
      inner_mix = Real(0.20) + Real(0.80) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[83])));
    } else {
      inner_gain = Real(0); inner_mix = Real(0);
    }

    leak = Real(0.00001) + Real(0.00044) * av_gate(b[28] - Real(0.6));
    fast = Real(0.01) + Real(0.28) * av_gate(b[29]);
    slow = Real(0.0004) + Real(0.022) * av_gate(b[30]);
    bal = Real(0.015) + Real(1.8) * av_gate(b[31] - Real(0.85));
    trace = Real(0.48) + Real(0.51) * av_gate(Real(0.64) + b[34]);
    rate = Real(0.01) + Real(0.17) * av_gate(b[44] - Real(0.45));
    rho = Real(0.96) * av_gate(Real(0.72) + b[45]);
    white = av_sqrt(Real(1) - rho * rho);
    initial = Real(0.60) + Real(3.40) * av_gate(b[46] - Real(0.35));
    pull = Real(0.014) * av_gate(b[47] - Real(0.55));
    sharpen = Real(0.005) + Real(0.095) * av_gate(b[48]);
    base = Real(0.004) + Real(0.09) * av_gate(b[58] - Real(0.45));
  }

  AV4_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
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
  AV4_HD void reset() { mu = Real(0); var = Real(0.01); }
  AV4_HD Real scale() const { return av_sqrt(var) + Real(0.05); }
  AV4_HD Real read(Real s, bool first, bool adapt) {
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
  Syn syn[DYN2_MAX];
  Syn dend[Z_JOIN]; // Familiarity-gated compositional dendrites over [z1_vis(8), a_trace(8)]!
  Syn prop;
  Real m_pos, prev_u, power, cross, r, color;
};

struct AV4Brain {
  Gene g;
  int cap, active1, active2, cooldown1, cooldown2;
  bool first_step;
  Real nov1, nov2;
  Sensor vis_s[B_VIS], aud_s[B_AUD];
  Real echo[B_AUD], prev_aud[B_AUD];
  // A1 Temporal Auditory Trace (tracks recent self-spoken or heard syllable for 2-syllable chaining & inner speech!)
  Real a_trace[B_AUD];
  // Online Acoustic Self-Forward Model (for strictly overt-silent Inner Speech X -> [subvocal S1] -> S2!)
  Real fwd_W[B_AUD][N_VOC + 1];

  // Layer 1: Primary Sensory Prototype Microcolumns (V1 part denoising & sharpening)
  Real c1[K1_MAX][B_VIS];
  Real p1[K1_MAX];

  // Layer 2 (or sole layer if depth==1): Association / Broca Sequence Microcolumns in Z_JOIN space!
  Real c2[K2_MAX][Z_JOIN];
  Real beta2[K2_MAX];
  Real value[K2_MAX], rho_col[K2_MAX], myelin[K2_MAX], p_col[K2_MAX];
  Real h[K2_MAX][2];
  Real feat[DYN2_MAX];

  Real baseline, smooth, Vprev, delta, E_err, mod;
  Real total_act, weighted_mastery, g_fam_last;
  Real atp_col, atp_remodel, atp_dither, atp_total;
  Channel ch[N_VOC];

  AV4_HD void init(const float *dna, int arm, int capacity = 24) {
    g.load(dna, arm);
    cap = capacity > K2_MAX ? K2_MAX : capacity;
    active1 = active2 = cooldown1 = cooldown2 = 0;
    first_step = true;
    nov1 = nov2 = baseline = smooth = Vprev = delta = E_err = mod = Real(0);
    total_act = weighted_mastery = g_fam_last = Real(0);
    atp_col = atp_remodel = atp_dither = atp_total = Real(0);
    for (int j = 0; j < B_VIS; j++) vis_s[j].reset();
    for (int j = 0; j < B_AUD; j++) { aud_s[j].reset(); echo[j] = prev_aud[j] = a_trace[j] = Real(0); }
    for (int b = 0; b < B_AUD; b++)
      for (int i = 0; i <= N_VOC; i++) fwd_W[b][i] = Real(0);
    for (int k = 0; k < K1_MAX; k++) {
      p1[k] = Real(0);
      for (int j = 0; j < B_VIS; j++) c1[k][j] = Real(0);
    }
    for (int k = 0; k < K2_MAX; k++) {
      for (int j = 0; j < Z_JOIN; j++) c2[k][j] = Real(0);
      beta2[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = p_col[k] = h[k][0] = h[k][1] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) {
      ch[i].vel.reset();
      ch[i].dq = ch[i].m_pos = ch[i].prev_u = ch[i].r = ch[i].color = Real(0);
      ch[i].power = ch[i].cross = Real(0.0004);
      for (int j = 0; j < DYN2_MAX; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      for (int j = 0; j < Z_JOIN; j++) ch[i].dend[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      ch[i].prop = {Real(0), Real(0), Real(0), Real(0), Real(0)};
    }
  }

  AV4_HD inline void reset_episode_state() {
    for (int j = 0; j < B_AUD; j++) a_trace[j] = Real(0);
    for (int k = 0; k < cap; k++) { h[k][0] = h[k][1] = Real(0); }
    for (int i = 0; i < N_VOC; i++) ch[i].prev_u = Real(0);
  }

  AV4_HD inline void predict_aud_from_u(const Real u_in[N_VOC], Real pred[B_AUD]) const {
    for (int b = 0; b < B_AUD; b++) {
      Real s = fwd_W[b][N_VOC];
      for (int i = 0; i < N_VOC; i++) s += fwd_W[b][i] * u_in[i];
      pred[b] = s > Real(0) ? s : Real(0);
    }
  }

  // Feed an auditory spectrum (either external heard speech or internal subvocal prediction) into A1 trace!
  AV4_HD inline void update_auditory_trace(const Real aud_in[B_AUD], Real scale_w = Real(1)) {
    if (g.depth < 2) {
      for (int j = 0; j < B_AUD; j++) a_trace[j] = Real(0);
      return;
    }
    for (int j = 0; j < B_AUD; j++) {
      Real target = g.a_trace_gain * scale_w * Real(0.35) * av_symlog(aud_in[j] / Real(0.18));
      a_trace[j] = g.a_trace_decay * a_trace[j] + (Real(1) - g.a_trace_decay) * target;
    }
  }

  AV4_HD void tick(const Real vis_raw[B_VIS], const Real aud_raw[B_AUD],
                   const Real self_aud_only[B_AUD],
                   const Real m_pos[N_VOC], const Real m_vel[N_VOC],
                   const Real noise[N_VOC],
                   bool adapt, bool plastic, bool listen_mode,
                   bool trace_update, bool silent_think, Real out_u[N_VOC]) {
    Real f_vis[B_VIS];
    for (int j = 0; j < B_VIS; j++) f_vis[j] = vis_s[j].read(vis_raw[j], first_step, adapt && !silent_think);

    // Online acoustic forward model updated during overt vocalization (used in silent inner speech!)
    if (adapt && !listen_mode && !silent_think) {
      Real u_prev[N_VOC];
      for (int i = 0; i < N_VOC; i++) u_prev[i] = ch[i].prev_u;
      Real pred[B_AUD];
      predict_aud_from_u(u_prev, pred);
      for (int b = 0; b < B_AUD; b++) {
        Real err = self_aud_only[b] - pred[b];
        for (int i = 0; i < N_VOC; i++) {
          fwd_W[b][i] = av_clamp(fwd_W[b][i] + Real(0.04) * err * u_prev[i] - Real(0.0002) * fwd_W[b][i],
                                 Real(-4), Real(4));
        }
        fwd_W[b][N_VOC] = av_clamp(fwd_W[b][N_VOC] + Real(0.03) * err, Real(-2), Real(2));
      }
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

    // ===== LAYER 1: Primary Sensory Prototype Cortex (Depth >= 2) =====
    Real z_join[Z_JOIN];
    if (g.depth >= 2) {
      Real d1_min = Real(1e9);
      Real a1[K1_MAX];
      Real sum1 = Real(0);
      for (int k = 0; k < active1; k++) {
        Real s = Real(0);
        for (int j = 0; j < B_VIS; j++) { Real e = f_vis[j] - c1[k][j]; s += e * e; }
        if (s < d1_min) d1_min = s;
        a1[k] = av_exp(-g.l1_beta * s);
        sum1 += a1[k];
      }
      if (adapt && !silent_think) {
        if (cooldown1 > 0) cooldown1--;
        Real ve2 = Real(0);
        for (int j = 0; j < B_VIS; j++) ve2 += f_vis[j] * f_vis[j];
        if (active1 == 0 && ve2 > Real(0.04)) {
          int k = active1++;
          for (int j = 0; j < B_VIS; j++) c1[k][j] = f_vis[j];
          a1[k] = Real(1); sum1 += Real(1); cooldown1 = 20; nov1 = Real(0);
        } else if (active1 > 0) {
          Real cd = d1_min > Real(16) ? Real(16) : d1_min;
          nov1 = Real(0.85) * nov1 + Real(0.15) * cd;
          if (active1 < K1_MAX && cooldown1 == 0 && nov1 > Real(0.28) && ve2 > Real(0.04)) {
            int k = active1++;
            for (int j = 0; j < B_VIS; j++) c1[k][j] = f_vis[j];
            a1[k] = Real(1); sum1 += Real(1); cooldown1 = 20; nov1 = Real(0);
          }
        }
      }
      Real z1_proto[B_VIS]{};
      Real den1 = Real(0.15) + sum1;
      for (int k = 0; k < active1; k++) {
        p1[k] = a1[k] / den1;
        for (int j = 0; j < B_VIS; j++) {
          z1_proto[j] += p1[k] * c1[k][j];
          if (adapt && !listen_mode && !silent_think)
            c1[k][j] += Real(0.008) * p1[k] * (f_vis[j] - c1[k][j]);
        }
      }
      for (int j = 0; j < B_VIS; j++) {
        z_join[j] = (Real(1) - g.l1_mix) * f_vis[j] + g.l1_mix * z1_proto[j];
        z_join[B_VIS + j] = g.l2_aud_weight * a_trace[j];
      }
    } else {
      // Depth == 1 Flat Cortex: NO L1 compression, NO temporal A1 auditory trace!
      for (int j = 0; j < B_VIS; j++) {
        z_join[j] = f_vis[j];
        z_join[B_VIS + j] = Real(0);
      }
    }

    int z_dim = (g.depth >= 2) ? Z_JOIN : B_VIS;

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

    // ===== LAYER 2 (Association & Broca Sequence Microcolumns) =====
    Real d2[K2_MAX];
    Real d_min = Real(1e9);
    for (int k = 0; k < active2; k++) {
      Real s = Real(0);
      for (int j = 0; j < z_dim; j++) {
        Real e = z_join[j] - c2[k][j];
        s += e * e;
      }
      d2[k] = s;
      if (s < d_min) d_min = s;
    }

    if (adapt && !silent_think) {
      if (cooldown2 > 0) cooldown2--;
      Real ze2 = Real(0);
      for (int j = 0; j < z_dim; j++) ze2 += z_join[j] * z_join[j];
      if (active2 == 0) {
        if (ze2 > Real(0.04)) {
          int k = active2++;
          for (int j = 0; j < Z_JOIN; j++) c2[k][j] = (j < z_dim) ? z_join[j] : Real(0);
          beta2[k] = g.initial;
          value[k] = rho_col[k] = myelin[k] = h[k][0] = h[k][1] = Real(0);
          d2[k] = d_min = nov2 = Real(0);
          cooldown2 = 20;
        }
      } else {
        Real cd = d_min > Real(16) ? Real(16) : d_min;
        nov2 = Real(0.84) * nov2 + Real(0.16) * cd;
        if (active2 < cap && cooldown2 == 0 && nov2 > g.theta_grow && ze2 > Real(0.04)) {
          int k = active2++;
          for (int j = 0; j < Z_JOIN; j++) c2[k][j] = (j < z_dim) ? z_join[j] : Real(0);
          beta2[k] = g.initial;
          value[k] = rho_col[k] = myelin[k] = h[k][0] = h[k][1] = Real(0);
          d2[k] = d_min = nov2 = Real(0);
          cooldown2 = 20;
        }
      }
    }

    total_act = Real(0);
    weighted_mastery = Real(0);
    Real vt = Real(0);
    Real sum_a = Real(0);
    if (active2 > 0) {
      Real a_raw[K2_MAX];
      for (int k = 0; k < active2; k++) {
        Real ak = av_exp(-beta2[k] * d2[k]);
        a_raw[k] = ak;
        sum_a += ak;
      }
      Real den = g.eps0 + sum_a;
      for (int k = 0; k < active2; k++) {
        p_col[k] = a_raw[k] / den;
        total_act += p_col[k];
        weighted_mastery += p_col[k] * rho_col[k];
        vt += p_col[k] * value[k];
      }
    }
    for (int k = active2; k < cap; k++) p_col[k] = Real(0);

    Real a2 = sum_a * sum_a;
    Real g_fam = a2 / (g.eps_fam * g.eps_fam + a2);
    g_fam_last = g_fam;

    if (has_echo) {
      delta = (r_int - baseline) + g.gamma_V * (vt - Vprev);
      Vprev = vt;
      mod = av_tanh(g.b[56] * delta);
      if (adapt && plastic) {
        for (int k = 0; k < active2; k++) {
          Real plast_k = Real(1) - Real(0.95) * myelin[k];
          Real rv = g.lr_V * p_col[k] * plast_k;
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
    Real target_beta_base = Real(0.50) + Real(5.00) * av_gate(g.b[49] + g.b[50] * speed);
    Real jitter_col = (adapt && !listen_mode && !silent_think)
                          ? Real(0.04) * av_gate(g.b[39]) * av_soft(randomSum / av_sqrt(Real(N_VOC)))
                          : Real(0);

    Real fire_atp = Real(0);
    for (int k = 0; k < active2; k++) {
      Real pk = p_col[k];
      Real e0 = h[k][0], i0 = h[k][1];
      Real r0 = g.W[0][0]*e0 + g.W[0][1]*i0 + g.U[0][0]*pk + g.U[0][1]*aud_low + g.U[0][2]*aud_high + jitter_col;
      Real r1 = g.W[1][0]*e0 + g.W[1][1]*i0 + g.U[1][0]*pk + g.U[1][1]*aud_low + g.U[1][2]*aud_high - jitter_col;
      h[k][0] = (Real(1) - g.alpha[0])*e0 + g.alpha[0]*av_tanh(r0);
      h[k][1] = (Real(1) - g.alpha[1])*i0 + g.alpha[1]*av_tanh(r1);
      fire_atp += av_sqrt(pk * (h[k][0]*h[k][0] + h[k][1]*h[k][1]) + Real(1e-8));

      if (has_echo && plastic) {
        Real rho_lr = (match_t < rho_col[k]) ? Real(0.08) : Real(0.05);
        rho_col[k] += rho_lr * pk * (match_t - rho_col[k]);
        Real m_tgt = av_gate(Real(7) * (rho_col[k] - g.myelin_thresh));
        Real mr = (m_tgt < myelin[k]) ? (Real(2.5) * g.myelin_rate) : g.myelin_rate;
        myelin[k] = av_clamp(myelin[k] + mr * pk * (m_tgt - myelin[k]), Real(0), Real(1));
      }
      if (adapt && !listen_mode && !silent_think) {
        Real plast_k = Real(1) - Real(0.95) * myelin[k];
        Real col_tgt_beta = target_beta_base * (Real(0.45) + Real(1.15) * rho_col[k]);
        beta2[k] = av_clamp(beta2[k] + g.sharpen * pk * plast_k * (col_tgt_beta - beta2[k]), Real(0.25), Real(8.5));
        for (int j = 0; j < z_dim; j++) {
          c2[k][j] += g.pull * pk * plast_k * (z_join[j] - c2[k][j]);
        }
      }
      feat[2 * k] = pk * h[k][0];
      feat[2 * k + 1] = pk * h[k][1];
    }
    for (int k = active2; k < cap; k++) { feat[2*k] = Real(0); feat[2*k+1] = Real(0); }

    Real remod_sum = Real(0), dither_sum = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      Channel &c = ch[i];
      auto ch_g = [&](int j) -> Real { return av_gate(g.b[j] + g.b[j+1]*c.r + g.b[j+2]*mean_r); };
      Real m_gain = Real(0.12) + Real(2.48) * ch_g(35);
      Real mastery_quiet = Real(1) - av_gate(g.b[57]) * av_clamp(weighted_mastery, Real(0), Real(1));
      Real sigma = (adapt && !listen_mode && !silent_think)
                       ? (Real(0.010) + Real(0.24) * ch_g(38) * mastery_quiet)
                       : Real(0);
      Real p_lr = Real(0.02) + Real(1.98) * ch_g(41);
      Real xi = (adapt && !listen_mode && !silent_think) ? (sigma * c.color) : Real(0);
      c.dq = silent_think ? Real(0) : c.vel.read(m_vel[i], first_step, adapt);

      Real u_col = Real(0), u_dend = Real(0), u_prop = Real(0);
      int active_dyn = 2 * active2;
      for (int slot = 0; slot < active_dyn; slot++) {
        int col_idx = slot >> 1;
        Real pre = feat[slot];
        Syn &s = c.syn[slot];
        u_col += s.w * pre;
        if (plastic && has_echo) {
          if (p_col[col_idx] < Real(0.02)) continue;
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

      // Compositional Dendrites over Z_JOIN (vis + A1 temporal trace!)
      for (int j = 0; j < z_dim; j++) {
        Real pre = g_fam * z_join[j];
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
      Real cmd_u = av_tanh(m_gain * u_total + xi);
      if (listen_mode) {
        out_u[i] = Real(0);
        c.prev_u = Real(0);
      } else if (silent_think) {
        // Strictly overt-silent inner thought! Stores internal efference for subvocal auditory prediction!
        out_u[i] = Real(0);
        c.prev_u = cmd_u;
      } else {
        out_u[i] = cmd_u;
        c.prev_u = cmd_u;
      }
      dither_sum += sigma * sigma + Real(0.08) * cmd_u * cmd_u;
    }

    if (trace_update && !silent_think) {
      update_auditory_trace(self_aud_only, Real(1));
    } else if (silent_think && g.use_inner) {
      Real u_int[N_VOC], imag_aud[B_AUD];
      for (int i = 0; i < N_VOC; i++) u_int[i] = ch[i].prev_u;
      predict_aud_from_u(u_int, imag_aud);
      update_auditory_trace(imag_aud, g.inner_gain);
    }

    atp_col = Real(0.14) * (Real(active1 + active2) / Real(24)) + Real(0.45) * (fire_atp / Real(8));
    atp_remodel = Real(120) * (remod_sum / Real(N_VOC * 48));
    atp_dither = Real(1.5) * (dither_sum / Real(N_VOC));
    atp_total = atp_col + atp_remodel + atp_dither;
    first_step = false;
  }
};

struct KindergartenWorld {
  Real Q_throat[N_VOC][N_VOC];
  Real ch_gain[N_VOC];
  Real m_pos[N_VOC], m_vel[N_VOC], prev_u[N_VOC];
  Real room[B_AUD];

  // K1: G x G 2-Syllable Compositional Sentence World:
  // Attr s -> Syllable 1 vocal target (full 4D word!), Obj c -> Syllable 2 vocal target (full 4D word!)
  int grid_G;
  Real attr_vis[6][4], obj_vis[6][4];
  Real attr_voc[6][N_VOC], obj_voc[6][N_VOC];

  // K2: 2-Step Silent Inner-Speech Reasoning Pairs (4 chains: X_m -> S1_m -> S2_m, ZERO direct X_m -> S2_m!)
  Real chain_vis[4][B_VIS];
  Real chain_s1_voc[4][N_VOC];
  Real chain_s2_voc[4][N_VOC];

  // K3: Nonlinear Multi-Radical Complex Glyphs (XOR-like part binding: 64 glyphs for extreme 8->128 scaling!)
  Real glyph_vis[MAX_GLYPHS][B_VIS];
  Real glyph_voc[MAX_GLYPHS][N_VOC];

  // Truly OOD (>1) unknown glyphs
  Real ood_vis[2][B_VIS];

  AV4_HD void init(uint64_t seed, int G_dim = 4) {
    grid_G = G_dim;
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

    auto draw_part_vis = [&](Real arr[6][4]) {
      for (int m = 0; m < grid_G; m++) {
        for (int tr = 0; tr < 64; tr++) {
          Real n2 = Real(0);
          for (int j = 0; j < 4; j++) { arr[m][j] = rng.normal(); n2 += arr[m][j]*arr[m][j]; }
          Real inv = Real(1) / av_sqrt(n2 + Real(1e-8));
          for (int j = 0; j < 4; j++) arr[m][j] *= inv;
          bool ok = true;
          Real max_d = grid_G <= 4 ? Real(0.25) : Real(0.55);
          for (int p = 0; p < m; p++) {
            Real dot = Real(0);
            for (int j = 0; j < 4; j++) dot += arr[m][j] * arr[p][j];
            if (dot > max_d) { ok = false; break; }
          }
          if (ok) break;
        }
      }
    };
    auto draw_words = [&](Real arr[][N_VOC], int count, Real max_dot) {
      for (int m = 0; m < count; m++) {
        for (int tr = 0; tr < 48; tr++) {
          Real n2 = Real(0);
          for (int i = 0; i < N_VOC; i++) { arr[m][i] = rng.normal(); n2 += arr[m][i]*arr[m][i]; }
          Real inv = Real(0.85) / av_sqrt(n2 + Real(1e-8));
          for (int i = 0; i < N_VOC; i++) arr[m][i] *= inv;
          bool ok = true;
          for (int p = 0; p < m; p++) {
            Real d = Real(0);
            for (int i = 0; i < N_VOC; i++) d += arr[m][i] * arr[p][i];
            if (d > max_dot * Real(0.72)) { ok = false; break; }
          }
          if (ok) break;
        }
      }
    };
    draw_part_vis(attr_vis);
    draw_part_vis(obj_vis);
    draw_words(attr_voc, grid_G, Real(0.35));
    draw_words(obj_voc, grid_G, Real(0.35));

    // K2: 4 reasoning chains X_m -> S1_m -> S2_m
    for (int m = 0; m < 4; m++) {
      for (int tr = 0; tr < 48; tr++) {
        Real n2 = Real(0);
        for (int j = 0; j < B_VIS; j++) { chain_vis[m][j] = rng.normal(); n2 += chain_vis[m][j]*chain_vis[m][j]; }
        Real inv = Real(1.05) / av_sqrt(n2 + Real(1e-8));
        for (int j = 0; j < B_VIS; j++) chain_vis[m][j] *= inv;
        bool ok = true;
        for (int p = 0; p < m; p++) {
          Real d = Real(0);
          for (int j = 0; j < B_VIS; j++) d += chain_vis[m][j] * chain_vis[p][j];
          if (d > Real(0.35)) { ok = false; break; }
        }
        if (ok) break;
      }
    }
    draw_words(chain_s1_voc, 4, Real(0.20));
    draw_words(chain_s2_voc, 4, Real(0.20));

    // K3: 64 nonlinear multi-radical complex glyphs (unrelated arbitrary visual-vocal bindings!)
    for (int m = 0; m < MAX_GLYPHS; m++) {
      for (int tr = 0; tr < 48; tr++) {
        Real n2 = Real(0);
        for (int j = 0; j < B_VIS; j++) { glyph_vis[m][j] = rng.normal(); n2 += glyph_vis[m][j]*glyph_vis[m][j]; }
        Real inv = Real(1) / av_sqrt(n2 + Real(1e-8));
        for (int j = 0; j < B_VIS; j++) glyph_vis[m][j] *= inv;
        bool ok = true;
        for (int p = 0; p < m; p++) {
          Real dot = Real(0);
          for (int j = 0; j < B_VIS; j++) dot += glyph_vis[m][j] * glyph_vis[p][j];
          if (dot > Real(0.66)) { ok = false; break; }
        }
        if (ok) break;
      }
    }
    draw_words(glyph_voc, MAX_GLYPHS, Real(0.75));

    // 2 Truly OOD (>1) unknown glyphs
    for (int o = 0; o < 2; o++) {
      for (int tr = 0; tr < 64; tr++) {
        Real n2 = Real(0);
        for (int j = 0; j < B_VIS; j++) { ood_vis[o][j] = rng.normal(); n2 += ood_vis[o][j]*ood_vis[o][j]; }
        Real inv = Real(1.90) / av_sqrt(n2 + Real(1e-8));
        for (int j = 0; j < B_VIS; j++) ood_vis[o][j] *= inv;
        bool ok = true;
        for (int s = 0; s < grid_G && ok; s++)
          for (int c = 0; c < grid_G; c++) {
            Real d2 = Real(0);
            for (int j = 0; j < 4; j++) {
              Real ea = ood_vis[o][j] - Real(0.70710678) * attr_vis[s][j];
              Real eb = ood_vis[o][4+j] - Real(0.70710678) * obj_vis[c][j];
              d2 += ea*ea + eb*eb;
            }
            if (d2 < Real(2.9)) { ok = false; break; }
          }
        if (ok) break;
      }
    }
  }

  AV4_HD void synthesize_cochlea(const Real y_vec[N_VOC], Real spec[B_AUD], Real &amp_out) const {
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

  AV4_HD void scene_vec(int s, int c, Real out[B_VIS]) const {
    for (int j = 0; j < 4; j++) {
      out[j]     = Real(0.70710678) * attr_vis[s][j];
      out[4 + j] = Real(0.70710678) * obj_vis[c][j];
    }
  }

  AV4_HD void step_physics(const Real u_cmd[N_VOC], const Real teach[B_AUD], Rng &rng,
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

AV4_HD inline Real spec_match_4(const Real a[B_AUD], const Real b[B_AUD]) {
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

struct AV4Result {
  Real fitness;
  Real skill_raw;
  Real sent_seen_syl1;
  Real sent_seen_syl2;
  Real sent_seen_full;     // Geometric mean sqrt(syl1 * syl2) -> requires BOTH syllables in order!
  Real sent_unseen_syl1;
  Real sent_unseen_syl2;
  Real sent_unseen_full;   // 4 HELD-OUT ZERO-SHOT 2-SYLLABLE SENTENCES!
  Real inner_chain_match;  // 2-Step Overt-Silent Inner-Speech Reasoning: Visual_X -> [u===0 S1] -> S2!
  Real inner_max_u;        // Audit: strictly 0.0 during silent thinking!
  Real glyph_retain;       // 8 Nonlinear multi-radical glyphs retention
  Real ood_amp;
  Real ood_silence;
  Real mean_atp;
  Real active_cols1;
  Real active_cols2;
  // Blind Extreme Capacity Scaling Suite (cap = 8 -> 16 -> 32 -> 64 -> 128 on CPU!)
  Real glyph64_mean;
  Real glyph64_early16;
  Real glyph64_mastered;   // out of 64 complex nonlinear glyphs!
  Real glyph64_cols;
  Real sent6x6_unseen_full;// 12 HELD-OUT UNSEEN 2-SYLLABLE SENTENCES on 6x6 grid!
  uint64_t trace_hash;
};

// Pure-readout of a 2-Syllable Continuous Sentence (ZERO external phase/clock signal!)
// First half (t=0..44): agent speaks Syllable 1 while its own sound fills A1 a_trace;
// Second half (t=45..89): same visual scene + filled a_trace -> agent transitions to Syllable 2!
AV4_HD inline void readout_sentence(const AV4Brain &src_b, const KindergartenWorld &src_w,
                                    AV4Brain &br, KindergartenWorld &w,
                                    const Real vis_scene[B_VIS],
                                    const Real syl1_aud[B_AUD], const Real syl2_aud[B_AUD],
                                    uint64_t seed, Real &m1_out, Real &m2_out, uint64_t &hash_io) {
  br = src_b; w = src_w;
  Rng rng(seed);
  br.reset_episode_state();
  for (int i = 0; i < N_VOC; i++) { w.m_pos[i] = w.m_vel[i] = w.prev_u[i] = Real(0); }
  for (int b = 0; b < B_AUD; b++) w.room[b] = Real(0);
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u[N_VOC]{}, vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{};
  Real sm1 = Real(0), sm2 = Real(0);
  int c1 = 0, c2 = 0;
  for (int t = 0; t < 90; t++) {
    for (int j = 0; j < B_VIS; j++) vis[j] = vis_scene[j] + Real(0.02) * rng.normal();
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    // Notice: NO external clock or phase cue! Only self-produced audio fills a_trace once Syllable 1 rings!
    bool feed_trace = (t >= 20 && t < 48);
    br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, false, false, false, feed_trace, false, u);
    if (t >= 18 && t < 44) { sm1 += spec_match_4(self_s, syl1_aud); c1++; }
    if (t >= 60 && t < 88) {
      sm2 += spec_match_4(self_s, syl2_aud); c2++;
      int q = int(u[0] * Real(10000));
      hash_io = (hash_io ^ uint64_t(q + 32768)) * 1099511628211ULL;
    }
  }
  m1_out = sm1 / Real(c1);
  m2_out = sm2 / Real(c2);
}

AV4_HD inline void readout_single_4(const AV4Brain &src_b, const KindergartenWorld &src_w,
                                    AV4Brain &br, KindergartenWorld &w,
                                    const Real vis_v[B_VIS], const Real tgt_aud[B_AUD],
                                    uint64_t seed, Real &m_out, Real &amp_out, uint64_t &hash_io) {
  br = src_b; w = src_w;
  Rng rng(seed);
  br.reset_episode_state();
  for (int i = 0; i < N_VOC; i++) { w.m_pos[i] = w.m_vel[i] = w.prev_u[i] = Real(0); }
  for (int b = 0; b < B_AUD; b++) w.room[b] = Real(0);
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u[N_VOC]{}, vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{};
  Real sm = Real(0), sa_sum = Real(0);
  int cnt = 0;
  for (int t = 0; t < 65; t++) {
    for (int j = 0; j < B_VIS; j++) vis[j] = vis_v[j] + Real(0.02) * rng.normal();
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, false, false, false, false, false, u);
    if (t >= 25) {
      sm += spec_match_4(self_s, tgt_aud);
      sa_sum += sa; cnt++;
      int q = int(u[0] * Real(10000));
      hash_io = (hash_io ^ uint64_t(q + 32768)) * 1099511628211ULL;
    }
  }
  m_out = sm / Real(cnt);
  amp_out = sa_sum / Real(cnt);
}

// 2-Step Silent Inner-Speech Reasoning Readout:
// Visual_X -> [25 ticks STRICTLY SILENT inner thought u===0 predicting S1 into A1 a_trace] -> [blank vision, overt speech S2!]
AV4_HD inline void readout_inner_chain(const AV4Brain &src_b, const KindergartenWorld &src_w,
                                       AV4Brain &br, KindergartenWorld &w,
                                       const Real vis_x[B_VIS], const Real s2_aud[B_AUD],
                                       uint64_t seed, Real &m2_out, Real &max_u_out, uint64_t &hash_io) {
  br = src_b; w = src_w;
  Rng rng(seed);
  br.reset_episode_state();
  for (int i = 0; i < N_VOC; i++) { w.m_pos[i] = w.m_vel[i] = w.prev_u[i] = Real(0); }
  for (int b = 0; b < B_AUD; b++) w.room[b] = Real(0);
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u[N_VOC]{}, vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{};
  Real mu = Real(0);
  // Step 1: Strictly overt-silent inner thought ("seeing X -> silently hearing S1 in mind's ear")
  for (int t = 0; t < 28; t++) {
    for (int j = 0; j < B_VIS; j++) vis[j] = vis_x[j] + Real(0.02) * rng.normal();
    br.tick(vis, zero_s, zero_s, w.m_pos, w.m_vel, nz, false, false, false, false, true, u);
    for (int i = 0; i < N_VOC; i++) { Real a = av_abs(u[i]); if (a > mu) mu = a; }
  }
  // Step 2: Vision fades to neutral; brain speaks S2 aloud driven by its own inner-speech trace a_trace!
  Real sm = Real(0); int cnt = 0;
  for (int t = 0; t < 60; t++) {
    for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.02) * rng.normal();
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, false, false, false, false, false, u);
    if (t >= 22) {
      sm += spec_match_4(self_s, s2_aud); cnt++;
      int q = int(u[0] * Real(10000));
      hash_io = (hash_io ^ uint64_t(q + 32768)) * 1099511628211ULL;
    }
  }
  m2_out = sm / Real(cnt);
  max_u_out = mu;
}

AV4_HD inline AV4Result evaluate_av4_buf(AV4Brain &br, AV4Brain &br_c, KindergartenWorld &w, KindergartenWorld &w_c,
                                         const float *dna, int arm, uint64_t seed,
                                         int cap_override = 24, bool run_scaling_suite = false) {
  w.init(seed, 4);
  br.init(dna, arm, cap_override);
  Rng rng(seed ^ 0x517cc1b727220a95ULL);

  Real vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{}, zero_s[B_AUD]{}, u[N_VOC]{}, nz[N_VOC]{};
  Real s1_t[B_AUD]{}, s2_t[B_AUD]{}, clean_v[B_VIS]{};
  uint64_t th = 1469598103934665603ULL;
  Real atp_sum = Real(0); int atp_cnt = 0;

  // Phase 1: Vocal Babbling (350 ticks)
  for (int t = 0; t < 350; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng.normal();
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, true, true, false, false, false, u);
    atp_sum += br.atp_total; atp_cnt++;
  }

  // Phase 2: 2-Syllable Continuous Sentences (4x4 grid, teach 12 combos, hold out 4 diagonals (0,0)..(3,3)!)
  constexpr int SEEN12[12][2] = {{0,1},{0,2},{0,3},{1,0},{1,2},{1,3},{2,0},{2,1},{2,3},{3,0},{3,1},{3,2}};
  for (int rnd = 0; rnd < 3; rnd++) {
    int ord[12]; for (int i = 0; i < 12; i++) ord[i] = i;
    for (int k = 11; k > 0; k--) { int sw = int(rng.next_u64() % uint64_t(k + 1)); int t = ord[k]; ord[k] = ord[sw]; ord[sw] = t; }
    for (int ii = 0; ii < 12; ii++) {
      int s = SEEN12[ord[ii]][0], c = SEEN12[ord[ii]][1];
      w.scene_vec(s, c, clean_v);
      Real da = Real(0);
      w.synthesize_cochlea(w.attr_voc[s], s1_t, da);
      w.synthesize_cochlea(w.obj_voc[c], s2_t, da);
      br.reset_episode_state();
      // Syllable 1 bout: a_trace == 0 -> learn Attr s
      for (int tt = 0; tt < 75; tt++) {
        bool listen = (tt < 24);
        for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
        for (int j = 0; j < B_VIS; j++) vis[j] = clean_v[j] + Real(0.025) * rng.normal();
        Real sa = Real(0);
        w.step_physics(u, listen ? s1_t : zero_s, rng, aud, self_s, sa);
        br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, true, true, listen, false, false, u);
        atp_sum += br.atp_total; atp_cnt++;
      }
      // Transition: Syllable 1 audio fills A1 temporal trace a_trace!
      for (int tt = 0; tt < 15; tt++) br.update_auditory_trace(s1_t, Real(1));
      // Syllable 2 bout: SAME visual scene + a_trace(Syl1) -> learn Obj c!
      for (int tt = 0; tt < 75; tt++) {
        bool listen = (tt < 24);
        for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
        for (int j = 0; j < B_VIS; j++) vis[j] = clean_v[j] + Real(0.025) * rng.normal();
        Real sa = Real(0);
        w.step_physics(u, listen ? s2_t : zero_s, rng, aud, self_s, sa);
        br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, true, true, listen, false, false, u);
        atp_sum += br.atp_total; atp_cnt++;
      }
    }
  }

  // Readout K1: Seen & 4 Held-Out ZERO-SHOT UNSEEN 2-Syllable Sentences + OOD Silence
  AV4Result res{};
  Real sm1 = Real(0), sm2 = Real(0), um1 = Real(0), um2 = Real(0);
  for (int ii = 0; ii < 12; ii++) {
    int s = SEEN12[ii][0], c = SEEN12[ii][1];
    w.scene_vec(s, c, clean_v);
    Real da = Real(0);
    w.synthesize_cochlea(w.attr_voc[s], s1_t, da);
    w.synthesize_cochlea(w.obj_voc[c], s2_t, da);
    Real m1, m2;
    readout_sentence(br, w, br_c, w_c, clean_v, s1_t, s2_t, seed ^ uint64_t(100 + ii), m1, m2, th);
    sm1 += m1; sm2 += m2;
  }
  for (int ii = 0; ii < 4; ii++) {
    w.scene_vec(ii, ii, clean_v);
    Real da = Real(0);
    w.synthesize_cochlea(w.attr_voc[ii], s1_t, da);
    w.synthesize_cochlea(w.obj_voc[ii], s2_t, da);
    Real m1, m2;
    readout_sentence(br, w, br_c, w_c, clean_v, s1_t, s2_t, seed ^ uint64_t(200 + ii), m1, m2, th);
    um1 += m1; um2 += m2;
  }
  res.sent_seen_syl1 = sm1 / Real(12);
  res.sent_seen_syl2 = sm2 / Real(12);
  res.sent_seen_full = av_sqrt(res.sent_seen_syl1 * res.sent_seen_syl2);
  res.sent_unseen_syl1 = um1 / Real(4);
  res.sent_unseen_syl2 = um2 / Real(4);
  res.sent_unseen_full = av_sqrt(res.sent_unseen_syl1 * res.sent_unseen_syl2);

  Real oa = Real(0), os = Real(0);
  for (int o = 0; o < 2; o++) {
    Real mt, ap;
    readout_single_4(br, w, br_c, w_c, w.ood_vis[o], zero_s, seed ^ uint64_t(300 + o), mt, ap, th);
    oa += ap; if (ap < Real(0.10)) os += Real(1);
  }
  res.ood_amp = oa * Real(0.5);
  res.ood_silence = os * Real(0.5);

  // Save active column counts from Phase 2 before reusing br buffer (zero GPU stack overhead!)
  res.active_cols1 = Real(br.active1);
  res.active_cols2 = Real(br.active2);

  // Phase 3: K2 — 2-Step Reasoning Facts (Rule A: Visual_X -> S1; Rule B: Hear S1 -> Speak S2; ZERO direct X -> S2!)
  br.init(dna, arm, cap_override);
  for (int t = 0; t < 250; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng.normal();
    Real sa = Real(0); w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, true, true, false, false, false, u);
  }
  for (int rnd = 0; rnd < 3; rnd++) {
    for (int m = 0; m < 4; m++) {
      Real da = Real(0);
      w.synthesize_cochlea(w.chain_s1_voc[m], s1_t, da);
      w.synthesize_cochlea(w.chain_s2_voc[m], s2_t, da);
      // Rule A: Visual_X -> S1 (a_trace == 0)
      br.reset_episode_state();
      for (int tt = 0; tt < 75; tt++) {
        bool listen = (tt < 24);
        for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
        for (int j = 0; j < B_VIS; j++) vis[j] = w.chain_vis[m][j] + Real(0.02) * rng.normal();
        Real sa = Real(0); w.step_physics(u, listen ? s1_t : zero_s, rng, aud, self_s, sa);
        br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, true, true, listen, false, false, u);
      }
      // Rule B: Hear S1 (neutral vision, a_trace = S1) -> Speak S2!
      br.reset_episode_state();
      for (int tt = 0; tt < 15; tt++) br.update_auditory_trace(s1_t, Real(1));
      for (int tt = 0; tt < 75; tt++) {
        bool listen = (tt < 24);
        for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
        for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.02) * rng.normal();
        Real sa = Real(0); w.step_physics(u, listen ? s2_t : zero_s, rng, aud, self_s, sa);
        br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, true, true, listen, false, false, u);
      }
    }
  }
  Real im_sum = Real(0), max_iu = Real(0);
  for (int m = 0; m < 4; m++) {
    Real da = Real(0); w.synthesize_cochlea(w.chain_s2_voc[m], s2_t, da);
    Real mc, mu;
    readout_inner_chain(br, w, br_c, w_c, w.chain_vis[m], s2_t, seed ^ uint64_t(400 + m), mc, mu, th);
    im_sum += mc; if (mu > max_iu) max_iu = mu;
  }
  res.inner_chain_match = im_sum * Real(0.25);
  res.inner_max_u = max_iu;

  // Phase 4: K3 — 8 Sequential Nonlinear Multi-Radical Glyphs (directly pressures high-capacity column growth!)
  br.init(dna, arm, cap_override);
  for (int t = 0; t < 200; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng.normal();
    Real sa = Real(0); w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, true, true, false, false, false, u);
  }
  for (int m = 0; m < 8; m++) {
    Real da = Real(0); w.synthesize_cochlea(w.glyph_voc[m], s1_t, da);
    for (int r = 0; r < 2; r++) {
      for (int tt = 0; tt < 75; tt++) {
        bool listen = (tt < 24);
        for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
        for (int j = 0; j < B_VIS; j++) vis[j] = w.glyph_vis[m][j] + Real(0.02) * rng.normal();
        Real sa = Real(0); w.step_physics(u, listen ? s1_t : zero_s, rng, aud, self_s, sa);
        br.tick(vis, aud, self_s, w.m_pos, w.m_vel, nz, true, true, listen, false, false, u);
      }
    }
  }
  Real gm = Real(0);
  for (int m = 0; m < 8; m++) {
    Real da = Real(0); w.synthesize_cochlea(w.glyph_voc[m], s1_t, da);
    Real mt, ap;
    readout_single_4(br, w, br_c, w_c, w.glyph_vis[m], s1_t, seed ^ uint64_t(500 + m), mt, ap, th);
    gm += mt;
  }
  res.glyph_retain = gm / Real(8);
  res.mean_atp = atp_sum / Real(atp_cnt);

  Real S_quiet = av_clamp(Real(1) - Real(1.3) * res.ood_amp, Real(0), Real(1));
  res.skill_raw = Real(1.6) * res.sent_seen_full +
                  Real(2.2) * res.sent_unseen_full +
                  Real(2.0) * res.inner_chain_match +
                  Real(1.5) * res.glyph_retain +
                  Real(1.2) * res.sent_seen_full * S_quiet;
  res.fitness = res.skill_raw / (Real(1) + Real(0.25) * res.mean_atp);

#ifndef __CUDA_ARCH__
  if (run_scaling_suite) {
    // S1: EXTREME 64-NONLINEAR-GLYPH LIFELONG STREAM (cap = 8 -> 16 -> 32 -> 64 -> 128!)
    AV4Brain br64;
    KindergartenWorld w64;
    w64.init(seed ^ 0x13579BDFULL, 6);
    br64.init(dna, arm, cap_override);
    Rng rng64(seed ^ 0x2468ACE0ULL);
    for (int t = 0; t < 250; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rng64.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng64.normal();
      Real sa = Real(0); w64.step_physics(u, zero_s, rng64, aud, self_s, sa);
      br64.tick(vis, aud, self_s, w64.m_pos, w64.m_vel, nz, true, true, false, false, false, u);
    }
    for (int m = 0; m < 64; m++) {
      Real da = Real(0); w64.synthesize_cochlea(w64.glyph_voc[m], s1_t, da);
      for (int r = 0; r < 2; r++) {
        for (int tt = 0; tt < 75; tt++) {
          bool listen = (tt < 24);
          for (int i = 0; i < N_VOC; i++) nz[i] = rng64.normal();
          for (int j = 0; j < B_VIS; j++) vis[j] = w64.glyph_vis[m][j] + Real(0.02) * rng64.normal();
          Real sa = Real(0); w64.step_physics(u, listen ? s1_t : zero_s, rng64, aud, self_s, sa);
          br64.tick(vis, aud, self_s, w64.m_pos, w64.m_vel, nz, true, true, listen, false, false, u);
        }
      }
    }
    Real m64 = Real(0), e16 = Real(0), cnt64 = Real(0);
    for (int m = 0; m < 64; m++) {
      Real da = Real(0); w64.synthesize_cochlea(w64.glyph_voc[m], s1_t, da);
      Real mt, ap;
      readout_single_4(br64, w64, br_c, w_c, w64.glyph_vis[m], s1_t, seed ^ uint64_t(1000 + m), mt, ap, th);
      m64 += mt;
      if (m < 16) e16 += mt;
      if (mt >= Real(0.65)) cnt64 += Real(1);
    }
    res.glyph64_mean = m64 / Real(64);
    res.glyph64_early16 = e16 / Real(16);
    res.glyph64_mastered = cnt64;
    res.glyph64_cols = Real(br64.active2);

    // S2: 6x6 = 36 2-Syllable Compositional Sentences (teach 24, hold out 12 UNSEEN 2-syllable sentences!)
    AV4Brain br6;
    br6.init(dna, arm, cap_override);
    Rng rng6(seed ^ 0x77665544ULL);
    for (int t = 0; t < 250; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rng6.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng6.normal();
      Real sa = Real(0); w64.step_physics(u, zero_s, rng6, aud, self_s, sa);
      br6.tick(vis, aud, self_s, w64.m_pos, w64.m_vel, nz, true, true, false, false, false, u);
    }
    for (int r = 0; r < 2; r++) {
      for (int s = 0; s < 6; s++) {
        for (int c = 0; c < 6; c++) {
          if ((s + c) % 3 == 0) continue;
          w64.scene_vec(s, c, clean_v);
          Real da = Real(0);
          w64.synthesize_cochlea(w64.attr_voc[s], s1_t, da);
          w64.synthesize_cochlea(w64.obj_voc[c], s2_t, da);
          br6.reset_episode_state();
          for (int tt = 0; tt < 70; tt++) {
            bool listen = (tt < 22);
            for (int i = 0; i < N_VOC; i++) nz[i] = rng6.normal();
            for (int j = 0; j < B_VIS; j++) vis[j] = clean_v[j] + Real(0.02) * rng6.normal();
            Real sa = Real(0); w64.step_physics(u, listen ? s1_t : zero_s, rng6, aud, self_s, sa);
            br6.tick(vis, aud, self_s, w64.m_pos, w64.m_vel, nz, true, true, listen, false, false, u);
          }
          for (int tt = 0; tt < 15; tt++) br6.update_auditory_trace(s1_t, Real(1));
          for (int tt = 0; tt < 70; tt++) {
            bool listen = (tt < 22);
            for (int i = 0; i < N_VOC; i++) nz[i] = rng6.normal();
            for (int j = 0; j < B_VIS; j++) vis[j] = clean_v[j] + Real(0.02) * rng6.normal();
            Real sa = Real(0); w64.step_physics(u, listen ? s2_t : zero_s, rng6, aud, self_s, sa);
            br6.tick(vis, aud, self_s, w64.m_pos, w64.m_vel, nz, true, true, listen, false, false, u);
          }
        }
      }
    }
    Real u1 = Real(0), u2 = Real(0);
    for (int s = 0; s < 6; s++) {
      for (int c = 0; c < 6; c++) {
        if ((s + c) % 3 != 0) continue;
        w64.scene_vec(s, c, clean_v);
        Real da = Real(0);
        w64.synthesize_cochlea(w64.attr_voc[s], s1_t, da);
        w64.synthesize_cochlea(w64.obj_voc[c], s2_t, da);
        Real m1, m2;
        readout_sentence(br6, w64, br_c, w_c, clean_v, s1_t, s2_t, seed ^ uint64_t(1500 + s*6 + c), m1, m2, th);
        u1 += m1; u2 += m2;
      }
    }
    res.sent6x6_unseen_full = av_sqrt((u1 / Real(12)) * (u2 / Real(12)));
  }
#endif

  res.trace_hash = th;
  return res;
}

inline AV4Result evaluate_av4(const float *dna, int arm, uint64_t seed,
                              int cap_override = 24, bool run_scaling_suite = false) {
  AV4Brain br, br_c;
  KindergartenWorld w, w_c;
  return evaluate_av4_buf(br, br_c, w, w_c, dna, arm, seed, cap_override, run_scaling_suite);
}

} // namespace av4
