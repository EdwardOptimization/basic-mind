#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define AV2D_HD __host__ __device__
#else
#define AV2D_HD
#endif

namespace av2d {

#ifdef AV_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD = 88;
constexpr int N_VOC = 4;
constexpr int B_AUD = 8;
constexpr int B_VIS = 8;
constexpr int K_MAX = 128;                   // Extreme Scaling Up: cap = 8 -> 16 -> 32 -> 64 -> 128!
constexpr int DYN_MAX = 2 * K_MAX;           // 256 microcolumn E/I features
constexpr int J_MAX = DYN_MAX + B_VIS + 1;   // 265 synapses per vocal channel (cols + dendrites + proprio)
constexpr int MAX_LIFE_CONCEPTS = 64;        // 64-concept lifelong sequential anti-forgetting stream!
constexpr int HIPP_CAP = 4;                  // Hippocampal brief replay buffer for overt-silent Dream

AV2D_HD inline Real av_sqrt(Real x) { return std::sqrt(x); }
AV2D_HD inline Real av_exp(Real x) { return std::exp(x); }
AV2D_HD inline Real av_tanh(Real x) { return std::tanh(x); }
AV2D_HD inline Real av_abs(Real x) { return std::fabs(x); }
AV2D_HD inline Real av_log1p(Real x) { return std::log1p(x); }
AV2D_HD inline Real av_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
AV2D_HD inline Real av_soft(Real x) { return x / av_sqrt(Real(1) + x * x); }
AV2D_HD inline Real av_gate(Real x) { return Real(0.5) + Real(0.5) * av_tanh(x); }
AV2D_HD inline Real av_symlog(Real x) {
  Real ax = av_abs(x);
  Real l = av_log1p(ax);
  return x < Real(0) ? -l : l;
}

struct Rng {
  uint64_t s;
  AV2D_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  AV2D_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  AV2D_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  AV2D_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return av_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

// Genome layout:
//  0..55: b[0..59] (skipping unused 52..55 -> 56 floats)
// 56..59: W[2][2] (4 floats)
// 60..65: U[2][3] (6 floats)
// 66..67: alpha[2] (2 floats)
// 68: lr_V, 69: gamma_V, 70: eps0, 71: theta_grow, 72: myelin_rate, 73: myelin_thresh
// 74: gaze_gain, 75: gaze_damp, 76: social_weight, 77: dream_lr, 78: demyelin_boost
// 79: w_dend_gain, 80: dend_lr, 81: eps_fam (3 floats = +12 B for Dual-Pathway arms C & D!)
// Total active net_bytes: Holistic (A/B) = 79*4 = 316 B; Dual-Pathway (C/D) = 82*4 = 328 B!
struct Gene {
  bool use_atp;   // (arm & 1) != 0
  bool use_dual;  // arm >= 2: Cooperative-Familiarity-Gated Local Compositional Dendrites!
  Real b[60];
  Real W[2][2];
  Real U[2][3];
  Real alpha[2];
  Real lr_V, gamma_V;
  Real eps0, theta_grow, myelin_rate, myelin_thresh;
  Real gaze_gain, gaze_damp, social_weight, dream_lr, demyelin_boost;
  Real w_dend_gain, dend_lr, eps_fam;
  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  AV2D_HD void load(const float *g, int arm) {
    use_atp = (arm & 1) != 0;
    use_dual = (arm >= 2);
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
    theta_grow = Real(0.12) + Real(1.18) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[71])));
    myelin_rate = Real(0.004) + Real(0.096) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[72])));
    myelin_thresh = Real(0.22) + Real(0.68) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[73])));
    gaze_gain = Real(0.15) + Real(1.85) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[74])));
    gaze_damp = Real(0.10) + Real(0.75) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[75])));
    social_weight = Real(0.20) + Real(2.30) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[76])));
    dream_lr = Real(0.25) + Real(1.75) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[77])));
    demyelin_boost = Real(1.5) + Real(6.5) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[78])));

    w_dend_gain = use_dual ? (Real(0.10) + Real(2.40) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[79])))) : Real(0);
    dend_lr = use_dual ? (Real(0.08) + Real(1.42) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[80])))) : Real(0);
    eps_fam = use_dual ? (Real(0.05) + Real(1.45) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[81])))) : Real(1);

    leak = Real(0.00001) + Real(0.00044) * av_gate(b[28] - Real(0.6));
    fast = Real(0.01) + Real(0.28) * av_gate(b[29]);
    slow = Real(0.0004) + Real(0.022) * av_gate(b[30]);
    bal = Real(0.015) + Real(1.8) * av_gate(b[31] - Real(0.85));
    trace = Real(0.48) + Real(0.51) * av_gate(Real(0.64) + b[34]);
    rate = Real(0.01) + Real(0.17) * av_gate(b[44] - Real(0.45));
    rho = Real(0.96) * av_gate(Real(0.72) + b[45]);
    white = av_sqrt(Real(1) - rho * rho);
    initial = Real(0.35) + Real(3.15) * av_gate(b[46] - Real(0.40));
    pull = Real(0.014) * av_gate(b[47] - Real(0.55));
    sharpen = Real(0.005) + Real(0.095) * av_gate(b[48]);
    base = Real(0.004) + Real(0.09) * av_gate(b[58] - Real(0.45));
  }

  AV2D_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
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
  AV2D_HD void reset() { mu = Real(0); var = Real(0.01); }
  AV2D_HD Real scale() const { return av_sqrt(var) + Real(0.05); }
  AV2D_HD Real read(Real s, bool first, bool adapt) {
    if (first) { mu = s; var = Real(0.01); }
    if (adapt) {
      Real d = s - mu;
      mu += Real(0.0004) * d;
      var += Real(0.004) * (d * d - var);
    }
    return Real(0.35) * av_symlog((s - mu) / scale());
  }
};

struct Syn { Real w, s1, s2, e, e_soc, lag; };

struct Channel {
  Sensor vel;
  Real dq;
  Syn syn[J_MAX];
  Real m_pos, prev_u, power, cross, r, color;
};

struct HippSlot {
  bool valid;
  Real vis[B_VIS];
  Real aud[B_AUD];
};

struct AV2DBrain {
  Gene g;
  int cap, active, cooldown;
  bool first_step;
  Real nov;
  // 2D Active Software Foveal Gaze state
  Real gx, gy, gvx, gvy;
  Sensor vis_s[B_VIS], aud_s[B_AUD];
  Real echo[B_AUD], prev_aud[B_AUD];
  // Online Acoustic Self-Forward Model (for overt-silent Subvocal Dream replay!)
  Real fwd_W[B_AUD][N_VOC + 1];
  // Hippocampal episodic replay buffer
  HippSlot hipp[HIPP_CAP];
  int hipp_head;

  Real center[K_MAX][B_VIS];
  Real beta[K_MAX];
  Real value[K_MAX], rho_col[K_MAX], myelin[K_MAX], p_col[K_MAX];
  Real h[K_MAX][2];
  Real feat[DYN_MAX];
  Real baseline, smooth, Vprev, delta, E_err, mod;
  Real total_act, weighted_mastery, g_fam_last;
  // Runtime biological ATP telemetry
  Real atp_col, atp_remodel, atp_dither, atp_total;
  Channel ch[N_VOC];

  AV2D_HD void init(const float *dna, int arm, int capacity = 16) {
    g.load(dna, arm);
    cap = capacity > K_MAX ? K_MAX : capacity;
    active = 0; // Born with 0 active columns!
    cooldown = 0;
    first_step = true;
    nov = baseline = smooth = Vprev = delta = E_err = mod = Real(0);
    total_act = weighted_mastery = g_fam_last = Real(0);
    atp_col = atp_remodel = atp_dither = atp_total = Real(0);
    gx = gy = gvx = gvy = Real(0);
    hipp_head = 0;
    for (int m = 0; m < HIPP_CAP; m++) {
      hipp[m].valid = false;
      for (int j = 0; j < B_VIS; j++) hipp[m].vis[j] = Real(0);
      for (int j = 0; j < B_AUD; j++) hipp[m].aud[j] = Real(0);
    }
    for (int b = 0; b < B_AUD; b++)
      for (int i = 0; i <= N_VOC; i++) fwd_W[b][i] = Real(0);
    for (int j = 0; j < B_VIS; j++) vis_s[j].reset();
    for (int j = 0; j < B_AUD; j++) { aud_s[j].reset(); echo[j] = prev_aud[j] = Real(0); }
    for (int k = 0; k < K_MAX; k++) {
      for (int j = 0; j < B_VIS; j++) center[k][j] = Real(0);
      beta[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = p_col[k] = h[k][0] = h[k][1] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) {
      ch[i].vel.reset();
      ch[i].dq = ch[i].m_pos = ch[i].prev_u = ch[i].r = ch[i].color = Real(0);
      ch[i].power = ch[i].cross = Real(0.0004);
      for (int j = 0; j < J_MAX; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
    }
  }

  AV2D_HD inline void update_gaze(const Real q_sal[4], bool active_gaze) {
    if (!active_gaze) return;
    Real dx = (q_sal[1] + q_sal[3]) - (q_sal[0] + q_sal[2]);
    Real dy = (q_sal[2] + q_sal[3]) - (q_sal[0] + q_sal[1]);
    gvx = (Real(1) - g.gaze_damp) * gvx + g.gaze_gain * dx;
    gvy = (Real(1) - g.gaze_damp) * gvy + g.gaze_gain * dy;
    gx = av_clamp(gx + Real(0.18) * gvx, Real(-1), Real(1));
    gy = av_clamp(gy + Real(0.18) * gvy, Real(-1), Real(1));
  }

  AV2D_HD inline void record_hipp(const Real vis_raw[B_VIS], const Real aud_raw[B_AUD]) {
    HippSlot &sl = hipp[hipp_head];
    sl.valid = true;
    for (int j = 0; j < B_VIS; j++) sl.vis[j] = vis_raw[j];
    for (int j = 0; j < B_AUD; j++) sl.aud[j] = aud_raw[j];
    hipp_head = (hipp_head + 1) % HIPP_CAP;
  }

  AV2D_HD inline void predict_aud_from_u(const Real u_in[N_VOC], Real pred[B_AUD]) const {
    for (int b = 0; b < B_AUD; b++) {
      Real s = fwd_W[b][N_VOC];
      for (int i = 0; i < N_VOC; i++) s += fwd_W[b][i] * u_in[i];
      pred[b] = s > Real(0) ? s : Real(0);
    }
  }

  AV2D_HD void tick(const Real vis_raw[B_VIS], const Real aud_raw[B_AUD],
                    const Real m_pos[N_VOC], const Real m_vel[N_VOC],
                    const Real noise[N_VOC],
                    bool adapt, bool plastic, bool listen_mode,
                    Real social_signal, bool has_social,
                    bool dream_mode, Real out_u[N_VOC]) {
    Real f_vis[B_VIS];
    for (int j = 0; j < B_VIS; j++) f_vis[j] = vis_s[j].read(vis_raw[j], first_step, adapt && !dream_mode);

    // Online acoustic forward model updated during awake vocalizing (for overt-silent Dream)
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
    bool has_feedback = false;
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
      has_feedback = true;
    } else if (has_social && !listen_mode && !dream_mode) {
      // Scale-matched observable caregiver social reaction (same negative-error scale as -E_err!)
      Real soc_c = av_clamp(social_signal, Real(0), Real(1));
      E_err = Real(1.8) * (Real(1) - soc_c);
      r_int = -g.social_weight * E_err;
      match_t = soc_c;
      has_feedback = true;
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

    Real d2[K_MAX];
    Real d_min = Real(1e9);
    for (int k = 0; k < active; k++) {
      Real s = Real(0);
      for (int j = 0; j < B_VIS; j++) {
        Real e = f_vis[j] - center[k][j];
        s += e * e;
      }
      d2[k] = s;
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
          d2[k] = d_min = nov = Real(0);
          cooldown = 30;
        }
      } else {
        Real cd = d_min > Real(16) ? Real(16) : d_min;
        nov = Real(0.88) * nov + Real(0.12) * cd;
        if (active < cap && cooldown == 0 && nov > g.theta_grow && vis_e2 > Real(0.04)) {
          int k = active++;
          for (int j = 0; j < B_VIS; j++) center[k][j] = f_vis[j];
          beta[k] = g.initial;
          value[k] = rho_col[k] = myelin[k] = h[k][0] = h[k][1] = Real(0);
          d2[k] = d_min = nov = Real(0);
          cooldown = 30;
        }
      }
    }

    // Zero-Softmax Divisive Lateral Inhibition + Hill-2 Cooperative Familiarity Gate!
    total_act = Real(0);
    weighted_mastery = Real(0);
    Real vt = Real(0);
    Real sum_a = Real(0);
    if (active > 0) {
      Real a_raw[K_MAX];
      for (int k = 0; k < active; k++) {
        Real ak = av_exp(-beta[k] * d2[k]);
        a_raw[k] = ak;
        sum_a += ak;
      }
      Real den = g.eps0 + sum_a;
      for (int k = 0; k < active; k++) {
        p_col[k] = a_raw[k] / den;
        total_act += p_col[k];
        weighted_mastery += p_col[k] * rho_col[k];
        vt += p_col[k] * value[k];
      }
    }
    for (int k = active; k < cap; k++) p_col[k] = Real(0);

    // Smooth Hill-2 Cooperative Familiarity Gate:
    // - Open on seen combos (sum_a ~ 1.0) AND unseen compositional combos (6 partial neighbors -> sum_a ~ 1.2+)!
    // - Closed on truly OOD >1 stimuli (sum_a -> 0 -> g_fam -> 0), protecting >95% OOD silence!
    Real a2 = sum_a * sum_a;
    Real g_fam = g.use_dual ? (a2 / (g.eps_fam * g.eps_fam + a2)) : Real(0);
    g_fam_last = g_fam;

    if (has_feedback) {
      delta = (r_int - baseline) + g.gamma_V * (vt - Vprev);
      Vprev = vt;
      mod = av_tanh(g.b[56] * delta);
      if ((adapt || dream_mode) && plastic) {
        for (int k = 0; k < active; k++) {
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
    Real ctx = Real(2) * av_gate(g.b[32] * speed) * (dream_mode ? g.dream_lr : Real(1));
    Real target_beta_base = Real(0.35) + Real(4.80) * av_gate(g.b[49] + g.b[50] * speed);
    Real jitter_col = ((adapt || dream_mode) && !listen_mode)
                          ? Real(0.04) * av_gate(g.b[39]) * av_soft(randomSum / av_sqrt(Real(N_VOC)))
                          : Real(0);

    Real fire_atp = Real(0);
    for (int k = 0; k < active; k++) {
      Real pk = p_col[k];
      Real e0 = h[k][0], i0 = h[k][1];
      Real r0 = g.W[0][0]*e0 + g.W[0][1]*i0 + g.U[0][0]*pk + g.U[0][1]*aud_low + g.U[0][2]*aud_high + jitter_col;
      Real r1 = g.W[1][0]*e0 + g.W[1][1]*i0 + g.U[1][0]*pk + g.U[1][1]*aud_low + g.U[1][2]*aud_high - jitter_col;
      h[k][0] = (Real(1) - g.alpha[0])*e0 + g.alpha[0]*av_tanh(r0);
      h[k][1] = (Real(1) - g.alpha[1])*i0 + g.alpha[1]*av_tanh(r1);
      fire_atp += av_sqrt(pk * (h[k][0]*h[k][0] + h[k][1]*h[k][1]) + Real(1e-8));

      if (has_feedback && plastic) {
        // Fast rho drop on persistent vocal-injury mismatch triggers rapid demyelination!
        Real rho_lr = (match_t < rho_col[k]) ? Real(0.09) : Real(0.05);
        rho_col[k] += rho_lr * pk * (match_t - rho_col[k]);
        Real m_tgt = av_gate(Real(7) * (rho_col[k] - g.myelin_thresh));
        Real mr = (m_tgt < myelin[k]) ? (g.demyelin_boost * g.myelin_rate) : g.myelin_rate;
        myelin[k] = av_clamp(myelin[k] + mr * pk * (m_tgt - myelin[k]), Real(0), Real(1));
      }
      if (adapt && !listen_mode && !dream_mode) {
        Real plast_k = Real(1) - Real(0.95) * myelin[k];
        Real col_tgt_beta = target_beta_base * (Real(0.45) + Real(1.15) * rho_col[k]);
        beta[k] = av_clamp(beta[k] + g.sharpen * pk * plast_k * (col_tgt_beta - beta[k]), Real(0.20), Real(8.0));
        for (int j = 0; j < B_VIS; j++) {
          center[k][j] += g.pull * pk * plast_k * (f_vis[j] - center[k][j]);
        }
      }
      feat[2 * k] = pk * h[k][0];
      feat[2 * k + 1] = pk * h[k][1];
    }
    for (int k = active; k < cap; k++) { feat[2*k] = Real(0); feat[2*k+1] = Real(0); }

    bool use_soc_trace = (!has_echo && has_social);
    Real remod_sum = Real(0), dither_sum = Real(0);
    int dend_base = DYN_MAX;
    int prop_slot = DYN_MAX + B_VIS;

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

      Real u_col = Real(0), u_dend = Real(0), u_prop = Real(0);
      // 1) Active Myelinated Microcolumns (O(active) compute!)
      int active_dyn = 2 * active;
      for (int slot = 0; slot < active_dyn; slot++) {
        int col_idx = slot >> 1;
        Real pre = feat[slot];
        Syn &s = c.syn[slot];
        u_col += s.w * pre;
        if (plastic && has_feedback) {
          if (p_col[col_idx] < Real(0.02)) continue;
          Real plast_k = Real(1) - Real(0.95) * myelin[col_idx];
          Real eff_e = use_soc_trace ? s.e_soc : s.e;
          Real ue = mod * p_lr * eff_e;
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
          s.e_soc = Real(0.88) * s.e_soc + Real(0.12) * s.e;
        } else if (listen_mode) {
          s.e *= Real(0.5); s.e_soc *= Real(0.7); s.lag = Real(0);
        }
      }

      // 2) Pathway 2: Familiarity-Gated Local Compositional Dendrites (Dual-Pathway arms C & D!)
      if (g.use_dual) {
        for (int j = 0; j < B_VIS; j++) {
          int slot = dend_base + j;
          Real pre = g_fam * f_vis[j];
          Syn &s = c.syn[slot];
          u_dend += s.w * pre;
          if (plastic && has_feedback && g_fam > Real(0.05)) {
            Real eff_e = use_soc_trace ? s.e_soc : s.e;
            Real ue = mod * p_lr * eff_e;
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
            s.e_soc = Real(0.88) * s.e_soc + Real(0.12) * s.e;
          } else if (listen_mode) {
            s.e *= Real(0.5); s.e_soc *= Real(0.7); s.lag = Real(0);
          }
        }
      }

      // 3) Proprioceptive vocal damping slot
      {
        Real pre = av_clamp(total_act, Real(0), Real(1)) * c.dq;
        Syn &s = c.syn[prop_slot];
        u_prop = s.w * pre;
        if (plastic && has_feedback && !dream_mode) {
          Real eff_e = use_soc_trace ? s.e_soc : s.e;
          Real ue = mod * p_lr * eff_e;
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
          s.e_soc = Real(0.88) * s.e_soc + Real(0.12) * s.e;
        } else if (listen_mode) {
          s.e *= Real(0.5); s.e_soc *= Real(0.7); s.lag = Real(0);
        }
      }

      Real u_total = u_col + g.w_dend_gain * u_dend + u_prop;
      Real cmd_u = av_tanh(m_gain * u_total + xi);
      if (listen_mode) {
        out_u[i] = Real(0);
        c.prev_u = Real(0);
      } else if (dream_mode) {
        // Strictly overt-silent during Subvocal Dream! Internal motor efference only.
        out_u[i] = Real(0);
        c.prev_u = cmd_u;
      } else {
        out_u[i] = cmd_u;
        c.prev_u = cmd_u;
      }
      dither_sum += sigma * sigma + Real(0.08) * cmd_u * cmd_u;
    }

    // Biological runtime ATP bill:
    // Column upkeep + firing + synaptic remodeling + vocal effort!
    // Notice: Compositional dendrites cost ONLY a tiny fraction of spawning 12 rote columns!
    atp_col = Real(0.18) * (Real(active) / Real(16)) + Real(0.50) * (fire_atp / Real(8));
    atp_remodel = Real(120) * (remod_sum / Real(N_VOC * 36));
    atp_dither = Real(1.5) * (dither_sum / Real(N_VOC));
    atp_total = atp_col + atp_remodel + atp_dither;
    first_step = false;
  }
};

struct GrandWorld {
  Real Q_throat[N_VOC][N_VOC];
  Real ch_gain[N_VOC];
  Real m_pos[N_VOC], m_vel[N_VOC], prev_u[N_VOC];
  Real room[B_AUD];
  bool injured;
  Real inj_gain[N_VOC];
  Real inj_rot;

  int grid_G;
  Real facA_vis[6][4], facB_vis[6][4];
  Real facA_voc[6][2], facB_voc[6][2];
  // Extra episodic concepts (Social-Smile + Subvocal-Dream) & Truly OOD (>1)
  Real ep_vis[2][B_VIS], ep_voc[2][N_VOC];
  Real ood_vis[2][B_VIS];
  // 64 arbitrary lifelong sequential concepts for extreme scaling up!
  Real life_vis[MAX_LIFE_CONCEPTS][B_VIS];
  Real life_voc[MAX_LIFE_CONCEPTS][N_VOC];

  AV2D_HD void init(uint64_t seed, int G_dim = 4) {
    grid_G = G_dim;
    injured = false;
    inj_rot = Real(0);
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
      inj_gain[i] = Real(1);
      m_pos[i] = m_vel[i] = prev_u[i] = Real(0);
    }
    for (int b = 0; b < B_AUD; b++) room[b] = Real(0);

    auto draw_factors = [&](Real v_arr[6][4], Real voc_arr[6][2]) {
      for (int m = 0; m < grid_G; m++) {
        for (int tr = 0; tr < 64; tr++) {
          Real n2 = Real(0);
          for (int j = 0; j < 4; j++) { v_arr[m][j] = rng.normal(); n2 += v_arr[m][j]*v_arr[m][j]; }
          Real inv = Real(1) / av_sqrt(n2 + Real(1e-8));
          for (int j = 0; j < 4; j++) v_arr[m][j] *= inv;
          bool ok = true;
          Real max_d = grid_G <= 4 ? Real(0.25) : Real(0.55);
          for (int p = 0; p < m; p++) {
            Real dot = Real(0);
            for (int j = 0; j < 4; j++) dot += v_arr[m][j] * v_arr[p][j];
            if (dot > max_d) { ok = false; break; }
          }
          if (ok) break;
        }
        Real ang = Real(6.2831853) * (Real(m) / Real(grid_G)) + Real(0.18) * rng.normal();
        voc_arr[m][0] = Real(0.76) * std::cos(ang);
        voc_arr[m][1] = Real(0.76) * std::sin(ang);
      }
    };
    draw_factors(facA_vis, facA_voc);
    draw_factors(facB_vis, facB_voc);

    // 2 episodic non-compositional concepts (0 = Social-Smile only, 1 = 1-Shot + Dream)
    for (int e = 0; e < 2; e++) {
      for (int tr = 0; tr < 64; tr++) {
        Real n2 = Real(0);
        for (int j = 0; j < B_VIS; j++) { ep_vis[e][j] = rng.normal(); n2 += ep_vis[e][j]*ep_vis[e][j]; }
        Real inv = Real(1.15) / av_sqrt(n2 + Real(1e-8));
        for (int j = 0; j < B_VIS; j++) ep_vis[e][j] *= inv;
        bool ok = true;
        for (int s = 0; s < grid_G && ok; s++)
          for (int c = 0; c < grid_G; c++) {
            Real d2 = Real(0);
            for (int j = 0; j < 4; j++) {
              Real ea = ep_vis[e][j] - Real(0.70710678) * facA_vis[s][j];
              Real eb = ep_vis[e][4+j] - Real(0.70710678) * facB_vis[c][j];
              d2 += ea*ea + eb*eb;
            }
            if (d2 < Real(1.4)) { ok = false; break; }
          }
        if (e == 1 && ok) {
          Real d2 = Real(0);
          for (int j = 0; j < B_VIS; j++) { Real df = ep_vis[1][j] - ep_vis[0][j]; d2 += df*df; }
          if (d2 < Real(1.8)) ok = false;
        }
        if (ok) break;
      }
      Real nv = Real(0);
      for (int i = 0; i < N_VOC; i++) { ep_voc[e][i] = rng.normal(); nv += ep_voc[e][i]*ep_voc[e][i]; }
      Real iv = Real(0.85) / av_sqrt(nv + Real(1e-8));
      for (int i = 0; i < N_VOC; i++) ep_voc[e][i] *= iv;
    }

    // 2 Truly OOD (>1) unknown stimuli well outside known sensory manifold
    for (int o = 0; o < 2; o++) {
      for (int tr = 0; tr < 64; tr++) {
        Real n2 = Real(0);
        for (int j = 0; j < B_VIS; j++) { ood_vis[o][j] = rng.normal(); n2 += ood_vis[o][j]*ood_vis[o][j]; }
        Real inv = Real(1.85) / av_sqrt(n2 + Real(1e-8));
        for (int j = 0; j < B_VIS; j++) ood_vis[o][j] *= inv;
        bool ok = true;
        for (int s = 0; s < grid_G && ok; s++)
          for (int c = 0; c < grid_G; c++) {
            Real d2 = Real(0);
            for (int j = 0; j < 4; j++) {
              Real ea = ood_vis[o][j] - Real(0.70710678) * facA_vis[s][j];
              Real eb = ood_vis[o][4+j] - Real(0.70710678) * facB_vis[c][j];
              d2 += ea*ea + eb*eb;
            }
            if (d2 < Real(2.8)) { ok = false; break; }
          }
        for (int e = 0; e < 2 && ok; e++) {
          Real d2 = Real(0);
          for (int j = 0; j < B_VIS; j++) { Real df = ood_vis[o][j] - ep_vis[e][j]; d2 += df*df; }
          if (d2 < Real(2.8)) ok = false;
        }
        if (ok) break;
      }
    }

    // 64 arbitrary lifelong sequential concepts for extreme scaling up (cap=8..128)
    for (int m = 0; m < MAX_LIFE_CONCEPTS; m++) {
      for (int tr = 0; tr < 48; tr++) {
        Real n2 = Real(0);
        for (int j = 0; j < B_VIS; j++) { life_vis[m][j] = rng.normal(); n2 += life_vis[m][j]*life_vis[m][j]; }
        Real inv = Real(1) / av_sqrt(n2 + Real(1e-8));
        for (int j = 0; j < B_VIS; j++) life_vis[m][j] *= inv;
        bool ok = true;
        for (int p = 0; p < m; p++) {
          Real dot = Real(0);
          for (int j = 0; j < B_VIS; j++) dot += life_vis[m][j] * life_vis[p][j];
          if (dot > Real(0.68)) { ok = false; break; }
        }
        if (ok) break;
      }
      Real nv = Real(0);
      for (int i = 0; i < N_VOC; i++) { life_voc[m][i] = rng.normal(); nv += life_voc[m][i]*life_voc[m][i]; }
      Real iv = Real(0.85) / av_sqrt(nv + Real(1e-8));
      for (int i = 0; i < N_VOC; i++) life_voc[m][i] *= iv;
    }
  }

  AV2D_HD void trigger_vocal_injury(uint64_t seed) {
    injured = true;
    Rng rng(seed ^ 0x99887766ULL);
    int c0 = int(rng.next_u64() % N_VOC);
    int c1 = (c0 + 1 + int(rng.next_u64() % (N_VOC - 1))) % N_VOC;
    for (int i = 0; i < N_VOC; i++) inj_gain[i] = Real(1);
    inj_gain[c0] = Real(0.35);
    inj_gain[c1] = Real(0.45);
    inj_rot = Real(0.45) * (rng.uniform() < Real(0.5) ? Real(-1) : Real(1));
  }

  AV2D_HD void synthesize_cochlea(const Real y_vec[N_VOC], Real spec[B_AUD], Real &amp_out) const {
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

  AV2D_HD void foveal_observe(const Real clean_vis[B_VIS], Real ox, Real oy, Real gx, Real gy,
                              Rng &rng, Real vis_out[B_VIS], Real q_sal[4], Real &acuity_out) const {
    Real dx = ox - gx, dy = oy - gy;
    Real dist2 = dx*dx + dy*dy;
    acuity_out = av_exp(Real(-1.8) * dist2);
    for (int j = 0; j < B_VIS; j++) {
      vis_out[j] = acuity_out * clean_vis[j] + (Real(0.025) + Real(0.05) * (Real(1) - acuity_out)) * rng.normal();
    }
    // 4-quadrant retinal salience relative to current gaze (gx, gy)
    Real sx_l = av_gate(Real(-3.5) * dx), sx_r = Real(1) - sx_l;
    Real sy_t = av_gate(Real(-3.5) * dy), sy_b = Real(1) - sy_t;
    q_sal[0] = sx_l * sy_t;
    q_sal[1] = sx_r * sy_t;
    q_sal[2] = sx_l * sy_b;
    q_sal[3] = sx_r * sy_b;
  }

  AV2D_HD void combo_vec(int s, int c, Real out[B_VIS]) const {
    for (int j = 0; j < 4; j++) {
      out[j]     = Real(0.70710678) * facA_vis[s][j];
      out[4 + j] = Real(0.70710678) * facB_vis[c][j];
    }
  }
  AV2D_HD void combo_sound(int s, int c, Real spec[B_AUD]) const {
    Real y[N_VOC] = {facA_voc[s][0], facA_voc[s][1], facB_voc[c][0], facB_voc[c][1]};
    Real a = Real(0);
    synthesize_cochlea(y, spec, a);
  }
  AV2D_HD void step_physics(const Real u_cmd[N_VOC], const Real teach[B_AUD], Rng &rng,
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
      for (int c = 0; c < N_VOC; c++) s += Q_throat[r][c] * (ch_gain[c] * inj_gain[c] * m_pos[c]);
      y[r] = s;
    }
    if (injured) {
      Real cs = std::cos(inj_rot), sn = std::sin(inj_rot);
      Real y0 = cs * y[0] - sn * y[2], y2 = sn * y[0] + cs * y[2];
      y[0] = y0; y[2] = y2;
    }
    synthesize_cochlea(y, self_s, self_amp);
    for (int b = 0; b < B_AUD; b++) {
      room[b] = Real(0.15) * room[b] + Real(0.85) * (self_s[b] + teach[b]);
      Real v = room[b] + Real(0.015) * rng.normal();
      aud_mic[b] = v > Real(0) ? v : Real(0);
    }
  }
};

AV2D_HD inline Real spec_match_d(const Real a[B_AUD], const Real b[B_AUD]) {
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

struct AV2DResult {
  Real fitness;
  Real skill_raw;
  Real seen_b1_retain;    // Block 1 (6 combos) retained AFTER Block 2
  Real seen_b2_match;     // Block 2 (6 combos)
  Real unseen_combo;      // 4 ZERO-SHOT UNSEEN 4x4 COMBINATIONS (True Intelligence vs Rote!)
  Real ood_amp;           // >1 OOD vocal amp
  Real ood_silence;       // >1 OOD silence rate (<0.10)
  Real gaze_acuity;       // 2D Active Software Gaze acuity
  Real social_match;      // Pure Caregiver Smile learning (ZERO audio demo!)
  Real dream_before;      // 1-shot brief exposure before Dream
  Real dream_after;       // After overt-silent Subvocal Dream (u_vocal === 0)
  Real dream_gain;
  Real dream_max_u;       // Audit: strictly 0.0!
  Real injury_before;     // Immediately after sudden vocal injury
  Real injury_after;      // After zero-label online self-healing!
  Real injury_gain;
  Real mean_atp;
  Real mean_atp_remodel;
  Real active_cols;
  // Blind Extreme Scaling-Up Suite (cap = 8 -> 16 -> 32 -> 64 -> 128 on CPU!)
  Real life64_mean_match;
  Real life64_early16_retain;
  Real life64_mastered_cnt; // out of 64!
  Real life64_active_cols;
  Real grid6x6_seen;
  Real grid6x6_unseen;      // 12 HELD-OUT UNSEEN combos on 6x6=36 grid!
  Real dialogue_acc;        // Zero-tokenizer 2-agent continuous vocal dialogue
  Real dialogue_cos;
  uint64_t trace_hash;
};

AV2D_HD inline void readout_vec_d(const AV2DBrain &src_b, const GrandWorld &src_w,
                                  AV2DBrain &br, GrandWorld &w,
                                  const Real target_vis[B_VIS], const Real target_aud[B_AUD],
                                  Real ox, Real oy, bool active_gaze,
                                  uint64_t seed, Real &match_out, Real &amp_out, Real &acuity_out,
                                  uint64_t &hash_io) {
  br = src_b; w = src_w;
  Rng rng(seed);
  br.gx = br.gy = br.gvx = br.gvy = Real(0);
  for (int i = 0; i < N_VOC; i++) { w.m_pos[i] = w.m_vel[i] = w.prev_u[i] = Real(0); }
  for (int b = 0; b < B_AUD; b++) w.room[b] = Real(0);
  for (int k = 0; k < br.cap; k++) { br.h[k][0] = br.h[k][1] = Real(0); }
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u[N_VOC]{}, vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{}, q_sal[4]{};
  Real sm = Real(0), sa = Real(0), sac = Real(0);
  int cnt = 0;
  for (int t = 0; t < 80; t++) {
    Real ac = Real(1);
    w.foveal_observe(target_vis, ox, oy, br.gx, br.gy, rng, vis, q_sal, ac);
    br.update_gaze(q_sal, active_gaze);
    Real s_amp = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, s_amp);
    br.tick(vis, aud, w.m_pos, w.m_vel, nz, false, false, false, Real(0), false, false, u);
    if (t >= 30) {
      sm += spec_match_d(self_s, target_aud);
      sa += s_amp; sac += ac; cnt++;
      int q = int(u[0] * Real(10000));
      hash_io = (hash_io ^ uint64_t(q + 32768)) * 1099511628211ULL;
    }
  }
  match_out = sm / Real(cnt);
  amp_out = sa / Real(cnt);
  acuity_out = sac / Real(cnt);
}

AV2D_HD inline AV2DResult evaluate_av2d_buf(AV2DBrain &br, AV2DBrain &br_c, GrandWorld &w, GrandWorld &w_c,
                                            const float *dna, int arm, uint64_t seed,
                                            int cap_override = 16, bool run_blind_suite = false) {
  w.init(seed, 4);
  br.init(dna, arm, cap_override);
  Rng rng(seed ^ 0x517cc1b727220a95ULL);

  Real vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{}, teach_s[B_AUD]{}, zero_s[B_AUD]{}, u[N_VOC]{}, nz[N_VOC]{}, q_sal[4]{};
  uint64_t th = 1469598103934665603ULL;
  Real atp_sum = Real(0), rem_sum = Real(0);
  int atp_cnt = 0;

  // Phase 1: Self-Exploration Babbling (400 ticks = 8 s)
  for (int t = 0; t < 400; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng.normal();
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, w.m_pos, w.m_vel, nz, true, true, false, Real(0), false, false, u);
    atp_sum += br.atp_total; rem_sum += br.atp_remodel; atp_cnt++;
  }

  // Phase 2: 2D Active Software Gaze + 2-Block Sequential Compositional Teaching (4x4, hold out 4 diagonals!)
  constexpr int B1[6][2] = {{0,1},{0,2},{1,0},{1,3},{2,0},{3,1}};
  constexpr int B2[6][2] = {{0,3},{1,2},{2,1},{2,3},{3,0},{3,2}};
  Real clean_v[B_VIS]{};
  auto teach_block = [&](const int blk[6][2], int n_rounds) {
    for (int r = 0; r < n_rounds; r++) {
      int ord[6] = {0,1,2,3,4,5};
      for (int k = 5; k > 0; k--) {
        int sw = int(rng.next_u64() % uint64_t(k + 1));
        int tmp = ord[k]; ord[k] = ord[sw]; ord[sw] = tmp;
      }
      for (int idx = 0; idx < 6; idx++) {
        int s = blk[ord[idx]][0], c = blk[ord[idx]][1];
        w.combo_vec(s, c, clean_v);
        w.combo_sound(s, c, teach_s);
        Real ox = Real(-0.65) + Real(1.30) * rng.uniform();
        Real oy = Real(-0.65) + Real(1.30) * rng.uniform();
        br.gx = br.gy = br.gvx = br.gvy = Real(0);
        for (int tt = 0; tt < 95; tt++) {
          bool listen = (tt < 30);
          for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
          Real ac = Real(1);
          w.foveal_observe(clean_v, ox, oy, br.gx, br.gy, rng, vis, q_sal, ac);
          br.update_gaze(q_sal, true);
          Real sa = Real(0);
          w.step_physics(u, listen ? teach_s : zero_s, rng, aud, self_s, sa);
          br.tick(vis, aud, w.m_pos, w.m_vel, nz, true, true, listen, Real(0), false, false, u);
          atp_sum += br.atp_total; rem_sum += br.atp_remodel; atp_cnt++;
        }
      }
    }
  };
  teach_block(B1, 3);
  teach_block(B2, 3);

  // Phase 3A: Pure Caregiver Social-Smile Learning (ZERO audio demo! 200ms delayed caregiver reaction)
  Real soc_target[B_AUD]; Real dummy_a = Real(0);
  w.synthesize_cochlea(w.ep_voc[0], soc_target, dummy_a);
  Real soc_delay[10]{};
  int soc_ptr = 0;
  for (int ep = 0; ep < 5; ep++) {
    Real ox = Real(-0.55) + Real(1.10) * rng.uniform();
    Real oy = Real(-0.55) + Real(1.10) * rng.uniform();
    br.gx = br.gy = br.gvx = br.gvy = Real(0);
    for (int tt = 0; tt < 90; tt++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
      Real ac = Real(1);
      w.foveal_observe(w.ep_vis[0], ox, oy, br.gx, br.gy, rng, vis, q_sal, ac);
      br.update_gaze(q_sal, true);
      Real sa = Real(0);
      w.step_physics(u, zero_s, rng, aud, self_s, sa);
      Real m_now = spec_match_d(self_s, soc_target);
      Real smile = av_gate(Real(6) * (m_now - Real(0.32)));
      Real delayed_smile = soc_delay[soc_ptr];
      soc_delay[soc_ptr] = smile;
      soc_ptr = (soc_ptr + 1) % 10;
      br.tick(vis, aud, w.m_pos, w.m_vel, nz, true, true, false, delayed_smile, true, false, u);
      atp_sum += br.atp_total; rem_sum += br.atp_remodel; atp_cnt++;
    }
  }

  // Phase 3B: Brief 1-Shot Exposure -> Overt-Silent Subvocal Dream Replay (u_vocal === 0!)
  Real drm_target[B_AUD];
  w.synthesize_cochlea(w.ep_voc[1], drm_target, dummy_a);
  br.gx = br.gy = br.gvx = br.gvy = Real(0);
  for (int tt = 0; tt < 40; tt++) {
    bool listen = (tt < 25);
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    Real ac = Real(1);
    w.foveal_observe(w.ep_vis[1], Real(0), Real(0), br.gx, br.gy, rng, vis, q_sal, ac);
    br.update_gaze(q_sal, true);
    Real sa = Real(0);
    w.step_physics(u, listen ? drm_target : zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, w.m_pos, w.m_vel, nz, true, true, listen, Real(0), false, false, u);
    if (tt == 24) br.record_hipp(w.ep_vis[1], drm_target);
    atp_sum += br.atp_total; rem_sum += br.atp_remodel; atp_cnt++;
  }

  AV2DResult res{};
  Real dm_ap = Real(0), dm_ac = Real(0);
  readout_vec_d(br, w, br_c, w_c, w.ep_vis[1], drm_target, Real(0), Real(0), true, seed ^ 510ULL, res.dream_before, dm_ap, dm_ac, th);

  // Overt-Silent Hippocampal Subvocal Dream (16 replay bouts, strictly u_vocal === 0!)
  Real max_dream_u = Real(0);
  for (int ep = 0; ep < 16; ep++) {
    const HippSlot &sl = br.hipp[0];
    if (!sl.valid) break;
    for (int j = 0; j < B_AUD; j++) br.echo[j] = sl.aud[j];
    for (int tt = 0; tt < 35; tt++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
      Real u_prev[N_VOC];
      for (int i = 0; i < N_VOC; i++) u_prev[i] = br.ch[i].prev_u;
      Real imag_aud[B_AUD];
      br.predict_aud_from_u(u_prev, imag_aud);
      Real u_out[N_VOC];
      br.tick(sl.vis, imag_aud, w.m_pos, w.m_vel, nz, false, true, false, Real(0), false, true, u_out);
      for (int i = 0; i < N_VOC; i++) {
        Real au = av_abs(u_out[i]);
        if (au > max_dream_u) max_dream_u = au;
      }
    }
  }
  res.dream_max_u = max_dream_u;
  readout_vec_d(br, w, br_c, w_c, w.ep_vis[1], drm_target, Real(0), Real(0), true, seed ^ 511ULL, res.dream_after, dm_ap, dm_ac, th);
  res.dream_gain = res.dream_after - res.dream_before;

  // Readout Pure-Social, Block 1 Retention, Block 2 Acquisition, 4 Held-Out Unseen Combos, 2 OOD Silence!
  Real b1_m = Real(0), b2_m = Real(0), uc_m = Real(0), ood_a = Real(0), ood_s = Real(0), ac_sum = Real(0);
  int ac_cnt = 0;
  Real tv[B_VIS], ta[B_AUD];
  for (int idx = 0; idx < 6; idx++) {
    int s = B1[idx][0], c = B1[idx][1];
    w.combo_vec(s, c, tv); w.combo_sound(s, c, ta);
    Real ox = Real(0.55) * ((idx & 1) ? Real(1) : Real(-1));
    Real oy = Real(0.55) * ((idx & 2) ? Real(1) : Real(-1));
    Real mt, ap, ac;
    readout_vec_d(br, w, br_c, w_c, tv, ta, ox, oy, true, seed ^ uint64_t(100 + idx), mt, ap, ac, th);
    b1_m += mt; ac_sum += ac; ac_cnt++;
  }
  for (int idx = 0; idx < 6; idx++) {
    int s = B2[idx][0], c = B2[idx][1];
    w.combo_vec(s, c, tv); w.combo_sound(s, c, ta);
    Real ox = Real(0.55) * ((idx & 1) ? Real(-1) : Real(1));
    Real oy = Real(0.55) * ((idx & 2) ? Real(-1) : Real(1));
    Real mt, ap, ac;
    readout_vec_d(br, w, br_c, w_c, tv, ta, ox, oy, true, seed ^ uint64_t(200 + idx), mt, ap, ac, th);
    b2_m += mt; ac_sum += ac; ac_cnt++;
  }
  for (int idx = 0; idx < 4; idx++) {
    w.combo_vec(idx, idx, tv); w.combo_sound(idx, idx, ta);
    Real mt, ap, ac;
    readout_vec_d(br, w, br_c, w_c, tv, ta, Real(0), Real(0), true, seed ^ uint64_t(300 + idx), mt, ap, ac, th);
    uc_m += mt;
  }
  for (int o = 0; o < 2; o++) {
    Real mt, ap, ac;
    readout_vec_d(br, w, br_c, w_c, w.ood_vis[o], zero_s, Real(0), Real(0), true, seed ^ uint64_t(400 + o), mt, ap, ac, th);
    ood_a += ap;
    if (ap < Real(0.10)) ood_s += Real(1);
  }
  {
    Real ap, ac;
    readout_vec_d(br, w, br_c, w_c, w.ep_vis[0], soc_target, Real(0.45), Real(-0.45), true, seed ^ 505ULL, res.social_match, ap, ac, th);
    ac_sum += ac; ac_cnt++;
  }

  // Phase 4: Sudden Vocal-Tract Hoarseness / Injury Zero-Label Online Self-Healing!
  w.trigger_vocal_injury(seed);
  Real inj_b = Real(0), inj_a = Real(0);
  for (int idx = 0; idx < 2; idx++) {
    int s = B1[idx][0], c = B1[idx][1];
    w.combo_vec(s, c, tv); w.combo_sound(s, c, ta);
    Real mt, ap, ac;
    readout_vec_d(br, w, br_c, w_c, tv, ta, Real(0), Real(0), true, seed ^ uint64_t(600 + idx), mt, ap, ac, th);
    inj_b += mt;
  }
  for (int r = 0; r < 3; r++) {
    for (int idx = 0; idx < 2; idx++) {
      int s = B1[idx][0], c = B1[idx][1];
      w.combo_vec(s, c, clean_v); w.combo_sound(s, c, teach_s);
      br.gx = br.gy = br.gvx = br.gvy = Real(0);
      for (int tt = 0; tt < 95; tt++) {
        bool listen = (tt < 25);
        for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
        Real ac = Real(1);
        w.foveal_observe(clean_v, Real(0), Real(0), br.gx, br.gy, rng, vis, q_sal, ac);
        br.update_gaze(q_sal, true);
        Real sa = Real(0);
        w.step_physics(u, listen ? teach_s : zero_s, rng, aud, self_s, sa);
        br.tick(vis, aud, w.m_pos, w.m_vel, nz, true, true, listen, Real(0), false, false, u);
        atp_sum += br.atp_total; rem_sum += br.atp_remodel; atp_cnt++;
      }
    }
  }
  for (int idx = 0; idx < 2; idx++) {
    int s = B1[idx][0], c = B1[idx][1];
    w.combo_vec(s, c, tv); w.combo_sound(s, c, ta);
    Real mt, ap, ac;
    readout_vec_d(br, w, br_c, w_c, tv, ta, Real(0), Real(0), true, seed ^ uint64_t(620 + idx), mt, ap, ac, th);
    inj_a += mt;
  }

  res.seen_b1_retain = b1_m / Real(6);
  res.seen_b2_match = b2_m / Real(6);
  res.unseen_combo = uc_m / Real(4);
  res.ood_amp = ood_a * Real(0.5);
  res.ood_silence = ood_s * Real(0.5);
  res.gaze_acuity = ac_sum / Real(ac_cnt);
  res.injury_before = inj_b * Real(0.5);
  res.injury_after = inj_a * Real(0.5);
  res.injury_gain = res.injury_after - res.injury_before;
  res.mean_atp = atp_sum / Real(atp_cnt);
  res.mean_atp_remodel = rem_sum / Real(atp_cnt);
  res.active_cols = Real(br.active);

  Real seen_mean = Real(0.5) * (res.seen_b1_retain + res.seen_b2_match);
  Real S_quiet = av_clamp(Real(1) - Real(1.3) * res.ood_amp, Real(0), Real(1));
  res.skill_raw = Real(1.4) * res.seen_b1_retain +
                  Real(1.0) * res.seen_b2_match +
                  Real(2.2) * res.unseen_combo +
                  Real(1.8) * seen_mean * S_quiet +
                  Real(1.2) * res.social_match +
                  Real(1.0) * res.dream_after +
                  Real(0.9) * res.injury_after +
                  Real(0.5) * res.gaze_acuity;
  // Stone-proof Multiplicative ATP Efficiency (stronger 0.45 pressure favoring intelligence over rote!)
  res.fitness = br.g.use_atp ? (res.skill_raw / (Real(1) + Real(0.45) * res.mean_atp)) : res.skill_raw;

#ifndef __CUDA_ARCH__
  if (run_blind_suite) {
    // ===== S1: EXTREME 64-CONCEPT LIFELONG SEQUENTIAL ANTI-FORGETTING STREAM (cap = 8 -> 16 -> 32 -> 64 -> 128!) =====
    AV2DBrain br64;
    GrandWorld w64;
    w64.init(seed ^ 0x12345678ULL, 6);
    br64.init(dna, arm, cap_override);
    Rng rng64(seed ^ 0x87654321ULL);
    for (int t = 0; t < 350; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rng64.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng64.normal();
      Real sa = Real(0); w64.step_physics(u, zero_s, rng64, aud, self_s, sa);
      br64.tick(vis, aud, w64.m_pos, w64.m_vel, nz, true, true, false, Real(0), false, false, u);
    }
    for (int m = 0; m < 64; m++) {
      Real ta64[B_AUD]; Real da = Real(0);
      w64.synthesize_cochlea(w64.life_voc[m], ta64, da);
      for (int r = 0; r < 3; r++) {
        for (int tt = 0; tt < 90; tt++) {
          bool listen = (tt < 28);
          for (int i = 0; i < N_VOC; i++) nz[i] = rng64.normal();
          for (int j = 0; j < B_VIS; j++) vis[j] = w64.life_vis[m][j] + Real(0.025) * rng64.normal();
          Real sa = Real(0);
          w64.step_physics(u, listen ? ta64 : zero_s, rng64, aud, self_s, sa);
          br64.tick(vis, aud, w64.m_pos, w64.m_vel, nz, true, true, listen, Real(0), false, false, u);
        }
      }
    }
    Real m64 = Real(0), e16 = Real(0), cnt64 = Real(0);
    for (int m = 0; m < 64; m++) {
      Real ta64[B_AUD]; Real da = Real(0);
      w64.synthesize_cochlea(w64.life_voc[m], ta64, da);
      Real mt, ap, ac;
      readout_vec_d(br64, w64, br_c, w_c, w64.life_vis[m], ta64, Real(0), Real(0), false, seed ^ uint64_t(1000 + m), mt, ap, ac, th);
      m64 += mt;
      if (m < 16) e16 += mt;
      if (mt >= Real(0.65)) cnt64 += Real(1);
    }
    res.life64_mean_match = m64 / Real(64);
    res.life64_early16_retain = e16 / Real(16);
    res.life64_mastered_cnt = cnt64;
    res.life64_active_cols = Real(br64.active);

    // ===== S2: 6x6 = 36 COMPOSITIONAL GRID (24 seen, 12 HELD-OUT UNSEEN!) =====
    AV2DBrain br6;
    br6.init(dna, arm, cap_override);
    Rng rng6(seed ^ 0x44556677ULL);
    for (int t = 0; t < 350; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rng6.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng6.normal();
      Real sa = Real(0); w64.step_physics(u, zero_s, rng6, aud, self_s, sa);
      br6.tick(vis, aud, w64.m_pos, w64.m_vel, nz, true, true, false, Real(0), false, false, u);
    }
    for (int r = 0; r < 2; r++) {
      for (int s = 0; s < 6; s++) {
        for (int c = 0; c < 6; c++) {
          if ((s + c) % 3 == 0) continue; // 12 held-out unseen combinations!
          w64.combo_vec(s, c, clean_v);
          w64.combo_sound(s, c, teach_s);
          for (int tt = 0; tt < 85; tt++) {
            bool listen = (tt < 28);
            for (int i = 0; i < N_VOC; i++) nz[i] = rng6.normal();
            for (int j = 0; j < B_VIS; j++) vis[j] = clean_v[j] + Real(0.025) * rng6.normal();
            Real sa = Real(0);
            w64.step_physics(u, listen ? teach_s : zero_s, rng6, aud, self_s, sa);
            br6.tick(vis, aud, w64.m_pos, w64.m_vel, nz, true, true, listen, Real(0), false, false, u);
          }
        }
      }
    }
    Real g6s = Real(0), g6u = Real(0);
    for (int s = 0; s < 6; s++) {
      for (int c = 0; c < 6; c++) {
        w64.combo_vec(s, c, tv); w64.combo_sound(s, c, ta);
        Real mt, ap, ac;
        readout_vec_d(br6, w64, br_c, w_c, tv, ta, Real(0), Real(0), false, seed ^ uint64_t(1400 + s*6 + c), mt, ap, ac, th);
        if ((s + c) % 3 == 0) g6u += mt; else g6s += mt;
      }
    }
    res.grid6x6_seen = g6s / Real(24);
    res.grid6x6_unseen = g6u / Real(12);

    // ===== S3: ZERO-TOKENIZER TWO-AGENT CONTINUOUS VOCAL DIALOGUE =====
    // Agent A (br from Phase 2, uninjured clone) speaks 4 concepts to Agent B (different random throat!)
    GrandWorld wA, wB;
    wA.init(seed ^ 0xABCD01ULL, 4);
    wB.init(seed ^ 0xEF1202ULL, 4);
    AV2DBrain brA, brB;
    brA.init(dna, arm, 16);
    brB.init(dna, arm, 16);
    Rng rngD(seed ^ 0xDEADBEEFULL);
    Real uA[N_VOC]{}, uB[N_VOC]{}, audA[B_AUD]{}, audB[B_AUD]{}, sA[B_AUD]{}, sB[B_AUD]{};
    // Both babble independently
    for (int t = 0; t < 350; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rngD.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rngD.normal();
      Real sa = Real(0); wA.step_physics(uA, zero_s, rngD, audA, sA, sa);
      brA.tick(vis, audA, wA.m_pos, wA.m_vel, nz, true, true, false, Real(0), false, false, uA);
      for (int i = 0; i < N_VOC; i++) nz[i] = rngD.normal();
      wB.step_physics(uB, zero_s, rngD, audB, sB, sa);
      brB.tick(vis, audB, wB.m_pos, wB.m_vel, nz, true, true, false, Real(0), false, false, uB);
    }
    // Both learn 4 shared visual-acoustic concepts via continuous sound (different random throats!)
    Real shared_s[4][B_AUD]{};
    for (int m = 0; m < 4; m++) {
      Real da = Real(0);
      wA.synthesize_cochlea(wA.life_voc[m], shared_s[m], da);
    }
    for (int r = 0; r < 3; r++) {
      for (int m = 0; m < 4; m++) {
        for (int tt = 0; tt < 90; tt++) {
          bool listen = (tt < 28);
          for (int j = 0; j < B_VIS; j++) vis[j] = wA.life_vis[m][j] + Real(0.025) * rngD.normal();
          Real sa = Real(0);
          for (int i = 0; i < N_VOC; i++) nz[i] = rngD.normal();
          wA.step_physics(uA, listen ? shared_s[m] : zero_s, rngD, audA, sA, sa);
          brA.tick(vis, audA, wA.m_pos, wA.m_vel, nz, true, true, listen, Real(0), false, false, uA);
          for (int i = 0; i < N_VOC; i++) nz[i] = rngD.normal();
          wB.step_physics(uB, listen ? shared_s[m] : zero_s, rngD, audB, sB, sa);
          brB.tick(vis, audB, wB.m_pos, wB.m_vel, nz, true, true, listen, Real(0), false, false, uB);
        }
      }
    }
    // Dialogue test: Agent A sees concept m -> speaks continuous acoustic spectrum -> Agent B hears ONLY A's sound -> picks matching object out of 4!
    Real acc_d = Real(0), cos_d = Real(0);
    for (int m = 0; m < 4; m++) {
      // Agent A speaks concept m (pure readout)
      AV2DBrain tA = brA; GrandWorld twA = wA;
      for (int i = 0; i < N_VOC; i++) { twA.m_pos[i] = twA.m_vel[i] = twA.prev_u[i] = uA[i] = Real(0); }
      for (int k = 0; k < tA.cap; k++) { tA.h[k][0] = tA.h[k][1] = Real(0); }
      Real spoken[B_AUD]{};
      for (int t = 0; t < 70; t++) {
        for (int j = 0; j < B_VIS; j++) vis[j] = wA.life_vis[m][j] + Real(0.02) * rngD.normal();
        Real sa = Real(0); twA.step_physics(uA, zero_s, rngD, audA, sA, sa);
        tA.tick(vis, audA, twA.m_pos, twA.m_vel, zero_s, false, false, false, Real(0), false, false, uA);
        if (t >= 35) for (int b = 0; b < B_AUD; b++) spoken[b] += sA[b] / Real(35);
      }
      // Agent B compares A's continuous acoustic stream against its own internal vocalization for each candidate c=0..3!
      int best_c = 0; Real best_sim = Real(-1);
      for (int c = 0; c < 4; c++) {
        AV2DBrain tB = brB; GrandWorld twB = wB;
        for (int i = 0; i < N_VOC; i++) { twB.m_pos[i] = twB.m_vel[i] = twB.prev_u[i] = uB[i] = Real(0); }
        for (int k = 0; k < tB.cap; k++) { tB.h[k][0] = tB.h[k][1] = Real(0); }
        Real cand_s[B_AUD]{};
        for (int t = 0; t < 70; t++) {
          for (int j = 0; j < B_VIS; j++) vis[j] = wA.life_vis[c][j] + Real(0.02) * rngD.normal();
          Real sa = Real(0); twB.step_physics(uB, zero_s, rngD, audB, sB, sa);
          tB.tick(vis, audB, twB.m_pos, twB.m_vel, zero_s, false, false, false, Real(0), false, false, uB);
          if (t >= 35) for (int b = 0; b < B_AUD; b++) cand_s[b] += sB[b] / Real(35);
        }
        Real sim = spec_match_d(spoken, cand_s);
        if (sim > best_sim) { best_sim = sim; best_c = c; }
      }
      if (best_c == m) acc_d += Real(1);
      cos_d += best_sim;
    }
    res.dialogue_acc = acc_d * Real(0.25);
    res.dialogue_cos = cos_d * Real(0.25);
  }
#endif

  res.trace_hash = th;
  return res;
}

inline AV2DResult evaluate_av2d(const float *dna, int arm, uint64_t seed,
                                int cap_override = 16, bool run_blind_suite = false) {
  AV2DBrain br, br_c;
  GrandWorld w, w_c;
  return evaluate_av2d_buf(br, br_c, w, w_c, dna, arm, seed, cap_override, run_blind_suite);
}

} // namespace av2d
