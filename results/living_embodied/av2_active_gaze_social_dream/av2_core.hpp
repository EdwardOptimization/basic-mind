#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define AV2_HD __host__ __device__
#else
#define AV2_HD
#endif

namespace av2 {

#ifdef AV_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD = 80;
constexpr int N_VOC = 4;      // Continuous vocal-tract muscle channels
constexpr int N_GAZE = 2;     // Continuous software foveal gaze actuators (dx, dy)
constexpr int N_CH = 6;       // Total continuous outputs (4 vocal + 2 gaze)
constexpr int B_AUD = 8;      // Continuous cochlear bands
constexpr int B_VIS = 8;      // Continuous foveal visual retina channels
constexpr int K_MAX = 32;     // Max microcolumns (8 / 16 / 32)
constexpr int J_MAX = 2 * K_MAX + 1;
constexpr int HIPP_CAP = 8;   // Lightweight hippocampal episodic snapshot slots
constexpr int N_CONCEPTS = 24;// Up to 24 continuous concepts for 20-concept scaling test

AV2_HD inline Real av_sqrt(Real x) { return std::sqrt(x); }
AV2_HD inline Real av_exp(Real x) { return std::exp(x); }
AV2_HD inline Real av_tanh(Real x) { return std::tanh(x); }
AV2_HD inline Real av_abs(Real x) { return std::fabs(x); }
AV2_HD inline Real av_log1p(Real x) { return std::log1p(x); }
AV2_HD inline Real av_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
AV2_HD inline Real av_soft(Real x) { return x / av_sqrt(Real(1) + x * x); }
AV2_HD inline Real av_gate(Real x) { return Real(0.5) + Real(0.5) * av_tanh(x); }
AV2_HD inline Real av_symlog(Real x) {
  Real ax = av_abs(x);
  Real l = av_log1p(ax);
  return x < Real(0) ? -l : l;
}

struct Rng {
  uint64_t s;
  AV2_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  AV2_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  AV2_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  AV2_HD inline Real normal() {
    Real u1 = uniform();
    Real u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return av_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

struct Gene {
  bool use_social; // arm >= 2
  bool use_dream;  // (arm & 1) != 0
  Real b[60];
  Real W[2][2];
  Real U[2][3];
  Real alpha[2];
  Real lr_V, gamma_V;
  Real eps0, theta_grow, myelin_rate, myelin_thresh;
  Real gaze_gain, gaze_damp;
  Real social_weight; // Arm C & D
  Real dream_lr;      // Arm B & D
  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  AV2_HD void load(const float *g, int arm) {
    use_dream = (arm & 1) != 0;
    use_social = (arm >= 2);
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
    eps0 = Real(0.005) + Real(1.995) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[70])));
    theta_grow = Real(0.10) + Real(3.90) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[71])));
    myelin_rate = Real(0.001) + Real(0.049) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[72])));
    myelin_thresh = Real(0.20) + Real(0.70) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[73])));
    gaze_gain = Real(0.15) + Real(2.35) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[74])));
    gaze_damp = Real(0.05) + Real(0.85) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[75])));
    social_weight = use_social ? (Real(0.20) + Real(3.80) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[76])))) : Real(0);
    dream_lr = use_dream ? (Real(0.10) + Real(1.90) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[77])))) : Real(0);

    leak = Real(0.00001) + Real(0.00044) * av_gate(b[28] - Real(0.6));
    fast = Real(0.01) + Real(0.28) * av_gate(b[29]);
    slow = Real(0.0004) + Real(0.022) * av_gate(b[30]);
    bal = Real(0.015) + Real(1.8) * av_gate(b[31] - Real(0.85));
    trace = Real(0.48) + Real(0.51) * av_gate(Real(0.64) + b[34]);
    rate = Real(0.01) + Real(0.17) * av_gate(b[44] - Real(0.45));
    rho = Real(0.96) * av_gate(Real(0.72) + b[45]);
    white = av_sqrt(Real(1) - rho * rho);
    initial = Real(0.25) + Real(2.50) * av_gate(b[46] - Real(0.45));
    pull = Real(0.012) * av_gate(b[47] - Real(0.55));
    sharpen = Real(0.004) + Real(0.080) * av_gate(b[48]);
    base = Real(0.004) + Real(0.09) * av_gate(b[58] - Real(0.45));
  }

  AV2_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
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
  AV2_HD void reset() { mu = Real(0); var = Real(0.01); }
  AV2_HD Real scale() const { return av_sqrt(var) + Real(0.05); }
  AV2_HD Real read(Real s, bool first, bool adapt) {
    if (first) { mu = s; var = Real(0.01); }
    if (adapt) {
      Real d = s - mu;
      mu += Real(0.0005) * d;
      var += Real(0.005) * (d * d - var);
    }
    return Real(0.35) * av_symlog((s - mu) / scale());
  }
};

struct Syn {
  Real w, s1, s2, e, lag;
};

struct Channel {
  Sensor vel;
  Real dq;
  Syn syn[J_MAX];
  Real m_pos, prev_u, power, cross, r, color;
};

// Lightweight Hippocampal Episodic Snapshot (stores compressed dimensionless vis+aud pair)
struct HippSlot {
  bool valid;
  Real vis[B_VIS];
  Real aud[B_AUD];
  Real priority; // Higher for uncertain / novel episodes
};

// Online self-learned vocal forward model (learned purely from Phase 1 babbling! Zero privileged throat info!)
// Predicts 8-band cochlear spectrum from infant's own 4 vocal muscle commands using quadratic/linear local basis
struct SelfVoiceModel {
  Real W1[B_AUD][N_VOC];    // Linear vocal-to-auditory map
  Real W2[B_AUD][N_VOC];    // Quadratic energy map (m_i^2)
  Real b0[B_AUD];           // Bias
  AV2_HD void reset() {
    for (int b = 0; b < B_AUD; b++) {
      b0[b] = Real(0);
      for (int i = 0; i < N_VOC; i++) { W1[b][i] = Real(0); W2[b][i] = Real(0); }
    }
  }
  AV2_HD void predict(const Real m[N_VOC], Real out[B_AUD]) const {
    for (int b = 0; b < B_AUD; b++) {
      Real s = b0[b];
      for (int i = 0; i < N_VOC; i++) {
        s += W1[b][i] * m[i] + W2[b][i] * (m[i] * m[i]);
      }
      out[b] = s > Real(0) ? s : Real(0);
    }
  }
  AV2_HD void update(const Real m[N_VOC], const Real aud_actual[B_AUD]) {
    Real pred[B_AUD];
    predict(m, pred);
    constexpr Real eta = Real(0.06);
    for (int b = 0; b < B_AUD; b++) {
      Real err = aud_actual[b] - pred[b];
      b0[b] = av_clamp(b0[b] + eta * Real(0.3) * err, Real(-1), Real(2));
      for (int i = 0; i < N_VOC; i++) {
        W1[b][i] = av_clamp(W1[b][i] + eta * err * m[i], Real(-3), Real(3));
        W2[b][i] = av_clamp(W2[b][i] + eta * err * (m[i] * m[i]), Real(-3), Real(3));
      }
    }
  }
};

struct AV2Brain {
  Gene g;
  int cap, active, cooldown;
  bool first_step;
  Real nov;
  Sensor vis_s[B_VIS], aud_s[B_AUD], soc_s;
  Real echo[B_AUD];
  Real prev_aud[B_AUD];
  Real center[K_MAX][B_VIS];
  Real beta[K_MAX];
  Real value[K_MAX];
  Real rho_col[K_MAX];
  Real myelin[K_MAX];
  Real p_col[K_MAX];
  Real h[K_MAX][2];
  Real feat[J_MAX];
  Real baseline, smooth, Vprev, delta, E_err, mod;
  Real soc_base;
  Real total_act, weighted_mastery;
  Channel ch[N_VOC];
  // Active software foveal gaze state
  Real gaze_vel[N_GAZE];
  // Hippocampus + self-learned forward vocal model for overt-silent Subvocal Dream Replay!
  HippSlot hipp[HIPP_CAP];
  int hipp_ptr;
  SelfVoiceModel fwd_voice;
  Real dream_m[N_VOC]; // Internal imagined vocal muscle state during overt-silent Dream!

  AV2_HD void init(const float *dna, int arm, int capacity = 16) {
    g.load(dna, arm);
    cap = capacity > K_MAX ? K_MAX : capacity;
    active = 0; // Always born with 0 active microcolumns!
    cooldown = 0;
    first_step = true;
    nov = Real(0);
    baseline = Real(0);
    smooth = Real(0);
    Vprev = Real(0);
    delta = Real(0);
    E_err = Real(0);
    mod = Real(0);
    soc_base = Real(0);
    total_act = Real(0);
    weighted_mastery = Real(0);
    for (int j = 0; j < B_VIS; j++) vis_s[j].reset();
    for (int j = 0; j < B_AUD; j++) { aud_s[j].reset(); echo[j] = Real(0); prev_aud[j] = Real(0); }
    soc_s.reset();
    for (int k = 0; k < K_MAX; k++) {
      for (int j = 0; j < B_VIS; j++) center[k][j] = Real(0);
      beta[k] = g.initial;
      value[k] = Real(0);
      rho_col[k] = Real(0);
      myelin[k] = Real(0);
      p_col[k] = Real(0);
      h[k][0] = Real(0);
      h[k][1] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) {
      ch[i].vel.reset();
      ch[i].dq = Real(0);
      ch[i].m_pos = Real(0);
      ch[i].prev_u = Real(0);
      ch[i].power = Real(0.0004);
      ch[i].cross = Real(0.0004);
      ch[i].r = Real(0);
      ch[i].color = Real(0);
      for (int j = 0; j < J_MAX; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      dream_m[i] = Real(0);
    }
    gaze_vel[0] = Real(0); gaze_vel[1] = Real(0);
    hipp_ptr = 0;
    for (int s = 0; s < HIPP_CAP; s++) {
      hipp[s].valid = false;
      hipp[s].priority = Real(0);
      for (int j = 0; j < B_VIS; j++) hipp[s].vis[j] = Real(0);
      for (int j = 0; j < B_AUD; j++) hipp[s].aud[j] = Real(0);
    }
    fwd_voice.reset();
  }

  AV2_HD void store_hippocampus(const Real vis_raw[B_VIS], const Real aud_snap[B_AUD], Real prio) {
    // Check if already close to an existing slot; if so refresh it
    int best = -1;
    Real best_d = Real(0.25);
    for (int s = 0; s < HIPP_CAP; s++) {
      if (!hipp[s].valid) continue;
      Real d2 = Real(0);
      for (int j = 0; j < B_VIS; j++) { Real e = vis_raw[j] - hipp[s].vis[j]; d2 += e * e; }
      if (d2 < best_d) { best_d = d2; best = s; }
    }
    int slot = best >= 0 ? best : (hipp_ptr++ % HIPP_CAP);
    hipp[slot].valid = true;
    hipp[slot].priority = prio;
    for (int j = 0; j < B_VIS; j++) hipp[slot].vis[j] = vis_raw[j];
    for (int j = 0; j < B_AUD; j++) hipp[slot].aud[j] = aud_snap[j];
  }

  // One 50 Hz tick.
  // periph[2]: peripheral visual salience gradient (dx, dy) in camera frame (drives software fovea!)
  // social_raw: observable caregiver smiling/affirming reaction stream [0, 1]
  // dream_mode: overt vocal muscles muted (out_u[0..3]=0), internal subvocalization via fwd_voice!
  AV2_HD void tick(const Real vis_raw[B_VIS], const Real periph[2], const Real aud_raw[B_AUD],
                   Real social_raw, const Real m_pos[N_VOC], const Real m_vel[N_VOC],
                   const Real noise[N_VOC], bool adapt, bool plastic, bool listen_mode,
                   bool dream_mode, bool freeze_gaze,
                   Real out_u[N_VOC], Real out_gaze_delta[N_GAZE]) {
    // Active software foveal gaze control (smooth visceral orienting reflex, zero motors!)
    if (freeze_gaze || dream_mode) {
      out_gaze_delta[0] = Real(0);
      out_gaze_delta[1] = Real(0);
    } else {
      for (int a = 0; a < N_GAZE; a++) {
        gaze_vel[a] = (Real(1) - g.gaze_damp) * gaze_vel[a] + g.gaze_gain * av_tanh(periph[a]);
        out_gaze_delta[a] = Real(0.08) * av_tanh(gaze_vel[a]);
      }
    }

    // Online self-voice forward model update ONLY during real non-listening self-vocalization!
    if (adapt && !listen_mode && !dream_mode) {
      fwd_voice.update(m_pos, aud_raw);
    }

    Real f_vis[B_VIS];
    for (int j = 0; j < B_VIS; j++) f_vis[j] = vis_s[j].read(vis_raw[j], first_step, adapt && !dream_mode);

    // During overt-silent Dream Mode, internal auditory feedback comes from self-learned fwd_voice!
    Real aud_eff[B_AUD];
    if (dream_mode) {
      fwd_voice.predict(dream_m, aud_eff);
    } else {
      for (int j = 0; j < B_AUD; j++) aud_eff[j] = aud_raw[j];
    }

    Real aud_rel[B_AUD];
    Real aud_low = Real(0), aud_high = Real(0), da_norm2 = Real(0);
    for (int j = 0; j < B_AUD; j++) {
      aud_rel[j] = aud_s[j].read(aud_eff[j], first_step, adapt && !dream_mode);
      if (j < 4) aud_low += aud_rel[j];
      else aud_high += aud_rel[j];
      Real da = aud_eff[j] - prev_aud[j];
      da_norm2 += da * da;
      prev_aud[j] = aud_eff[j];
    }
    aud_low *= Real(0.25);
    aud_high *= Real(0.25);
    Real da_mag = av_sqrt(da_norm2);

    // Passive sensory echoic trace
    if (listen_mode) {
      for (int j = 0; j < B_AUD; j++) echo[j] = Real(0.82) * echo[j] + Real(0.18) * aud_raw[j];
    } else if (!adapt && !dream_mode) {
      for (int j = 0; j < B_AUD; j++) echo[j] = Real(0);
    }

    Real echo_e2 = Real(0);
    for (int j = 0; j < B_AUD; j++) echo_e2 += echo[j] * echo[j];
    bool has_echo = (!listen_mode) && (adapt || dream_mode) && (echo_e2 > Real(0.01));

    // Social caregiver positive reaction stream (observable continuous visual/affective cue!)
    Real soc_rel = soc_s.read(social_raw, first_step, adapt && !dream_mode);
    bool has_social = g.use_social && (!listen_mode) && (!dream_mode) && adapt && (social_raw > Real(0.01));

    Real r_int = Real(0);
    Real match_t = Real(0);
    bool learning_active = false;
    if (has_echo) {
      Real e2 = Real(0);
      for (int j = 0; j < B_AUD; j++) {
        Real q = aud_s[j].scale();
        Real d = av_symlog((echo[j] - aud_eff[j]) / q);
        e2 += d * d;
      }
      E_err = av_sqrt(e2 / Real(B_AUD));
      r_int = -E_err;
      match_t = av_exp(Real(-0.85) * E_err);
      learning_active = true;
    } else if (has_social) {
      // Pure social positive-reaction learning (like baby saying "mama/papa" shaped by smiles!)
      r_int = g.social_weight * (social_raw - Real(0.5)) + Real(0.15) * soc_rel;
      match_t = av_clamp(social_raw, Real(0), Real(1));
      E_err = Real(1) - match_t;
      learning_active = true;
    } else {
      E_err = Real(0);
      r_int = Real(0);
      match_t = Real(0);
    }

    // Vocal channel self-causality & exploration noise (permutation-exact)
    Real pooled = Real(0), randomSum = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      Channel &c = ch[i];
      if (adapt || dream_mode) {
        Real cur_m = dream_mode ? dream_m[i] : m_pos[i];
        Real du = c.prev_u - c.m_pos;
        if (!dream_mode) {
          c.power += g.rate * (du * du - c.power);
          c.cross += g.rate * (av_abs(du) * da_mag - c.cross);
          c.r = av_soft(Real(3) * c.cross / (c.power + Real(0.0001)));
        }
        c.m_pos = cur_m;
        c.color = g.rho * c.color + g.white * noise[i];
      }
      pooled += c.r;
      randomSum += c.color;
    }
    Real mean_r = pooled / Real(N_VOC);

    // Dynamic microcolumn recruitment from 0 at birth (never during pure readout or dream!)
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
        if (vis_e2 > Real(0.08)) {
          int k = active++;
          for (int j = 0; j < B_VIS; j++) center[k][j] = f_vis[j];
          beta[k] = g.initial;
          d2[k] = Real(0);
          d_min = Real(0);
          nov = Real(0);
          cooldown = 35;
        }
      } else {
        Real clamped_d = d_min > Real(16) ? Real(16) : d_min;
        nov = Real(0.88) * nov + Real(0.12) * clamped_d;
        if (active < cap && cooldown == 0 && nov > g.theta_grow && vis_e2 > Real(0.08)) {
          int k = active++;
          for (int j = 0; j < B_VIS; j++) center[k][j] = f_vis[j];
          beta[k] = g.initial;
          value[k] = Real(0);
          rho_col[k] = Real(0);
          myelin[k] = Real(0);
          h[k][0] = Real(0);
          h[k][1] = Real(0);
          d2[k] = Real(0);
          d_min = Real(0);
          nov = Real(0);
          cooldown = 35;
        }
      }
    }

    // Zero-Softmax Divisive Lateral Inhibition Routing (proven winner from AV-1!)
    total_act = Real(0);
    weighted_mastery = Real(0);
    Real vt = Real(0);
    if (active > 0) {
      Real sum_a = Real(0);
      for (int k = 0; k < active; k++) {
        Real ak = av_exp(-beta[k] * d2[k]);
        p_col[k] = ak;
        sum_a += ak;
      }
      Real den = g.eps0 + sum_a;
      for (int k = 0; k < active; k++) {
        p_col[k] /= den;
        total_act += p_col[k];
        weighted_mastery += p_col[k] * rho_col[k];
        vt += p_col[k] * value[k];
      }
    }
    for (int k = active; k < cap; k++) p_col[k] = Real(0);

    // Neuromodulator (driven by echoic imitation OR social smile OR internal dream!)
    if (learning_active) {
      Real cur_base = has_social && !has_echo ? soc_base : baseline;
      delta = (r_int - cur_base) + g.gamma_V * (vt - Vprev);
      Vprev = vt;
      mod = av_tanh(g.b[56] * delta);
      if (plastic) {
        Real lr_scale = dream_mode ? g.dream_lr : Real(1);
        for (int k = 0; k < active; k++) {
          Real rate_v = g.lr_V * lr_scale * p_col[k];
          value[k] += rate_v * av_soft(delta) - Real(0.001) * rate_v * value[k];
        }
      }
      if (has_social && !has_echo) {
        soc_base += Real(0.08) * (r_int - soc_base);
      } else {
        baseline += g.base * (r_int - baseline);
      }
      smooth += g.rate * (r_int - smooth);
    } else {
      delta = Real(0);
      mod = Real(0);
      Vprev = vt;
    }

    Real speed = av_soft(smooth);
    Real ctx = Real(2) * av_gate(g.b[32] * speed);
    Real target_beta_base = Real(0.25) + Real(4.50) * av_gate(g.b[49] + g.b[50] * speed);
    Real jitter_col = ((adapt || dream_mode) && !listen_mode)
                          ? Real(0.04) * av_gate(g.b[39]) * av_soft(randomSum / av_sqrt(Real(N_VOC)))
                          : Real(0);

    int dyn = 2 * cap;
    for (int k = 0; k < active; k++) {
      Real pk = p_col[k];
      Real e0 = h[k][0], i0 = h[k][1];
      Real r0 = g.W[0][0] * e0 + g.W[0][1] * i0 + g.U[0][0] * pk + g.U[0][1] * aud_low +
                g.U[0][2] * aud_high + jitter_col;
      Real r1 = g.W[1][0] * e0 + g.W[1][1] * i0 + g.U[1][0] * pk + g.U[1][1] * aud_low +
                g.U[1][2] * aud_high - jitter_col;
      h[k][0] = (Real(1) - g.alpha[0]) * e0 + g.alpha[0] * av_tanh(r0);
      h[k][1] = (Real(1) - g.alpha[1]) * i0 + g.alpha[1] * av_tanh(r1);

      if (learning_active && plastic) {
        rho_col[k] += Real(0.04) * pk * (match_t - rho_col[k]);
        Real m_tgt = av_gate(Real(6) * (rho_col[k] - g.myelin_thresh));
        Real mr = (m_tgt < myelin[k]) ? (Real(3) * g.myelin_rate) : g.myelin_rate;
        myelin[k] += mr * pk * (m_tgt - myelin[k]);
      }

      if ((adapt || dream_mode) && !listen_mode) {
        Real plast_k = Real(1) - Real(0.95) * myelin[k];
        Real col_tgt_beta = target_beta_base * (Real(0.35) + Real(1.15) * rho_col[k]);
        beta[k] += g.sharpen * pk * plast_k * (col_tgt_beta - beta[k]);
        beta[k] = av_clamp(beta[k], Real(0.15), Real(8.0));
        if (!dream_mode) {
          for (int j = 0; j < B_VIS; j++) {
            center[k][j] += g.pull * pk * plast_k * (f_vis[j] - center[k][j]);
          }
        }
      }
      feat[2 * k] = pk * h[k][0];
      feat[2 * k + 1] = pk * h[k][1];
    }
    for (int k = active; k < cap; k++) {
      feat[2 * k] = Real(0);
      feat[2 * k + 1] = Real(0);
    }

    // Vocal muscle readout + local 3-factor plasticity
    Real lr_dream = dream_mode ? g.dream_lr : Real(1);
    for (int i = 0; i < N_VOC; i++) {
      Channel &c = ch[i];
      auto ch_g = [&](int j) -> Real {
        return av_gate(g.b[j] + g.b[j + 1] * c.r + g.b[j + 2] * mean_r);
      };
      Real m_gain = Real(0.12) + Real(2.48) * ch_g(35);
      Real mastery_quiet = Real(1) - av_gate(g.b[57]) * weighted_mastery;
      Real sigma = ((adapt || dream_mode) && !listen_mode)
                       ? (Real(0.012) + Real(0.26) * ch_g(38) * mastery_quiet)
                       : Real(0);
      Real p_lr = (Real(0.02) + Real(1.98) * ch_g(41)) * lr_dream;
      Real xi = ((adapt || dream_mode) && !listen_mode) ? (sigma * c.color) : Real(0);
      Real cur_vel = dream_mode ? Real(0) : m_vel[i];
      c.dq = c.vel.read(cur_vel, first_step, adapt && !dream_mode);

      Real u = Real(0);
      int n_feat = dyn + 1;
      for (int j = 0; j < n_feat; j++) {
        Real pre = (j == dyn) ? (total_act * c.dq) : feat[j];
        Syn &s = c.syn[j];
        u += s.w * pre;
        if (plastic && learning_active) {
          Real plast_k = Real(1);
          if (j < dyn) {
            int col_idx = j >> 1;
            plast_k = Real(1) - Real(0.95) * myelin[col_idx];
          }
          Real tau = (j == dyn ? g.bal : Real(1)) * plast_k;
          Real ue = mod * p_lr * s.e;
          Real dw, ds1, ds2;
          g.change(s.w, s.s1, s.s2, ue, ctx, tau, dw, ds1, ds2);
          s.w = av_clamp(s.w + dw, Real(-8), Real(8));
          s.s1 = av_clamp(s.s1 + ds1, Real(-4), Real(4));
          s.s2 = av_clamp(s.s2 + ds2, Real(-4), Real(4));
          Real post = xi;
          Real e_new = g.trace * s.e + s.lag;
          s.lag = pre * post;
          s.e = av_clamp(e_new, Real(-4), Real(4));
        } else if (listen_mode) {
          s.e *= Real(0.5);
          s.lag = Real(0);
        }
      }
      Real internal_u = listen_mode ? Real(0) : av_tanh(m_gain * u + xi);
      if (dream_mode) {
        // OVERT-SILENT SUBVOCALIZATION: physical vocal muscles stay 0.0, internal dream_m evolves!
        dream_m[i] = Real(0.55) * dream_m[i] + Real(0.45) * internal_u;
        out_u[i] = Real(0);
        c.prev_u = internal_u;
      } else {
        out_u[i] = internal_u;
        c.prev_u = internal_u;
      }
    }
    first_step = false;
  }
};

struct Concept2 {
  Real vis[B_VIS];
  Real m0[N_VOC];
  Real m1[N_VOC];
  Real omega;
  Real pos_x, pos_y; // Object 2D position on camera canvas [-0.75, 0.75]^2
};

struct AV2World {
  Real Q_throat[N_VOC][N_VOC];
  Real ch_gain[N_VOC];
  Real m_pos[N_VOC], m_vel[N_VOC], prev_u[N_VOC];
  Real gaze_x, gaze_y; // Software fovea center on 2D camera canvas [-1, 1]^2
  Real room[B_AUD];
  Real formant_shift, alpha_rev, sigma_mic, sigma_vis;
  // Caregiver social reaction delay ring (10 ticks = 200 ms human reaction time!)
  Real social_ring[10];
  int social_ptr;
  Concept2 concepts[N_CONCEPTS];

  AV2_HD void init(uint64_t seed, bool hard_blind) {
    Rng rng(seed);
    for (int r = 0; r < N_VOC; r++) {
      for (int c = 0; c < N_VOC; c++) Q_throat[r][c] = rng.normal();
      for (int p = 0; p < r; p++) {
        Real dot = Real(0);
        for (int c = 0; c < N_VOC; c++) dot += Q_throat[r][c] * Q_throat[p][c];
        for (int c = 0; c < N_VOC; c++) Q_throat[r][c] -= dot * Q_throat[p][c];
      }
      Real nrm = Real(0);
      for (int c = 0; c < N_VOC; c++) nrm += Q_throat[r][c] * Q_throat[r][c];
      nrm = av_sqrt(nrm + Real(1e-8));
      for (int c = 0; c < N_VOC; c++) Q_throat[r][c] /= nrm;
    }
    for (int i = 0; i < N_VOC; i++) {
      ch_gain[i] = Real(0.88) + Real(0.24) * rng.uniform();
      m_pos[i] = Real(0); m_vel[i] = Real(0); prev_u[i] = Real(0);
    }
    gaze_x = Real(0); gaze_y = Real(0);
    for (int b = 0; b < B_AUD; b++) room[b] = Real(0);
    for (int s = 0; s < 10; s++) social_ring[s] = Real(0);
    social_ptr = 0;
    formant_shift = Real(0);
    alpha_rev = Real(0.15);
    sigma_mic = Real(0.015);
    sigma_vis = Real(0.03);

    for (int m = 0; m < N_CONCEPTS; m++) {
      for (int tries = 0; tries < 64; tries++) {
        Real n2 = Real(0);
        for (int j = 0; j < B_VIS; j++) {
          concepts[m].vis[j] = rng.normal();
          n2 += concepts[m].vis[j] * concepts[m].vis[j];
        }
        Real inv = Real(1) / av_sqrt(n2 + Real(1e-8));
        for (int j = 0; j < B_VIS; j++) concepts[m].vis[j] *= inv;
        bool ok = true;
        Real max_dot = m < 10 ? Real(0.42) : Real(0.58);
        for (int p = 0; p < m; p++) {
          Real dot = Real(0);
          for (int j = 0; j < B_VIS; j++) dot += concepts[m].vis[j] * concepts[p].vis[j];
          if (dot > max_dot) { ok = false; break; }
        }
        if (ok) break;
      }
      Real n0 = Real(0), n1 = Real(0);
      for (int i = 0; i < N_VOC; i++) {
        concepts[m].m0[i] = rng.normal();
        concepts[m].m1[i] = rng.normal();
        n0 += concepts[m].m0[i] * concepts[m].m0[i];
        n1 += concepts[m].m1[i] * concepts[m].m1[i];
      }
      Real amp0 = Real(0.75) + Real(0.22) * rng.uniform();
      Real amp1 = hard_blind ? (Real(0.24) + Real(0.14) * rng.uniform())
                             : (Real(0.12) + Real(0.12) * rng.uniform());
      Real inv0 = amp0 / av_sqrt(n0 + Real(1e-8));
      Real inv1 = amp1 / av_sqrt(n1 + Real(1e-8));
      for (int i = 0; i < N_VOC; i++) { concepts[m].m0[i] *= inv0; concepts[m].m1[i] *= inv1; }
      concepts[m].omega = hard_blind ? (Real(2.5) + Real(2.5) * rng.uniform())
                                     : (Real(1.4) + Real(1.4) * rng.uniform());
      // Place object in non-center 2D quadrant (radius 0.45..0.78) so infant MUST move fovea!
      Real ang = Real(6.2831853) * rng.uniform();
      Real rad = Real(0.45) + Real(0.33) * rng.uniform();
      concepts[m].pos_x = rad * std::cos(ang);
      concepts[m].pos_y = rad * std::sin(ang);
    }
  }

  AV2_HD void synthesize_cochlea(const Real y_vec[N_VOC], Real shift, Real spec[B_AUD], Real &amp_out) const {
    Real mag = av_sqrt(y_vec[0]*y_vec[0] + y_vec[1]*y_vec[1] + y_vec[2]*y_vec[2] + y_vec[3]*y_vec[3]);
    if (mag <= Real(0.06)) {
      amp_out = Real(0);
      for (int b = 0; b < B_AUD; b++) spec[b] = Real(0);
      return;
    }
    Real amp = av_tanh(Real(1.4) * (mag - Real(0.06)));
    amp_out = amp;
    Real inv = Real(1) / (mag + Real(1e-6));
    Real u0 = y_vec[0]*inv, u1 = y_vec[1]*inv, u2 = y_vec[2]*inv, u3 = y_vec[3]*inv;
    Real mu1 = av_clamp(Real(0.22) + Real(0.20)*u0 + Real(0.08)*u1 + shift, Real(0.02), Real(0.52));
    Real mu2 = av_clamp(Real(0.72) + Real(0.20)*u2 + Real(0.08)*u3 + shift, Real(0.45), Real(0.98));
    Real w1 = Real(0.50) + Real(0.30)*u1;
    Real w2 = Real(1) - w1;
    constexpr Real inv2sig2 = Real(1) / (Real(2) * Real(0.11) * Real(0.11));
    for (int b = 0; b < B_AUD; b++) {
      Real fb = Real(b) / Real(B_AUD - 1);
      Real d1 = fb - mu1, d2 = fb - mu2;
      spec[b] = amp * (w1 * av_exp(-d1*d1*inv2sig2) + w2 * av_exp(-d2*d2*inv2sig2));
    }
  }

  AV2_HD void teacher_sound(int m, Real tau_s, Real spec[B_AUD]) const {
    Real y[N_VOC];
    Real mod = std::sin(concepts[m].omega * tau_s);
    for (int i = 0; i < N_VOC; i++) y[i] = concepts[m].m0[i] + mod * concepts[m].m1[i];
    Real amp = Real(0);
    synthesize_cochlea(y, Real(0), spec, amp);
  }

  // Render 2D foveal retina + peripheral visual salience gradient!
  // If gaze is far from object (> 0.35), foveal acuity drops sharply (forcing active gaze!)
  AV2_HD Real render_camera(int concept_idx, Real t_s, Rng &rng,
                            Real vis_out[B_VIS], Real periph_out[2]) const {
    if (concept_idx < 0) {
      periph_out[0] = Real(0.02) * rng.normal();
      periph_out[1] = Real(0.02) * rng.normal();
      for (int j = 0; j < B_VIS; j++) vis_out[j] = sigma_vis * rng.normal();
      return Real(0);
    }
    // Gentle continuous object motion on 2D canvas
    Real ox = av_clamp(concepts[concept_idx].pos_x + Real(0.08) * std::sin(Real(0.7) * t_s), Real(-0.85), Real(0.85));
    Real oy = av_clamp(concepts[concept_idx].pos_y + Real(0.08) * std::cos(Real(0.6) * t_s), Real(-0.85), Real(0.85));
    Real dx = ox - gaze_x;
    Real dy = oy - gaze_y;
    Real dist2 = dx * dx + dy * dy;
    // Foveal acuity envelope (sigma_fov = 0.28): sharp only when fovea tracks object!
    Real acuity = av_exp(-dist2 / (Real(2) * Real(0.28) * Real(0.28)));
    periph_out[0] = dx + Real(0.03) * rng.normal();
    periph_out[1] = dy + Real(0.03) * rng.normal();
    for (int j = 0; j < B_VIS; j++) {
      vis_out[j] = acuity * concepts[concept_idx].vis[j] + sigma_vis * rng.normal();
    }
    return acuity;
  }

  AV2_HD void step_physics(const Real u_cmd[N_VOC], const Real gaze_delta[N_GAZE],
                           const Real teacher_spec[B_AUD], Rng &rng,
                           Real aud_mic[B_AUD], Real self_spec[B_AUD], Real &self_amp) {
    gaze_x = av_clamp(gaze_x + gaze_delta[0], Real(-1), Real(1));
    gaze_y = av_clamp(gaze_y + gaze_delta[1], Real(-1), Real(1));
    Real y_raw[N_VOC];
    for (int i = 0; i < N_VOC; i++) {
      Real u_eff = av_clamp(prev_u[i], Real(-1), Real(1));
      Real next_m = Real(0.55) * m_pos[i] + Real(0.45) * u_eff;
      m_vel[i] = (next_m - m_pos[i]) * Real(50);
      m_pos[i] = next_m;
      prev_u[i] = u_cmd[i];
    }
    for (int r = 0; r < N_VOC; r++) {
      Real s = Real(0);
      for (int c = 0; c < N_VOC; c++) s += Q_throat[r][c] * (ch_gain[c] * m_pos[c]);
      y_raw[r] = s;
    }
    synthesize_cochlea(y_raw, formant_shift, self_spec, self_amp);
    for (int b = 0; b < B_AUD; b++) {
      room[b] = alpha_rev * room[b] + (Real(1) - alpha_rev) * (self_spec[b] + teacher_spec[b]);
      Real v = room[b] + sigma_mic * rng.normal();
      aud_mic[b] = v > Real(0) ? v : Real(0);
    }
  }
};

AV2_HD inline Real spectral_match2(const Real a[B_AUD], const Real b[B_AUD], Real &cos_out) {
  Real dot = Real(0), na2 = Real(0), nb2 = Real(0), se = Real(0);
  for (int j = 0; j < B_AUD; j++) {
    dot += a[j] * b[j];
    na2 += a[j] * a[j];
    nb2 += b[j] * b[j];
    Real d = a[j] - b[j];
    se += d * d;
  }
  Real na = av_sqrt(na2), nb = av_sqrt(nb2);
  if (na < Real(0.05) || nb < Real(0.05)) { cos_out = Real(0); return Real(0); }
  Real cs = dot / (na * nb + Real(1e-8));
  cos_out = cs;
  Real rmse = av_sqrt(se / Real(B_AUD));
  Real rmsb = av_sqrt(nb2 / Real(B_AUD));
  Real amp_pen = Real(1) - Real(0.55) * (rmse / (rmsb + Real(0.08)));
  if (amp_pen < Real(0)) amp_pen = Real(0);
  return cs > Real(0) ? (cs * amp_pen) : Real(0);
}

struct AV2Result {
  Real fitness;
  Real imit_before_dream;   // m=0..3 match after only 2 brief exposures (before Dream!)
  Real imit_after_dream;    // m=0..3 match AFTER overt-silent Subvocal Dream Replay!
  Real dream_gain;          // imit_after_dream - imit_before_dream
  Real social_match;        // m=4,5 match learned PURELY from caregiver smile reactions!
  Real gaze_acuity;         // Mean foveal tracking acuity on 2D moving objects!
  Real unseen_amp;          // > 1 unseen object vocal energy (lower = less hallucination)
  Real unseen_silence_rate; // > 1 unseen silence rate (< 0.10)
  Real auroc_unseen;        // [0,rho] vs >1 native separation
  Real auroc_uncert;        // [0,rho] vs [rho,1] native separation
  Real active_cols_p3;
  // Blind scaling & dialogue tests
  Real scale20_mean_match;  // Mean match across ALL 20 continual concepts!
  Real scale20_mastered_cnt;// Count of 20 concepts with match >= 0.65
  Real scale20_active_cols; // Final recruited columns in 20-concept stream
  Real dialogue_acc;        // Two-agent zero-tokenizer continuous acoustic communication accuracy!
  Real dialogue_cos;        // Acoustic transfer fidelity between Speaker A and blind Listener B
  uint64_t trace_hash;
};

AV2_HD inline void readout_concept2(const AV2Brain &src_br, const AV2World &src_w,
                                    AV2Brain &br, AV2World &w,
                                    int cid, uint64_t seed, bool freeze_gaze,
                                    Real &match_out, Real &amp_out, Real &acuity_out,
                                    Real &act_out, Real &rho_out, uint64_t &hash_io) {
  br = src_br;
  w = src_w;
  Rng rng(seed);
  // Start fovea at origin (0,0) so infant MUST actively orient to random 2D object position!
  w.gaze_x = Real(0); w.gaze_y = Real(0);
  br.gaze_vel[0] = Real(0); br.gaze_vel[1] = Real(0);
  for (int i = 0; i < N_VOC; i++) { w.m_pos[i] = Real(0); w.m_vel[i] = Real(0); w.prev_u[i] = Real(0); }
  for (int b = 0; b < B_AUD; b++) w.room[b] = Real(0);
  for (int k = 0; k < br.cap; k++) { br.h[k][0] = Real(0); br.h[k][1] = Real(0); }
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u[N_VOC]{}, gd[N_GAZE]{}, vis[B_VIS]{}, per[2]{}, aud[B_AUD]{}, self_s[B_AUD]{};

  Real sm = Real(0), sa = Real(0), sq = Real(0), sact = Real(0), srho = Real(0);
  int cnt = 0;
  for (int t = 0; t < 110; t++) {
    Real aq = w.render_camera(cid, Real(t) * Real(0.02), rng, vis, per);
    Real s_amp = Real(0);
    w.step_physics(u, gd, zero_s, rng, aud, self_s, s_amp);
    br.tick(vis, per, aud, Real(0), w.m_pos, w.m_vel, nz, false, false, false, false, freeze_gaze, u, gd);
    if (t >= 40) {
      Real tgt[B_AUD];
      w.teacher_sound(cid, Real(t - 40) * Real(0.02), tgt);
      Real cs = Real(0);
      sm += spectral_match2(self_s, tgt, cs);
      sa += s_amp;
      sq += aq;
      sact += br.total_act;
      srho += br.weighted_mastery;
      cnt++;
      int q = int(u[0] * Real(10000));
      hash_io = (hash_io ^ uint64_t(q + 32768)) * 1099511628211ULL;
    }
  }
  Real inv = Real(1) / Real(cnt);
  match_out = sm * inv; amp_out = sa * inv; acuity_out = sq * inv;
  act_out = sact * inv; rho_out = srho * inv;
}

AV2_HD inline AV2Result evaluate_av2_buf(AV2Brain &br, AV2Brain &br_c, AV2World &w, AV2World &w_c,
                                         const float *dna, int arm, uint64_t seed,
                                         bool full_blind, int cap_override = 16,
                                         bool freeze_after_babble = false,
                                         bool freeze_gaze = false,
                                         bool run_20concept_scale = false,
                                         bool run_dialogue = false,
                                         bool mute_dialogue = false) {
  w.init(seed, full_blind);
  br.init(dna, arm, cap_override);
  Rng rng(seed ^ 0x517cc1b727220a95ULL);

  Real vis[B_VIS]{}, per[2]{}, aud[B_AUD]{}, self_s[B_AUD]{}, teach_s[B_AUD]{}, zero_s[B_AUD]{};
  Real u[N_VOC]{}, gd[N_GAZE]{}, nz[N_VOC]{};
  uint64_t th = 1469598103934665603ULL;

  // ===== PHASE 1: Vocal Babbling & Self-Voice Forward Model Acquisition (14 s = 700 ticks) =====
  for (int t = 0; t < 700; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    w.render_camera(-1, Real(t) * Real(0.02), rng, vis, per);
    Real s_amp = Real(0);
    w.step_physics(u, gd, zero_s, rng, aud, self_s, s_amp);
    br.tick(vis, per, aud, Real(0), w.m_pos, w.m_vel, nz, true, true, false, false, freeze_gaze, u, gd);
  }

  bool plastic_on = !freeze_after_babble;

  // ===== PHASE 2A: Brief 2-Exposure Turn-Taking Imitation (m=0..3 consistent, m=6 contradictory) =====
  // Only 2 brief exposures -> leaves concepts partially learned ([rho,1]) so Subvocal Dream can consolidate!
  for (int rep = 0; rep < 2; rep++) {
    int ids[5] = {0, 1, 2, 3, 6};
    for (int k = 4; k > 0; k--) {
      int sw = int(rng.next_u64() % uint64_t(k + 1));
      int tmp = ids[k]; ids[k] = ids[sw]; ids[sw] = tmp;
    }
    for (int idx = 0; idx < 5; idx++) {
      int cid = ids[idx];
      w.gaze_x = Real(0); w.gaze_y = Real(0);
      Real rand_m0[N_VOC];
      if (cid == 6) {
        Real n0 = Real(0);
        for (int i = 0; i < N_VOC; i++) { rand_m0[i] = rng.normal(); n0 += rand_m0[i]*rand_m0[i]; }
        Real inv = Real(0.85) / av_sqrt(n0 + Real(1e-8));
        for (int i = 0; i < N_VOC; i++) rand_m0[i] *= inv;
      }
      Real snap_vis[B_VIS]{}, snap_aud[B_AUD]{};
      for (int tt = 0; tt < 120; tt++) {
        bool listen = (tt < 45);
        for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
        Real aq = w.render_camera(cid, Real(tt) * Real(0.02), rng, vis, per);
        if (listen) {
          if (cid == 6) { Real da = Real(0); w.synthesize_cochlea(rand_m0, Real(0), teach_s, da); }
          else w.teacher_sound(cid, Real(tt) * Real(0.02), teach_s);
          if (tt == 40 && aq > Real(0.4)) {
            for (int j = 0; j < B_VIS; j++) snap_vis[j] = vis[j];
            for (int j = 0; j < B_AUD; j++) snap_aud[j] = teach_s[j];
          }
        } else {
          for (int b = 0; b < B_AUD; b++) teach_s[b] = Real(0);
        }
        Real s_amp = Real(0);
        w.step_physics(u, gd, teach_s, rng, aud, self_s, s_amp);
        br.tick(vis, per, aud, Real(0), w.m_pos, w.m_vel, nz, true, plastic_on, listen, false, freeze_gaze, u, gd);
      }
      // Hippocampal fast snapshot at end of novel episode (for consistent/real exposures)
      if (cid < 4) br.store_hippocampus(snap_vis, snap_aud, Real(1) - br.weighted_mastery);
    }
  }

  // ===== PHASE 2B: PURE SOCIAL REACTION LEARNING (m=4, 5 — Caregiver NEVER speaks first! Only smiles!) =====
  // User's insight: baby babbles at "mama/papa" object, caregiver smiles warmly when sound approaches target!
  for (int rep = 0; rep < 4; rep++) {
    for (int cid = 4; cid <= 5; cid++) {
      w.gaze_x = Real(0); w.gaze_y = Real(0);
      for (int b = 0; b < B_AUD; b++) br.echo[b] = Real(0); // ZERO acoustic echo! Pure social smile!
      for (int s = 0; s < 10; s++) w.social_ring[s] = Real(0);
      for (int tt = 0; tt < 150; tt++) {
        for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
        w.render_camera(cid, Real(tt) * Real(0.02), rng, vis, per);
        Real s_amp = Real(0);
        w.step_physics(u, gd, zero_s, rng, aud, self_s, s_amp);
        // Caregiver computes observable smile reaction (delayed 200 ms = 10 ticks + noise)
        Real tgt[B_AUD];
        w.teacher_sound(cid, Real(tt) * Real(0.02), tgt);
        Real cs = Real(0);
        Real m_now = spectral_match2(self_s, tgt, cs);
        Real delayed_smile = w.social_ring[w.social_ptr];
        w.social_ring[w.social_ptr] = av_clamp(m_now + Real(0.04) * rng.normal(), Real(0), Real(1));
        w.social_ptr = (w.social_ptr + 1) % 10;
        br.tick(vis, per, aud, delayed_smile, w.m_pos, w.m_vel, nz, true, plastic_on, false, false, freeze_gaze, u, gd);
      }
    }
  }

  AV2Result res{};
  // Measure pre-dream imitation match on m=0..3
  Real pre_m = Real(0);
  for (int m = 0; m < 4; m++) {
    Real mt, ap, aq, ac, rh;
    readout_concept2(br, w, br_c, w_c, m, seed ^ uint64_t(100 + m), freeze_gaze, mt, ap, aq, ac, rh, th);
    pre_m += mt;
  }
  res.imit_before_dream = pre_m * Real(0.25);

  // ===== PHASE 2C: OVERT-SILENT SUBVOCAL DREAM REPLAY (10 s = 500 ticks, dark quiet room, u_vocal == 0!) =====
  if (br.g.use_dream && plastic_on) {
    int n_valid = 0;
    for (int s = 0; s < HIPP_CAP; s++) if (br.hipp[s].valid) n_valid++;
    if (n_valid > 0) {
      int replay_idx = 0;
      for (int ep = 0; ep < 12; ep++) {
        // Pick valid hippocampal snapshot round-robin
        int slot = -1;
        for (int tries = 0; tries < HIPP_CAP; tries++) {
          int cand = (replay_idx++) % HIPP_CAP;
          if (br.hipp[cand].valid) { slot = cand; break; }
        }
        if (slot < 0) break;
        for (int i = 0; i < N_VOC; i++) br.dream_m[i] = Real(0);
        for (int j = 0; j < B_AUD; j++) br.echo[j] = br.hipp[slot].aud[j];
        for (int tt = 0; tt < 50; tt++) {
          for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
          Real dummy_per[2]{}, dummy_u[N_VOC]{}, dummy_gd[N_GAZE]{};
          // Overt muscles strictly muted (out_u == 0)! Internal subvocalization updates cortical synapses!
          br.tick(br.hipp[slot].vis, dummy_per, zero_s, Real(0), br.dream_m, zero_s,
                  nz, true, true, false, true, true, dummy_u, dummy_gd);
        }
      }
      for (int j = 0; j < B_AUD; j++) br.echo[j] = Real(0);
    }
  }

  // ===== PHASE 3: Pure-Readout Exam (Post-Dream Imitation, Social Learning, Active Gaze, 3-Zone AUROC) =====
  Real post_m = Real(0), g_aq = Real(0);
  Real c_act[9]{}, c_rho[9]{};
  for (int m = 0; m < 4; m++) {
    Real mt, ap, aq, ac, rh;
    readout_concept2(br, w, br_c, w_c, m, seed ^ uint64_t(200 + m), freeze_gaze, mt, ap, aq, ac, rh, th);
    post_m += mt; g_aq += aq;
    c_act[m] = ac; c_rho[m] = rh;
  }
  res.imit_after_dream = post_m * Real(0.25);
  res.dream_gain = res.imit_after_dream - res.imit_before_dream;

  Real soc_m = Real(0);
  for (int m = 4; m <= 5; m++) {
    Real mt, ap, aq, ac, rh;
    readout_concept2(br, w, br_c, w_c, m, seed ^ uint64_t(200 + m), freeze_gaze, mt, ap, aq, ac, rh, th);
    soc_m += mt; g_aq += aq;
    c_act[m] = ac; c_rho[m] = rh;
  }
  res.social_match = soc_m * Real(0.5);
  res.gaze_acuity = g_aq / Real(6);

  // Uncertain m=6
  {
    Real mt, ap, aq, ac, rh;
    readout_concept2(br, w, br_c, w_c, 6, seed ^ uint64_t(206), freeze_gaze, mt, ap, aq, ac, rh, th);
    c_act[6] = ac; c_rho[6] = rh;
  }
  // Unseen > 1 concepts m=7, 8
  Real u_amp = Real(0), u_sil = Real(0);
  for (int m = 7; m <= 8; m++) {
    Real mt, ap, aq, ac, rh;
    readout_concept2(br, w, br_c, w_c, m, seed ^ uint64_t(200 + m), freeze_gaze, mt, ap, aq, ac, rh, th);
    u_amp += ap;
    if (ap < Real(0.10)) u_sil += Real(1);
    c_act[m] = ac; c_rho[m] = rh;
  }
  res.unseen_amp = u_amp * Real(0.5);
  res.unseen_silence_rate = u_sil * Real(0.5);
  res.active_cols_p3 = Real(br.active);

  // Exact inline AUROC for 3-zone separation
  Real w_un = Real(0);
  for (int i = 0; i < 4; i++)
    for (int j = 7; j <= 8; j++)
      w_un += (c_act[i] > c_act[j]) ? Real(1) : (c_act[i] == c_act[j] ? Real(0.5) : Real(0));
  res.auroc_unseen = w_un / Real(8);
  Real w_uc = Real(0);
  for (int i = 0; i < 4; i++)
    w_uc += (c_rho[i] > c_rho[6]) ? Real(1) : (c_rho[i] == c_rho[6] ? Real(0.5) : Real(0));
  res.auroc_uncert = w_uc / Real(4);

  // Stone-proof evolutionary fitness (evaluates imitation + social + anti-hallucination + gaze!)
  Real core_skill = Real(0.65) * res.imit_after_dream + Real(0.35) * res.social_match;
  Real S_quiet = av_clamp(Real(1) - res.unseen_amp, Real(0), Real(1));
  Real sep = Real(0.5) * (res.auroc_unseen + res.auroc_uncert);
  res.fitness = Real(2.0) * core_skill +
                Real(1.5) * core_skill * S_quiet +
                Real(1.0) * core_skill * sep +
                Real(0.5) * res.gaze_acuity * core_skill;

#ifndef __CUDA_ARCH__
  // ===== ZERO-SHOT BLIND 20-CONCEPT LIFELONG CAPACITY SCALING STRESS TEST (cap=8 vs 16 vs 32!) =====
  if (run_20concept_scale) {
    AV2Brain br20;
    AV2World w20;
    w20.init(seed ^ 0xabcdef123456ULL, true);
    br20.init(dna, arm, cap_override);
    Rng rng20(seed ^ 0x112233445566ULL);
    // Babble 10 s
    for (int t = 0; t < 500; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rng20.normal();
      w20.render_camera(-1, Real(t)*Real(0.02), rng20, vis, per);
      Real sa = Real(0);
      w20.step_physics(u, gd, zero_s, rng20, aud, self_s, sa);
      br20.tick(vis, per, aud, Real(0), w20.m_pos, w20.m_vel, nz, true, true, false, false, false, u, gd);
    }
    // Stream 20 distinct concepts sequentially (3 turns each = 60 turns)!
    for (int cid = 0; cid < 20; cid++) {
      for (int rep = 0; rep < 3; rep++) {
        w20.gaze_x = Real(0); w20.gaze_y = Real(0);
        for (int tt = 0; tt < 110; tt++) {
          bool listen = (tt < 40);
          for (int i = 0; i < N_VOC; i++) nz[i] = rng20.normal();
          w20.render_camera(cid, Real(tt)*Real(0.02), rng20, vis, per);
          if (listen) w20.teacher_sound(cid, Real(tt)*Real(0.02), teach_s);
          else for (int b = 0; b < B_AUD; b++) teach_s[b] = Real(0);
          Real sa = Real(0);
          w20.step_physics(u, gd, teach_s, rng20, aud, self_s, sa);
          br20.tick(vis, per, aud, Real(0), w20.m_pos, w20.m_vel, nz, true, plastic_on, listen, false, false, u, gd);
        }
      }
    }
    Real m20_sum = Real(0), m20_cnt = Real(0);
    for (int cid = 0; cid < 20; cid++) {
      Real mt, ap, aq, ac, rh;
      readout_concept2(br20, w20, br_c, w_c, cid, seed ^ uint64_t(500 + cid), false, mt, ap, aq, ac, rh, th);
      m20_sum += mt;
      if (mt >= Real(0.65)) m20_cnt += Real(1);
    }
    res.scale20_mean_match = m20_sum / Real(20);
    res.scale20_mastered_cnt = m20_cnt;
    res.scale20_active_cols = Real(br20.active);
  }

  // ===== ZERO-SHOT TWO-AGENT ZERO-TOKENIZER CONTINUOUS VOCAL DIALOGUE =====
  // Speaker A (br, world w) sees visual concept m in {0..3} -> moves fovea -> speaks continuous 8-band sound into noisy room
  // Listener B (independent infant with DIFFERENT random throat & learned concepts 0..3!) is BLIND (vis=0),
  // hears Speaker A's continuous sound wave, identifies which concept A spoke purely by auditory match!
  if (run_dialogue) {
    // Speaker A produces continuous sound for each of m=0..3; Listener B decodes from its own learned memory!
    // Build Listener B's acoustic prototypes from its OWN separate life (different random throat!)
    AV2Brain brB;
    AV2World wB;
    // Same shared world concepts (same "language"), DIFFERENT random throat for Agent B!
    wB = w;
    Rng rngB(seed ^ 0x77777777ULL);
    for (int r = 0; r < N_VOC; r++) {
      for (int c = 0; c < N_VOC; c++) wB.Q_throat[r][c] = rngB.normal();
      for (int p = 0; p < r; p++) {
        Real dot = Real(0);
        for (int c = 0; c < N_VOC; c++) dot += wB.Q_throat[r][c] * wB.Q_throat[p][c];
        for (int c = 0; c < N_VOC; c++) wB.Q_throat[r][c] -= dot * wB.Q_throat[p][c];
      }
      Real nrm = Real(0);
      for (int c = 0; c < N_VOC; c++) nrm += wB.Q_throat[r][c] * wB.Q_throat[r][c];
      nrm = av_sqrt(nrm + Real(1e-8));
      for (int c = 0; c < N_VOC; c++) wB.Q_throat[r][c] /= nrm;
    }
    brB.init(dna, arm, cap_override);
    // Agent B grows up independently learning the same 4 shared concepts in its own throat
    for (int t = 0; t < 400; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rngB.normal();
      wB.render_camera(-1, Real(t)*Real(0.02), rngB, vis, per);
      Real sa = Real(0);
      wB.step_physics(u, gd, zero_s, rngB, aud, self_s, sa);
      brB.tick(vis, per, aud, Real(0), wB.m_pos, wB.m_vel, nz, true, true, false, false, false, u, gd);
    }
    for (int rep = 0; rep < 3; rep++) {
      for (int cid = 0; cid < 4; cid++) {
        wB.gaze_x = Real(0); wB.gaze_y = Real(0);
        for (int tt = 0; tt < 120; tt++) {
          bool listen = (tt < 45);
          for (int i = 0; i < N_VOC; i++) nz[i] = rngB.normal();
          wB.render_camera(cid, Real(tt)*Real(0.02), rngB, vis, per);
          if (listen) wB.teacher_sound(cid, Real(tt)*Real(0.02), teach_s);
          else for (int b = 0; b < B_AUD; b++) teach_s[b] = Real(0);
          Real sa = Real(0);
          wB.step_physics(u, gd, teach_s, rngB, aud, self_s, sa);
          brB.tick(vis, per, aud, Real(0), wB.m_pos, wB.m_vel, nz, true, plastic_on, listen, false, false, u, gd);
        }
      }
    }
    // Now run 4 dialogue trials: Speaker A sees m -> emits sound wave -> noisy channel -> Blind Listener B matches against its own internal 4 concepts (via B's own vocal readout acoustic expectations)!
    Real B_expected[4][B_AUD]{};
    for (int m = 0; m < 4; m++) {
      // B's own internal voice for concept m (pure readout, no teacher!)
      br_c = brB; w_c = wB;
      w_c.gaze_x = Real(0); w_c.gaze_y = Real(0);
      for (int i = 0; i < N_VOC; i++) { w_c.m_pos[i] = Real(0); w_c.m_vel[i] = Real(0); w_c.prev_u[i] = Real(0); }
      for (int b = 0; b < B_AUD; b++) w_c.room[b] = Real(0);
      for (int k = 0; k < br_c.cap; k++) { br_c.h[k][0] = Real(0); br_c.h[k][1] = Real(0); }
      Real u0[N_VOC]{}, gd0[N_GAZE]{}, nz0[N_VOC]{};
      Rng rtmp(seed ^ uint64_t(800 + m));
      for (int t = 0; t < 90; t++) {
        w_c.render_camera(m, Real(t)*Real(0.02), rtmp, vis, per);
        Real sa = Real(0);
        w_c.step_physics(u0, gd0, zero_s, rtmp, aud, self_s, sa);
        br_c.tick(vis, per, aud, Real(0), w_c.m_pos, w_c.m_vel, nz0, false, false, false, false, false, u0, gd0);
        if (t >= 40) for (int b = 0; b < B_AUD; b++) B_expected[m][b] += self_s[b] / Real(50);
      }
    }
    int hits = 0;
    Real cos_sum = Real(0);
    for (int target_m = 0; target_m < 4; target_m++) {
      // Speaker A sees target_m and produces continuous sound wave into shared noisy room
      Real A_wave[B_AUD]{};
      br_c = br; w_c = w;
      w_c.gaze_x = Real(0); w_c.gaze_y = Real(0);
      for (int i = 0; i < N_VOC; i++) { w_c.m_pos[i] = Real(0); w_c.m_vel[i] = Real(0); w_c.prev_u[i] = Real(0); }
      for (int b = 0; b < B_AUD; b++) w_c.room[b] = Real(0);
      for (int k = 0; k < br_c.cap; k++) { br_c.h[k][0] = Real(0); br_c.h[k][1] = Real(0); }
      Real u0[N_VOC]{}, gd0[N_GAZE]{}, nz0[N_VOC]{};
      Rng rtmp(seed ^ uint64_t(900 + target_m));
      for (int t = 0; t < 90; t++) {
        w_c.render_camera(target_m, Real(t)*Real(0.02), rtmp, vis, per);
        Real sa = Real(0);
        w_c.step_physics(u0, gd0, zero_s, rtmp, aud, self_s, sa);
        br_c.tick(vis, per, aud, Real(0), w_c.m_pos, w_c.m_vel, nz0, false, false, false, false, false, u0, gd0);
        if (t >= 40) {
          for (int b = 0; b < B_AUD; b++) {
            Real ch_sig = mute_dialogue ? Real(0) : self_s[b];
            Real noisy = ch_sig + Real(0.025) * rtmp.normal();
            A_wave[b] += (noisy > Real(0) ? noisy : Real(0)) / Real(50);
          }
        }
      }
      // Blind Listener B picks which concept matches A's continuous sound wave!
      int best_m = 0;
      Real best_s = Real(-1);
      for (int m = 0; m < 4; m++) {
        Real cs = Real(0);
        Real sc = spectral_match2(A_wave, B_expected[m], cs);
        if (sc > best_s) { best_s = sc; best_m = m; }
      }
      if (best_m == target_m) hits++;
      Real cs_true = Real(0);
      spectral_match2(A_wave, B_expected[target_m], cs_true);
      cos_sum += cs_true;
    }
    res.dialogue_acc = Real(hits) / Real(4);
    res.dialogue_cos = cos_sum / Real(4);
  }
#endif

  res.trace_hash = th;
  return res;
}

inline AV2Result evaluate_av2(const float *dna, int arm, uint64_t seed,
                              bool full_blind, int cap_override = 16,
                              bool freeze_after_babble = false,
                              bool freeze_gaze = false,
                              bool run_20concept_scale = false,
                              bool run_dialogue = false,
                              bool mute_dialogue = false) {
  AV2Brain br, br_c;
  AV2World w, w_c;
  return evaluate_av2_buf(br, br_c, w, w_c, dna, arm, seed, full_blind, cap_override,
                          freeze_after_babble, freeze_gaze, run_20concept_scale,
                          run_dialogue, mute_dialogue);
}

} // namespace av2
