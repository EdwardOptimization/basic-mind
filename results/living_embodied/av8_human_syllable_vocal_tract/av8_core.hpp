#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define AV8_HD __host__ __device__
#define AV8_NOINLINE __noinline__
#else
#define AV8_HD
#define AV8_NOINLINE
#endif

namespace av8 {

#ifdef AV_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD = 104;
constexpr int N_VOC = 10;          // 10 continuous articulatory vocal-tract muscles
constexpr int B_AUD = 24;          // 24-band Mel cochlea (100 Hz .. 7,200 Hz)
constexpr int D_FEAT = 2 * B_AUD + 1; // 24 aud + 24 daud + 1 local bias = 49
constexpr int V_DIM = 8;           // 8D continuous visual object cue
constexpr int H_DIM = 4;           // 4-state multi-timescale articulatory oscillator
constexpr int T_SYL = 24;          // 24 ticks = 480 ms per CV human syllable
constexpr int K_MAX = 32;
constexpr int DYN_MAX = H_DIM * K_MAX; // 128

AV8_HD inline Real av_sqrt(Real x) { return std::sqrt(x); }
AV8_HD inline Real av_exp(Real x) { return std::exp(x); }
AV8_HD inline Real av_tanh(Real x) { return std::tanh(x); }
AV8_HD inline Real av_abs(Real x) { return std::fabs(x); }
AV8_HD inline Real av_log1p(Real x) { return std::log1p(x); }
AV8_HD inline Real av_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
AV8_HD inline Real av_soft(Real x) { return x / av_sqrt(Real(1) + x * x); }
AV8_HD inline Real av_gate(Real x) { return Real(0.5) + Real(0.5) * av_tanh(x); }
AV8_HD inline Real av_sig2(Real x) { return Real(0.5) + Real(0.5) * av_tanh(Real(2) * x); }
AV8_HD inline Real av_symlog(Real x) {
  Real ax = av_abs(x);
  Real l = av_log1p(ax);
  return x < Real(0) ? -l : l;
}

struct Rng {
  uint64_t s;
  AV8_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  AV8_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  AV8_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  AV8_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return av_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

// Genome layout (ALL <= 400 B = 100 float32!):
//  0..55: b[0..59] (skip 52..55) -> 56 floats (shared local plasticity + column homeostatic law)
// 56..63: lr_V, gamma_V, eps0, theta_grow, myelin_rate, myelin_thresh, col_gain, babble_amp -> 8 floats
// 64..66: static h0_gain, h0_err_gain, h0_alpha -> 3 floats (Arm A: 67f = 268 B)
// 67..93: 4-state articulatory oscillator W_h[4][4] (16) + U_h[4][2] (8) + alpha_h[1..3] (3) -> 27 floats (Arm B: 94f = 376 B)
// 94..99: dorsal_lr, dorsal_decay, dorsal_gain, dorsal_fb, consol_lr, onset_weight -> 6 floats (Arm C: 73f = 292 B; Arm D: 100f = 400 B)
struct Gene {
  int arm;
  bool use_osc;     // Arm 1 (B) or 3 (D)
  bool use_dorsal;  // Arm 2 (C) or 3 (D)

  Real b[60];
  Real lr_V, gamma_V, eps0, theta_grow, myelin_rate, myelin_thresh, col_gain, babble_amp;
  Real W_h[H_DIM][H_DIM];
  Real U_h[H_DIM][2];
  Real U_phasic[2];
  Real alpha_h[H_DIM];

  Real dorsal_lr, dorsal_decay, dorsal_gain, dorsal_fb, consol_lr, onset_weight;

  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  AV8_HD void load(const float *g, int arm_id) {
    arm = arm_id;
    use_osc    = (arm == 1 || arm == 3);
    use_dorsal = (arm == 2 || arm == 3);
    for (int j = 0; j < 60; j++) b[j] = Real(0);
    int pos = 0;
    for (int j = 0; j < 60; j++) {
      if (j >= 52 && j <= 55) continue;
      b[j] = Real(2) * av_tanh(Real(0.5) * Real(g[pos++]));
    }
    // 56..63
    lr_V          = Real(0.002) + Real(0.148) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[56])));
    gamma_V       = Real(0.96)  * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[57])));
    eps0          = Real(0.01)  + Real(1.80)  * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[58])));
    theta_grow    = Real(0.06)  + Real(0.49)  * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[59])));
    myelin_rate   = Real(0.004) + Real(0.096) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[60])));
    myelin_thresh = Real(0.22)  + Real(0.68)  * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[61])));
    col_gain      = Real(0.20)  + Real(2.30)  * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[62])));
    babble_amp    = Real(0.35)  + Real(0.60)  * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[63])));

    for (int r = 0; r < H_DIM; r++) {
      for (int c = 0; c < H_DIM; c++) W_h[r][c] = Real(0);
      U_h[r][0] = U_h[r][1] = Real(0);
      alpha_h[r] = Real(0.2);
    }
    // 64..66 always active (state 0)
    U_h[0][0]  = Real(2) * av_tanh(Real(0.5) * Real(g[64]));
    U_h[0][1]  = av_tanh(Real(g[65]));
    alpha_h[0] = Real(0.05) + Real(0.90) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[66])));
    U_phasic[0] = U_phasic[1] = Real(0);

    if (use_osc) {
      int p = 67;
      for (int r = 0; r < H_DIM; r++)
        for (int c = 0; c < H_DIM; c++)
          W_h[r][c] = Real(2.2) * av_tanh(Real(0.5) * Real(g[p++]));
      for (int r = 1; r < H_DIM; r++) {
        U_h[r][0] = Real(2) * av_tanh(Real(0.5) * Real(g[p++]));
        U_h[r][1] = av_tanh(Real(g[p++]));
      }
      // 89..91: timescales alpha_h[1..3]; 92..93: biological ON-cell phasic adaptation drive into h[0..1]
      alpha_h[1] = Real(0.04) + Real(0.86) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[89])));
      alpha_h[2] = Real(0.03) + Real(0.72) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[90])));
      alpha_h[3] = Real(0.02) + Real(0.55) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[91])));
      U_phasic[0] = Real(3.0) * av_tanh(Real(0.5) * Real(g[92]));
      U_phasic[1] = Real(3.0) * av_tanh(Real(0.5) * Real(g[93]));
    }

    if (use_dorsal) {
      // For Arm C (compact 73f), dorsal genes sit at 67..72; for Arm D (100f), they sit at 94..99
      int base_d = (arm == 2) ? 67 : 94;
      dorsal_lr    = Real(0.04) + Real(0.42) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[base_d + 0])));
      dorsal_decay = Real(0.00005) + Real(0.0030) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[base_d + 1])));
      dorsal_gain  = Real(0.15) + Real(1.35) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[base_d + 2])));
      dorsal_fb    = Real(0.00) + Real(1.10) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[base_d + 3])));
      consol_lr    = Real(0.01) + Real(0.28) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[base_d + 4])));
      onset_weight = Real(0.50) + Real(2.00) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[base_d + 5])));
    } else {
      dorsal_lr = dorsal_decay = dorsal_gain = dorsal_fb = consol_lr = Real(0);
      onset_weight = Real(1);
    }

    leak    = Real(0.00001) + Real(0.00044) * av_gate(b[28] - Real(0.6));
    fast    = Real(0.01)    + Real(0.28)    * av_gate(b[29]);
    slow    = Real(0.0004)  + Real(0.022)   * av_gate(b[30]);
    bal     = Real(0.015)   + Real(1.8)     * av_gate(b[31] - Real(0.85));
    trace   = Real(0.30)    + Real(0.66)    * av_gate(Real(0.40) + b[34]);
    rate    = Real(0.01)    + Real(0.17)    * av_gate(b[44] - Real(0.45));
    rho     = Real(0.92)    * av_gate(Real(0.40) + b[45]);
    white   = av_sqrt(Real(1) - rho * rho);
    initial = Real(0.45)    + Real(3.55)    * av_gate(b[46] - Real(0.35));
    pull    = Real(0.014)   * av_gate(b[47] - Real(0.55));
    sharpen = Real(0.005)   + Real(0.095)   * av_gate(b[48]);
    base    = Real(0.004)   + Real(0.09)    * av_gate(b[58] - Real(0.45));
  }

  AV8_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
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
    dw  = tau * (ctx * Real(0.038) * r16 - leak * w);
    ds1 = tau * fast * (r20 - s1);
    ds2 = tau * slow * (r24 - s2);
  }
};

// Exact Parseval 24-band Mel Analytical Klatt Vocal Tract Twin (matches real 16 kHz KlattVocalTract10 to cos=0.9524!)
struct Klatt10World {
  Real Q[N_VOC][N_VOC];
  Real fc[B_AUD], bw_scale[B_AUD], g_spec[B_AUD], rad[B_AUD];
  Real cw[B_AUD], sw[B_AUD], c2w[B_AUD], s2w[B_AUD];
  Real h_nas[B_AUD], h_vb[B_AUD];
  Real m_pos[N_VOC];
  Real prev_closure;
  Real env[B_AUD];

  AV8_HD inline Real res_mag_band(int b, Real a, Real br, Real cr) const {
    Real re = Real(1) - br * cw[b] - cr * c2w[b];
    Real im = br * sw[b] + cr * s2w[b];
    return a / av_sqrt(re * re + im * im + Real(1e-12));
  }

  AV8_HD inline void res_coeffs(Real freq_hz, Real bw_hz, Real &a, Real &br, Real &cr) const {
    const Real pi = Real(3.14159265358979323846);
    Real r = av_exp(-pi * bw_hz / Real(16000));
    cr = -(r * r);
    br = Real(2) * r * std::cos(Real(2) * pi * freq_hz / Real(16000));
    a  = Real(1) - br - cr;
  }

  AV8_HD AV8_NOINLINE void init(uint64_t throat_seed, bool identity = false) {
    // 1. Precompute 24 Mel bands (100 Hz .. 7,200 Hz)
    Real m_lo = Real(2595) * std::log10(Real(1) + Real(100) / Real(700));
    Real m_hi = Real(2595) * std::log10(Real(1) + Real(7200) / Real(700));
    Real edges[B_AUD + 1];
    for (int i = 0; i <= B_AUD; i++) {
      Real m = m_lo + (m_hi - m_lo) * (Real(i) / Real(B_AUD));
      edges[i] = Real(700) * (std::pow(Real(10), m / Real(2595)) - Real(1));
    }
    const Real pi = Real(3.14159265358979323846);
    for (int b = 0; b < B_AUD; b++) {
      fc[b] = av_sqrt(edges[b] * edges[b + 1]);
      Real bw = edges[b + 1] - edges[b];
      if (bw < Real(60)) bw = Real(60);
      bw_scale[b] = av_sqrt(bw / Real(8000));
      g_spec[b] = (Real(1) / av_sqrt(Real(1) + (fc[b] / Real(580)) * (fc[b] / Real(580)))) *
                  av_sqrt(bw / Real(240));
      Real w = Real(2) * pi * fc[b] / Real(16000);
      cw[b] = std::cos(w);
      sw[b] = std::sin(w);
      c2w[b] = std::cos(Real(2) * w);
      s2w[b] = std::sin(Real(2) * w);
      Real r_re = Real(1) - Real(0.62) * cw[b];
      Real r_im = Real(0.62) * sw[b];
      rad[b] = av_sqrt(r_re * r_re + r_im * r_im);
    }
    Real an, bn, cn, avb, bvb, cvb;
    res_coeffs(Real(275), Real(90), an, bn, cn);
    res_coeffs(Real(220), Real(90), avb, bvb, cvb);
    for (int b = 0; b < B_AUD; b++) {
      h_nas[b] = res_mag_band(b, an, bn, cn);
      h_vb[b]  = res_mag_band(b, avb, bvb, cvb);
    }

    // 2. Random 10x10 orthogonal throat matrix Q_throat (Gram-Schmidt) or Identity
    if (identity) {
      for (int i = 0; i < N_VOC; i++)
        for (int j = 0; j < N_VOC; j++) Q[i][j] = (i == j) ? Real(1) : Real(0);
    } else {
      Rng rng(throat_seed);
      for (int i = 0; i < N_VOC; i++)
        for (int j = 0; j < N_VOC; j++) Q[i][j] = rng.normal();
      for (int j = 0; j < N_VOC; j++) {
        for (int k = 0; k < j; k++) {
          Real dot = Real(0);
          for (int i = 0; i < N_VOC; i++) dot += Q[i][j] * Q[i][k];
          for (int i = 0; i < N_VOC; i++) Q[i][j] -= dot * Q[i][k];
        }
        Real nrm = Real(0);
        for (int i = 0; i < N_VOC; i++) nrm += Q[i][j] * Q[i][j];
        nrm = av_sqrt(nrm + Real(1e-12));
        for (int i = 0; i < N_VOC; i++) Q[i][j] /= nrm;
      }
    }
    reset();
  }

  AV8_HD inline void reset() {
    for (int i = 0; i < N_VOC; i++) m_pos[i] = Real(0);
    prev_closure = Real(0);
    for (int b = 0; b < B_AUD; b++) env[b] = Real(0);
  }

  AV8_HD AV8_NOINLINE Real step(const Real u_cmd[N_VOC], Real aud_out[B_AUD]) {
    Real m_sq = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      Real uc = av_clamp(u_cmd[i], Real(-1), Real(1));
      m_pos[i] = Real(0.35) * m_pos[i] + Real(0.65) * uc;
      m_sq += m_pos[i] * m_pos[i];
    }
    Real m_rms = av_sqrt(m_sq / Real(N_VOC));
    Real effort = av_sig2(Real(6) * (m_rms - Real(0.14)));
    Real y[N_VOC];
    for (int r = 0; r < N_VOC; r++) {
      Real s = Real(0);
      for (int c = 0; c < N_VOC; c++) s += Q[r][c] * m_pos[c];
      y[r] = s;
    }
    Real voicing = av_sig2(y[0] - Real(0.05));
    Real f0      = Real(130) + Real(130) * av_sig2(y[1]);
    Real f1      = Real(260) + Real(640) * av_sig2(y[2]);
    Real f2      = Real(800) + Real(1850) * av_sig2(y[3]);
    Real f3      = Real(2100) + Real(1100) * av_sig2(y[4]);
    Real closure = av_sig2(y[5] - Real(0.10));
    Real nasal   = av_sig2(y[6] - Real(0.10));
    Real asp     = av_sig2(y[7] - Real(0.15));
    Real fric    = av_sig2(y[8] - Real(0.15));
    Real f_fric  = Real(2200) + Real(4200) * av_sig2(y[9]);

    Real oral_open = Real(1) - Real(0.95) * closure;
    if (oral_open < Real(0)) oral_open = Real(0);
    Real release_pop = prev_closure - closure;
    release_pop = release_pop > Real(0) ? release_pop * Real(2.5) : Real(0);
    prev_closure = closure;

    Real total_drive = effort * (voicing * (oral_open + Real(0.8) * nasal + Real(0.15)) + asp + fric + release_pop);
    if (total_drive < Real(0.04) || m_rms < Real(0.08)) {
      for (int b = 0; b < B_AUD; b++) {
        env[b] *= Real(0.20);
        aud_out[b] = env[b];
      }
      return Real(0);
    }

    Real a1, b1, c1, a2, b2, c2, a3, b3, c3, af, bf, cf;
    res_coeffs(f1, Real(80), a1, b1, c1);
    res_coeffs(f2, Real(115), a2, b2, c2);
    res_coeffs(f3, Real(180), a3, b3, c3);
    res_coeffs(f_fric, Real(700), af, bf, cf);

    Real breath_w = Real(0.25) * oral_open * (Real(0.72) * asp + Real(0.65) * release_pop);
    Real fric_w   = Real(0.44) * (Real(0.95) * fric + Real(0.55) * asp + Real(0.55) * release_pop);
    Real vb_w     = Real(0.08) * closure * (Real(1) - nasal);
    Real amp_sq   = Real(0);

    for (int b = 0; b < B_AUD; b++) {
      Real r0 = Real(0.85) * f0 / fc[b];
      Real r2 = r0 * r0;
      Real f0_gate = Real(1) / av_sqrt(Real(1) + r2 * r2);
      Real g_mag = voicing * Real(0.34) * g_spec[b] * f0_gate;

      Real h1 = res_mag_band(b, a1, b1, c1);
      Real h2 = res_mag_band(b, a2, b2, c2);
      Real h3 = res_mag_band(b, a3, b3, c3);
      Real h_oral = h1 * h2 * h3 * rad[b];

      Real oral_v = Real(0.25) * oral_open * g_mag * h_oral;
      Real oral_b = breath_w * bw_scale[b] * h_oral;
      Real nas_m  = Real(0.32) * nasal * g_mag * h_nas[b];
      Real vb_m   = vb_w * g_mag * h_vb[b];
      Real fr_m   = fric_w * bw_scale[b] * res_mag_band(b, af, bf, cf);

      Real rms = effort * av_sqrt(oral_v*oral_v + oral_b*oral_b + nas_m*nas_m + fr_m*fr_m + vb_m*vb_m + Real(1e-12));
      rms = Real(0.85) * av_tanh(rms * Real(1.15));
      amp_sq += rms * rms;
      Real val = av_log1p(Real(18) * rms) / Real(2.4);
      env[b] = Real(0.20) * env[b] + Real(0.80) * val;
      aud_out[b] = env[b];
    }
    return av_sqrt(amp_sq / Real(B_AUD));
  }
};

// Canonical 10 human CV syllables (6 Core + 4 Unseen Zero-Shot CV!)
// Core 0..5: 0=ma, 1=pa, 2=sa, 3=shi, 4=di, 5=gu
// Unseen 6..9: 6=mi, 7=ba, 8=su, 9=ta
AV8_HD AV8_NOINLINE void build_syllable_traj(int syl_id, Real pitch_shift, Real traj[T_SYL][N_VOC]) {
  // Consonant IDs: 0=m, 1=p, 2=s, 3=sh, 4=d, 5=g, 6=b, 7=t
  // Vowel IDs:     0=a, 1=i, 2=u
  const int c_map[10] = {0, 1, 2, 3, 4, 5, 0, 6, 2, 7};
  const int v_map[10] = {0, 0, 0, 1, 1, 2, 1, 0, 2, 0};
  const Real c_tbl[8][9] = {
    // voice, f1c,  f2c,   cl,   nas,   asp,  fric,  ffr, vot
    { 0.85, -0.60, -0.60, 0.95,  0.98, -0.95, -0.95, -0.50, 0}, // 0: m
    {-0.95, -0.70, -0.65, 0.95, -0.95,  0.95, -0.85, -0.15, 3}, // 1: p
    {-0.95, -0.40,  0.40,-0.20, -0.95, -0.40,  0.98,  0.92, 0}, // 2: s
    {-0.95, -0.35,  0.25,-0.20, -0.95, -0.30,  0.98, -0.35, 0}, // 3: sh
    { 0.70, -0.55,  0.40, 0.95, -0.95, -0.90, -0.95,  0.35, 0}, // 4: d
    { 0.70, -0.50, -0.35, 0.95, -0.95, -0.85, -0.95, -0.60, 0}, // 5: g
    { 0.70, -0.70, -0.65, 0.95, -0.95, -0.95, -0.95, -0.50, 0}, // 6: b
    {-0.95, -0.55,  0.40, 0.95, -0.95,  0.95, -0.45,  0.60, 3}, // 7: t
  };
  const Real v_tbl[3][5] = {
    {0.80,  0.00,  0.85, -0.30,  0.10}, // 0: a
    {0.80,  0.25, -0.80,  0.90,  0.65}, // 1: i
    {0.80, -0.20, -0.75, -0.85, -0.40}, // 2: u
  };
  int cid = c_map[syl_id % 10];
  int vid = v_map[syl_id % 10];
  Real vc = c_tbl[cid][0], f1c = c_tbl[cid][1], f2c = c_tbl[cid][2], cl = c_tbl[cid][3];
  Real nas = c_tbl[cid][4], asp = c_tbl[cid][5], fric = c_tbl[cid][6], ffr = c_tbl[cid][7];
  int vot = int(c_tbl[cid][8]);
  Real vv = v_tbl[vid][0], pv = v_tbl[vid][1], f1v = v_tbl[vid][2], f2v = v_tbl[vid][3], f3v = v_tbl[vid][4];

  int c_end = 6;
  int rel_end = c_end + (vot > 2 ? vot : 2);
  for (int t = 0; t < T_SYL; t++) {
    if (t < c_end) {
      traj[t][0] = vc; traj[t][1] = pv + pitch_shift; traj[t][2] = f1c; traj[t][3] = f2c;
      traj[t][4] = f3v; traj[t][5] = cl; traj[t][6] = nas;
      traj[t][7] = (vot > 0) ? Real(-0.95) : asp; traj[t][8] = fric; traj[t][9] = ffr;
    } else if (t < rel_end) {
      Real w = Real(t - c_end + 1) / Real(rel_end - c_end + 1);
      Real v_now = (vot > 0 && t < c_end + vot) ? Real(-0.90) : ((Real(1) - w) * vc + w * vv);
      Real a_now = (vot > 0 && t < c_end + vot) ? asp : Real(-0.95);
      traj[t][0] = v_now; traj[t][1] = pv + pitch_shift;
      traj[t][2] = (Real(1) - w) * f1c + w * f1v;
      traj[t][3] = (Real(1) - w) * f2c + w * f2v;
      traj[t][4] = f3v; traj[t][5] = Real(-0.95);
      traj[t][6] = (Real(1) - w) * nas + w * Real(-0.95);
      traj[t][7] = a_now;
      traj[t][8] = (Real(1) - w) * fric + w * Real(-0.95);
      traj[t][9] = ffr;
    } else if (t < T_SYL - 2) {
      Real drop = Real(0.12) * Real(t - rel_end) / Real(T_SYL - rel_end - 2);
      traj[t][0] = vv; traj[t][1] = pv + pitch_shift - drop;
      traj[t][2] = f1v; traj[t][3] = f2v; traj[t][4] = f3v;
      traj[t][5] = Real(-0.95); traj[t][6] = Real(-0.95); traj[t][7] = Real(-0.95);
      traj[t][8] = Real(-0.95); traj[t][9] = ffr;
    } else {
      traj[t][0] = Real(-0.95); traj[t][1] = pv; traj[t][2] = f1v; traj[t][3] = f2v;
      traj[t][4] = f3v; traj[t][5] = Real(-0.95); traj[t][6] = Real(-0.95);
      traj[t][7] = Real(-0.95); traj[t][8] = Real(-0.95); traj[t][9] = ffr;
    }
  }
}

AV8_HD inline Real transduce_vis(Real raw) {
  return Real(1.6) * av_symlog(Real(3.0) * raw);
}

AV8_HD inline Real cos_seq(const Real a[T_SYL][B_AUD], const Real b[T_SYL][B_AUD], int t0, int t1) {
  Real d = Real(0), na = Real(0), nb = Real(0);
  for (int t = t0; t < t1; t++) {
    for (int j = 0; j < B_AUD; j++) {
      d  += a[t][j] * b[t][j];
      na += a[t][j] * a[t][j];
      nb += b[t][j] * b[t][j];
    }
  }
  if (na < Real(1e-6) || nb < Real(1e-6)) return Real(0);
  return d / av_sqrt(na * nb);
}

AV8_HD inline Real l2_aud24(const Real a[B_AUD], const Real b[B_AUD]) {
  Real s = Real(0);
  for (int j = 0; j < B_AUD; j++) { Real e = a[j] - b[j]; s += e * e; }
  return av_sqrt(s / Real(B_AUD));
}

struct Syn { Real w, s1, s2, e, lag; };

struct VocalChannel {
  Syn syn[DYN_MAX];
  Real dend[D_FEAT]; // Local 100% channel-permutation-invariant dorsal mirror weights [24 aud + 24 daud + 1 bias]
  Real m_pos, prev_u, power, cross, r, color;
};

struct AV8Brain {
  Gene g;
  int cap, active, cooldown;
  Real center[K_MAX][V_DIM];
  Real beta[K_MAX];
  Real value[K_MAX], rho_col[K_MAX], myelin[K_MAX], adapt_a[K_MAX];
  Real h[K_MAX][H_DIM];
  Real prev_aud_self[B_AUD], prev_aud_echo[B_AUD];
  Real baseline, smooth, Vprev, delta, E_err, mod;
  Real total_act, weighted_mastery, g_fam_last;
  Real atp_total;
  VocalChannel ch[N_VOC];

  AV8_HD void init(const float *dna, int arm_id, int capacity = 24) {
    g.load(dna, arm_id);
    cap = capacity > K_MAX ? K_MAX : capacity;
    active = 0; cooldown = 0;
    baseline = smooth = Vprev = delta = E_err = mod = Real(0);
    total_act = weighted_mastery = g_fam_last = atp_total = Real(0);
    for (int b = 0; b < B_AUD; b++) prev_aud_self[b] = prev_aud_echo[b] = Real(0);
    for (int k = 0; k < cap; k++) {
      for (int j = 0; j < V_DIM; j++) center[k][j] = Real(0);
      beta[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = adapt_a[k] = Real(0);
      for (int d = 0; d < H_DIM; d++) h[k][d] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) {
      ch[i].m_pos = ch[i].prev_u = ch[i].r = ch[i].color = Real(0);
      ch[i].power = ch[i].cross = Real(0.0004);
      for (int j = 0; j < H_DIM * cap; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      for (int j = 0; j < D_FEAT; j++) ch[i].dend[j] = Real(0);
    }
  }

  // Triggered strictly by visual/auditory cue onset (resets local E/I phase cleanly for a new syllable!)
  AV8_HD inline void onset_reset() {
    for (int k = 0; k < active; k++) {
      adapt_a[k] = Real(0);
      for (int d = 0; d < H_DIM; d++) h[k][d] = Real(0);
    }
    for (int b = 0; b < B_AUD; b++) prev_aud_self[b] = prev_aud_echo[b] = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      ch[i].prev_u = Real(0);
      for (int j = 0; j < H_DIM * active; j++) { ch[i].syn[j].e = Real(0); ch[i].syn[j].lag = Real(0); }
    }
    Vprev = Real(0);
  }

  // 100% local, zero-backprop, 100% channel-permutation-invariant dorsal NLMS update
  AV8_HD AV8_NOINLINE void update_dorsal(const Real aud_now[B_AUD], const Real prev_a[B_AUD],
                                         const Real m_pos_now[N_VOC], Real amp) {
    if (!g.use_dorsal || amp < Real(0.008)) return;
    Real feat[D_FEAT];
    Real n2 = Real(0.35);
    for (int b = 0; b < B_AUD; b++) {
      feat[b] = aud_now[b];
      feat[B_AUD + b] = aud_now[b] - prev_a[b];
      n2 += feat[b] * feat[b] + feat[B_AUD + b] * feat[B_AUD + b];
    }
    feat[2 * B_AUD] = Real(1);
    n2 += Real(1);
    Real step = g.dorsal_lr / n2;
    Real dec = Real(1) - g.dorsal_decay;
    for (int i = 0; i < N_VOC; i++) {
      Real u_hat = Real(0);
      for (int j = 0; j < D_FEAT; j++) u_hat += ch[i].dend[j] * feat[j];
      Real err = m_pos_now[i] - u_hat;
      for (int j = 0; j < D_FEAT; j++) {
        ch[i].dend[j] = av_clamp(ch[i].dend[j] * dec + step * err * feat[j], Real(-8), Real(8));
      }
    }
  }

  AV8_HD AV8_NOINLINE void eval_dorsal(const Real target_a[B_AUD], const Real prev_t[B_AUD],
                                       Real u_dorsal[N_VOC]) const {
    if (!g.use_dorsal) {
      for (int i = 0; i < N_VOC; i++) u_dorsal[i] = Real(0);
      return;
    }
    Real feat[D_FEAT];
    for (int b = 0; b < B_AUD; b++) {
      feat[b] = target_a[b];
      feat[B_AUD + b] = target_a[b] - prev_t[b];
    }
    feat[2 * B_AUD] = Real(1);
    for (int i = 0; i < N_VOC; i++) {
      Real s = Real(0);
      for (int j = 0; j < D_FEAT; j++) s += ch[i].dend[j] * feat[j];
      u_dorsal[i] = av_clamp(s, Real(-1.5), Real(1.5));
    }
  }

  // Single 20 ms sensory-motor tick:
  //   mode: 0 = speak from visual cue ONLY (has_echo=false, zero audio prompt!)
  //         1 = imitate with live caregiver echo_t (has_echo=true, visual + audio learning!)
  //         2 = zero-shot echo ONLY (no visual cue, pure auditory echo via dorsal stream!)
  AV8_HD AV8_NOINLINE void tick(const Real vis_raw[V_DIM], const Real aud_self[B_AUD],
                                const Real echo_t[B_AUD], bool has_vis, bool has_echo,
                                bool learn, bool is_onset_phase, Rng &rng,
                                Real u_out[N_VOC], Real m_pos_now[N_VOC]) {
    Real f[V_DIM];
    for (int j = 0; j < V_DIM; j++) f[j] = has_vis ? transduce_vis(vis_raw[j]) : Real(0);

    // 1. Visual Microcolumn RBF Competition (Zero Softmax!) + Adaptive Growth
    Real act[K_MAX];
    Real sum_act = Real(0), max_act = Real(0);
    int best_k = -1;
    if (has_vis) {
      for (int k = 0; k < active; k++) {
        Real d2 = Real(0);
        for (int j = 0; j < V_DIM; j++) { Real df = f[j] - center[k][j]; d2 += df * df; }
        Real a = av_exp(-beta[k] * d2);
        act[k] = a; sum_act += a;
        if (a > max_act) { max_act = a; best_k = k; }
      }
      if (cooldown > 0) cooldown--;
      if (learn && has_echo && active < cap && cooldown == 0 && (active == 0 || max_act < g.theta_grow)) {
        int nk = active++;
        for (int j = 0; j < V_DIM; j++) center[nk][j] = f[j];
        beta[nk] = g.initial;
        value[nk] = rho_col[nk] = myelin[nk] = adapt_a[nk] = Real(0);
        for (int d = 0; d < H_DIM; d++) h[nk][d] = Real(0);
        for (int i = 0; i < N_VOC; i++)
          for (int d = 0; d < H_DIM; d++)
            ch[i].syn[nk * H_DIM + d] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
        act[nk] = Real(1); sum_act += Real(1);
        max_act = Real(1); best_k = nk;
        cooldown = 16;
      }
    } else {
      for (int k = 0; k < active; k++) act[k] = Real(0);
    }

    total_act = sum_act;
    Real denom = sum_act + Real(1e-6);
    Real V_now = Real(0), w_mastery = Real(0);
    for (int k = 0; k < active; k++) {
      Real wk = act[k] / denom;
      V_now += wk * value[k];
      w_mastery += wk * rho_col[k];
    }
    weighted_mastery = w_mastery;
    Real g_fam = av_gate(Real(8) * (max_act - Real(0.28)));
    g_fam_last = g_fam;

    // 2. Acoustic error & scalar TD neuromodulation (when echo is present)
    Real aud_e = Real(0);
    for (int b = 0; b < B_AUD; b++) aud_e += aud_self[b];
    aud_e /= Real(B_AUD);

    Real r_imm = Real(0);
    if (has_echo) {
      Real err_now = l2_aud24(aud_self, echo_t);
      E_err = err_now;
      r_imm = Real(1.0) - Real(3.2) * err_now;
      if (is_onset_phase) r_imm *= g.onset_weight;
      delta = r_imm + g.gamma_V * V_now - Vprev;
      Vprev = V_now;
      smooth += Real(0.08) * (delta - smooth);
      mod = av_tanh(Real(2.5) * (delta - Real(0.25) * smooth));
    } else {
      E_err = Real(0);
      delta = Real(0);
      mod = Real(0);
    }

    // 3. Local 4-state Multi-Timescale Articulatory Oscillator Dynamics (Clock-Free!)
    int n_st = g.use_osc ? H_DIM : 1;
    for (int k = 0; k < active; k++) {
      Real ak = act[k];
      if (ak < Real(1e-4)) {
        for (int d = 0; d < H_DIM; d++) h[k][d] *= Real(0.85);
        continue;
      }
      if (!g.use_osc) {
        // Static 1-state column (Arms A & C): cannot unfold dynamic CV consonant->vowel trajectories!
        Real inp = g.U_h[0][0] * ak + g.U_h[0][1] * aud_e;
        h[k][0] = (Real(1) - g.alpha_h[0]) * h[k][0] + g.alpha_h[0] * av_tanh(inp);
        h[k][1] = h[k][2] = h[k][3] = Real(0);
      } else {
        // 4-state coupled E/I articulatory microcircuit + biological ON-cell phasic adaptation (Arms B & D):
        Real phasic = ak - adapt_a[k];
        if (phasic < Real(0)) phasic = Real(0);
        adapt_a[k] += Real(0.14) * (ak - adapt_a[k]);
        Real prev_h[H_DIM];
        for (int d = 0; d < H_DIM; d++) prev_h[d] = h[k][d];
        for (int r = 0; r < H_DIM; r++) {
          Real s = g.U_h[r][0] * ak + g.U_h[r][1] * aud_e;
          if (r < 2) s += g.U_phasic[r] * phasic;
          for (int c = 0; c < H_DIM; c++) s += g.W_h[r][c] * prev_h[c];
          h[k][r] = (Real(1) - g.alpha_h[r]) * prev_h[r] + g.alpha_h[r] * av_tanh(s);
        }
      }
    }

    // 4. Dorsal Auditory-Motor Mirror Stream Drive (Arms C & D only, 100% perm-invariant!)
    Real u_dorsal[N_VOC], u_fb[N_VOC];
    if (g.use_dorsal && has_echo) {
      eval_dorsal(echo_t, prev_aud_echo, u_dorsal);
      // Local feedback error in auditory space mapped back through the same muscle-local dendrite
      Real err_a[B_AUD];
      for (int b = 0; b < B_AUD; b++) {
        err_a[b] = echo_t[b] - aud_self[b];
      }
      for (int i = 0; i < N_VOC; i++) {
        Real s = Real(0);
        for (int b = 0; b < B_AUD; b++) s += ch[i].dend[b] * err_a[b];
        u_fb[i] = av_clamp(s, Real(-1), Real(1));
      }
    } else {
      for (int i = 0; i < N_VOC; i++) { u_dorsal[i] = Real(0); u_fb[i] = Real(0); }
    }

    // 5. Motor Output Assembly (100% Symmetric Across All 10 Vocal Muscles!)
    Real u_col[N_VOC];
    Real eps_exp = learn ? (g.eps0 * (Real(0.08) + Real(0.92) * (Real(1) - w_mastery))) : Real(0);
    for (int i = 0; i < N_VOC; i++) {
      Real raw_c = Real(0);
      if (has_vis) {
        for (int k = 0; k < active; k++) {
          if (act[k] < Real(1e-4)) continue;
          Real ck = Real(0);
          for (int d = 0; d < n_st; d++) ck += ch[i].syn[k * H_DIM + d].w * h[k][d];
          raw_c += act[k] * ck;
        }
      }
      u_col[i] = g.col_gain * raw_c;

      // Combine column motor memory + dorsal mirror drive (when audio echo is present) + exploration
      Real xi = Real(0);
      if (learn && has_echo) {
        ch[i].color = g.rho * ch[i].color + g.white * rng.normal();
        xi = eps_exp * ch[i].color;
      }

      Real cmd = Real(0);
      if (!has_vis && has_echo) {
        // Pure auditory echo mode (Zero-Shot Unseen CV!)
        cmd = g.dorsal_gain * u_dorsal[i] + g.dorsal_fb * u_fb[i];
      } else if (has_vis && has_echo) {
        // Imitation learning: smooth blend of emerging column memory + dorsal mirror guidance + babble
        Real mix_d = g.use_dorsal ? (Real(1) - Real(0.55) * w_mastery) : Real(0);
        cmd = u_col[i] + mix_d * (g.dorsal_gain * u_dorsal[i] + g.dorsal_fb * u_fb[i]) + xi;
      } else if (has_vis && !has_echo) {
        // Pure visual recall mode (ZERO audio prompt!):
        // Gated by g_fam so UNHEARD OOD visual cues relax to u = 0 (orthogonal-invariant resting silence!)
        cmd = g_fam * u_col[i];
      } else {
        cmd = Real(0);
      }
      Real u_val = av_tanh(cmd);
      u_out[i] = u_val;
      ch[i].prev_u = u_val;
      atp_total += Real(0.001) * u_val * u_val;

      // Update channel eligibility + local 3-factor + mirror-consolidation plasticity
      if (learn && has_echo && has_vis) {
        Real u_target_local = g.use_dorsal ? av_clamp(g.dorsal_gain * u_dorsal[i] + g.dorsal_fb * u_fb[i], Real(-1.4), Real(1.4)) : Real(0);
        Real consol_err = u_target_local - u_col[i];
        Real onset_boost = is_onset_phase ? g.onset_weight : Real(1);
        for (int k = 0; k < active; k++) {
          Real ak = act[k];
          if (ak < Real(1e-3)) continue;
          Real prot = Real(1) - Real(0.85) * myelin[k];
          Real eff_tau = ak * prot;
          for (int d = 0; d < n_st; d++) {
            Syn &sy = ch[i].syn[k * H_DIM + d];
            Real pre = h[k][d];
            sy.e = g.trace * sy.e + pre * xi;
            Real dw, ds1, ds2;
            g.change(sy.w, sy.s1, sy.s2, mod * sy.e, Real(1), eff_tau, dw, ds1, ds2);
            // Local mirror-to-Broca consolidation (strictly local to muscle i & column k, zero backprop!)
            Real dw_cons = g.use_dorsal ? (eff_tau * g.consol_lr * onset_boost * consol_err * pre) : Real(0);
            sy.w  = av_clamp(sy.w + dw + dw_cons, Real(-6), Real(6));
            sy.s1 = av_clamp(sy.s1 + ds1, Real(-6), Real(6));
            sy.s2 = av_clamp(sy.s2 + ds2, Real(-6), Real(6));
          }
        }
      }
    }

    // 6. Update column value, mastery rho_col, myelin, and prototype centering
    if (learn && has_echo && has_vis && best_k >= 0) {
      for (int k = 0; k < active; k++) {
        Real wk = act[k] / denom;
        if (wk < Real(1e-3)) continue;
        value[k] += g.lr_V * wk * delta;
        Real match_inst = av_clamp(Real(1) - Real(2.5) * E_err, Real(0), Real(1));
        rho_col[k] += Real(0.03) * wk * (match_inst - rho_col[k]);
        if (rho_col[k] > g.myelin_thresh) {
          myelin[k] = av_clamp(myelin[k] + g.myelin_rate * wk * (rho_col[k] - g.myelin_thresh), Real(0), Real(1));
        }
        Real prot = Real(1) - Real(0.9) * myelin[k];
        for (int j = 0; j < V_DIM; j++) {
          center[k][j] += g.pull * prot * wk * (f[j] - center[k][j]);
        }
        beta[k] = av_clamp(beta[k] + g.sharpen * prot * wk * (Real(0.5) - E_err), Real(0.35), Real(8.0));
      }
    }

    // Update dorsal mirror stream subtly during live speaking too (keeps tracking body!)
    if (learn && g.use_dorsal) {
      update_dorsal(aud_self, prev_aud_self, m_pos_now, aud_e);
    }
    for (int b = 0; b < B_AUD; b++) {
      prev_aud_self[b] = aud_self[b];
      if (has_echo) prev_aud_echo[b] = echo_t[b];
    }
  }
};

struct AV8EvalBuf {
  Klatt10World caregiver;
  Klatt10World baby_tract;
  AV8Brain brain;
  Real vis_cues[12][V_DIM];         // 6 core + 4 unseen + 2 OOD
  Real ref_specs[10][T_SYL][B_AUD]; // Caregiver 24x24 spectrograms for all 10 CV syllables
  Real spoken_specs[6][T_SYL][B_AUD];
};

struct AV8Metrics {
  Real fitness;
  Real skill_raw;
  Real vis_total_cos;
  Real vis_onset_cos;
  Real vis_vowel_cos;
  Real vis_id_acc;
  Real onset_id_acc;
  Real word2_cos;
  Real unseen_echo_cos;
  Real unseen_onset_cos;
  Real ood_amp;
  Real ood_silence;
  Real mean_atp;
  Real active_cols;
  uint64_t trace_hash;
};

AV8_HD inline void mix_hash_val(uint64_t &th, Real v) {
  int64_t q = int64_t(v * 100000.0);
  th ^= uint64_t(q);
  th *= 0x100000001b3ULL;
}

AV8_HD AV8_NOINLINE void evaluate_av8_buf(const float *dna, int arm_id, uint64_t seed,
                                          AV8EvalBuf &buf, AV8Metrics &out) {
  Rng rng(seed ^ 0xA880123456789ULL);
  buf.caregiver.init(0, true); // Canonical human caregiver vocal tract
  buf.baby_tract.init(seed ^ 0xB891772341ULL, false); // Random 10x10 orthogonal baby throat!
  buf.brain.init(dna, arm_id, 24);

  // 1. Build 12 well-separated continuous visual cues (6 core + 4 unseen + 2 OOD)
  for (int c = 0; c < 12; c++) {
    for (int j = 0; j < V_DIM; j++) buf.vis_cues[c][j] = Real(0);
    int b1 = c % V_DIM;
    int b2 = (c * 3 + 2) % V_DIM;
    if (b2 == b1) b2 = (b1 + 1) % V_DIM;
    buf.vis_cues[c][b1] = Real(0.85) + Real(0.15) * rng.uniform();
    buf.vis_cues[c][b2] = (c < 6 ? Real(0.60) : Real(-0.75)) + Real(0.10) * rng.uniform();
    // Ensure OOD cues (10, 11) live in an orthogonal quadrant
    if (c >= 10) {
      for (int j = 0; j < V_DIM; j++) buf.vis_cues[c][j] = Real(0);
      buf.vis_cues[c][(c - 10) * 4 + 0] = Real(-0.95);
      buf.vis_cues[c][(c - 10) * 4 + 3] = Real(-0.95);
    }
  }

  // 2. Synthesize canonical caregiver 24x24 Mel spectrograms for all 10 CV syllables
  Real traj[T_SYL][N_VOC];
  for (int s = 0; s < 10; s++) {
    build_syllable_traj(s, Real(0), traj);
    buf.caregiver.reset();
    for (int t = 0; t < T_SYL; t++) {
      buf.caregiver.step(traj[t], buf.ref_specs[s][t]);
    }
  }

  // 3. Stage 1 — Spontaneous Infant Self-Babbling (500 ticks = 10s, ZERO caregiver labels!)
  //    Purely isotropic random smooth muscle trajectories -> 100% perm-invariant!
  Real u_bab[N_VOC], target_bab[N_VOC], aud_now[B_AUD], prev_aud[B_AUD];
  for (int i = 0; i < N_VOC; i++) u_bab[i] = target_bab[i] = Real(0);
  for (int b = 0; b < B_AUD; b++) aud_now[b] = prev_aud[b] = Real(0);
  buf.baby_tract.reset();
  for (int t = 0; t < 500; t++) {
    if (t % 6 == 0) {
      for (int i = 0; i < N_VOC; i++) target_bab[i] = av_clamp(buf.brain.g.babble_amp * rng.normal(), Real(-1), Real(1));
    }
    for (int i = 0; i < N_VOC; i++) u_bab[i] = Real(0.55) * u_bab[i] + Real(0.45) * target_bab[i];
    Real amp = buf.baby_tract.step(u_bab, aud_now);
    buf.brain.update_dorsal(aud_now, prev_aud, buf.baby_tract.m_pos, amp);
    for (int b = 0; b < B_AUD; b++) prev_aud[b] = aud_now[b];
  }

  // 4. Stage 2 — Interactive Caregiver Imitation Learning (12 epochs x 6 core syllables)
  Real u_cmd[N_VOC];
  for (int ep = 0; ep < 12; ep++) {
    for (int s = 0; s < 6; s++) {
      int idx = (s + ep) % 6;
      buf.baby_tract.reset();
      buf.brain.onset_reset();
      for (int b = 0; b < B_AUD; b++) aud_now[b] = Real(0);
      for (int t = 0; t < T_SYL; t++) {
        bool is_onset = (t < 9);
        buf.brain.tick(buf.vis_cues[idx], aud_now, buf.ref_specs[idx][t],
                       true, true, true, is_onset, rng, u_cmd, buf.baby_tract.m_pos);
        buf.baby_tract.step(u_cmd, aud_now);
      }
    }
  }

  // 5. Stage 3 — Blind Evaluation (ZERO learning!)
  uint64_t th = 0xcbf29ce484222325ULL;

  // 5A. Pure Visual-Cued Syllable Articulation (ZERO audio prompt!)
  Real sum_tot = Real(0), sum_on = Real(0), sum_vw = Real(0);
  Real zero_aud[B_AUD];
  for (int b = 0; b < B_AUD; b++) zero_aud[b] = Real(0);

  for (int s = 0; s < 6; s++) {
    buf.baby_tract.reset();
    buf.brain.onset_reset();
    for (int b = 0; b < B_AUD; b++) aud_now[b] = Real(0);
    for (int t = 0; t < T_SYL; t++) {
      buf.brain.tick(buf.vis_cues[s], aud_now, zero_aud,
                     true, false, false, (t < 9), rng, u_cmd, buf.baby_tract.m_pos);
      buf.baby_tract.step(u_cmd, aud_now);
      for (int b = 0; b < B_AUD; b++) buf.spoken_specs[s][t][b] = aud_now[b];
    }
    Real ct = cos_seq(buf.spoken_specs[s], buf.ref_specs[s], 0, T_SYL - 2);
    Real co = cos_seq(buf.spoken_specs[s], buf.ref_specs[s], 0, 9);
    Real cv = cos_seq(buf.spoken_specs[s], buf.ref_specs[s], 10, T_SYL - 2);
    sum_tot += ct; sum_on += co; sum_vw += cv;
    mix_hash_val(th, ct); mix_hash_val(th, co); mix_hash_val(th, cv);
  }
  out.vis_total_cos = sum_tot / Real(6);
  out.vis_onset_cos = sum_on / Real(6);
  out.vis_vowel_cos = sum_vw / Real(6);

  // 6-way nearest-neighbor classification on FULL spectrogram & ONSET-ONLY [0..9]!
  Real id_full = Real(0), id_onset = Real(0);
  for (int s = 0; s < 6; s++) {
    int best_f = 0, best_o = 0;
    Real bf = Real(-1), bo = Real(-1);
    for (int cand = 0; cand < 6; cand++) {
      Real cf = cos_seq(buf.spoken_specs[s], buf.ref_specs[cand], 0, T_SYL - 2);
      Real co = cos_seq(buf.spoken_specs[s], buf.ref_specs[cand], 0, 9);
      if (cf > bf) { bf = cf; best_f = cand; }
      if (co > bo) { bo = co; best_o = cand; }
    }
    if (best_f == s) id_full += Real(1);
    if (best_o == s) id_onset += Real(1);
  }
  out.vis_id_acc   = id_full / Real(6);
  out.onset_id_acc = id_onset / Real(6);

  // 5B. 2-Syllable Reduplicated Human Words ("ma-ma", "pa-pa", "sa-sa", "di-di") from visual cues!
  const int w2_ids[4] = {0, 1, 2, 4};
  Real w2_sum = Real(0);
  Real sp_tmp[T_SYL][B_AUD];
  for (int wi = 0; wi < 4; wi++) {
    int s = w2_ids[wi];
    buf.baby_tract.reset();
    Real pair_cos = Real(0);
    for (int rep = 0; rep < 2; rep++) {
      buf.brain.onset_reset();
      for (int b = 0; b < B_AUD; b++) aud_now[b] = Real(0);
      for (int t = 0; t < T_SYL; t++) {
        buf.brain.tick(buf.vis_cues[s], aud_now, zero_aud,
                       true, false, false, (t < 9), rng, u_cmd, buf.baby_tract.m_pos);
        buf.baby_tract.step(u_cmd, aud_now);
        for (int b = 0; b < B_AUD; b++) sp_tmp[t][b] = aud_now[b];
      }
      pair_cos += cos_seq(sp_tmp, buf.ref_specs[s], 0, T_SYL - 2);
      // 2-tick brief inter-syllable resting pause (u = 0 -> orthogonal-invariant quiet!)
      Real quiet_u[N_VOC];
      for (int i = 0; i < N_VOC; i++) quiet_u[i] = Real(0);
      for (int p = 0; p < 2; p++) buf.baby_tract.step(quiet_u, aud_now);
    }
    w2_sum += Real(0.5) * pair_cos;
  }
  out.word2_cos = w2_sum / Real(4);

  // 5C. Zero-Shot Unseen Consonant x Vowel Echo (mi, ba, su, ta — NEVER practiced!)
  Real u_tot = Real(0), u_on = Real(0);
  Real zero_vis[V_DIM];
  for (int j = 0; j < V_DIM; j++) zero_vis[j] = Real(0);
  for (int s = 6; s < 10; s++) {
    buf.baby_tract.reset();
    buf.brain.onset_reset();
    for (int b = 0; b < B_AUD; b++) aud_now[b] = Real(0);
    for (int t = 0; t < T_SYL; t++) {
      buf.brain.tick(zero_vis, aud_now, buf.ref_specs[s][t],
                     false, true, false, (t < 9), rng, u_cmd, buf.baby_tract.m_pos);
      buf.baby_tract.step(u_cmd, aud_now);
      for (int b = 0; b < B_AUD; b++) sp_tmp[t][b] = aud_now[b];
    }
    u_tot += cos_seq(sp_tmp, buf.ref_specs[s], 0, T_SYL - 2);
    u_on  += cos_seq(sp_tmp, buf.ref_specs[s], 0, 9);
  }
  out.unseen_echo_cos  = u_tot / Real(4);
  out.unseen_onset_cos = u_on / Real(4);

  // 5D. Unheard OOD Visual Cue Honest Silence
  Real ood_max_amp = Real(0);
  for (int c = 10; c < 12; c++) {
    buf.baby_tract.reset();
    buf.brain.onset_reset();
    for (int b = 0; b < B_AUD; b++) aud_now[b] = Real(0);
    for (int t = 0; t < T_SYL; t++) {
      buf.brain.tick(buf.vis_cues[c], aud_now, zero_aud,
                     true, false, false, (t < 9), rng, u_cmd, buf.baby_tract.m_pos);
      Real amp = buf.baby_tract.step(u_cmd, aud_now);
      if (amp > ood_max_amp) ood_max_amp = amp;
    }
  }
  out.ood_amp = ood_max_amp;
  out.ood_silence = (ood_max_amp < Real(0.05)) ? Real(1) : Real(0);
  out.mean_atp = buf.brain.atp_total / Real(2000);
  out.active_cols = Real(buf.brain.active);

  // Multiplicative developmental fitness (rewards crisp onset + vowel + visual ID + unseen echo + honest silence!)
  Real dev_gate = av_clamp(out.vis_onset_cos, Real(0), Real(1)) *
                  av_clamp(out.vis_vowel_cos, Real(0), Real(1));
  Real sil_gate = Real(0.35) + Real(0.65) * av_clamp(Real(1) - Real(10) * out.ood_amp, Real(0), Real(1));
  out.skill_raw = Real(3.0) * out.vis_total_cos +
                  Real(3.5) * out.vis_onset_cos +
                  Real(2.5) * out.vis_vowel_cos +
                  Real(3.0) * out.vis_id_acc +
                  Real(3.5) * out.onset_id_acc +
                  Real(1.5) * out.word2_cos +
                  Real(2.5) * out.unseen_echo_cos +
                  Real(2.0) * out.unseen_onset_cos;
  out.fitness = out.skill_raw * (Real(0.25) + Real(0.75) * dev_gate) * sil_gate - Real(0.20) * out.mean_atp;
  mix_hash_val(th, out.fitness);
  out.trace_hash = th;
}

} // namespace av8
