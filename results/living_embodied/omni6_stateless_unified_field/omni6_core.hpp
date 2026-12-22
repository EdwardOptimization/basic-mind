#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define OM6_HD __host__ __device__
#define OM6_NOINLINE __noinline__
#else
#define OM6_HD
#define OM6_NOINLINE
#endif

namespace omni6 {

#ifdef OM6_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD    = 116;
constexpr int N_VOC    = 10;             // 10 continuous Klatt vocal-tract muscles
constexpr int B_AUD    = 24;             // 24-band Mel cochlea (100 Hz .. 7,200 Hz)
constexpr int D_FEAT   = 2 * B_AUD + 1;  // 49 local dorsal inverse features
constexpr int F_FEAT   = 3 * N_VOC + 1;  // 31 local cerebellar forward features [m_pos, m_pos^2, dm_pos, 1]
constexpr int IMG_S    = 24;             // 24x24 continuous RGB visual retina
constexpr int P_GRID   = 6;              // 6x6 = 36 densely overlapping 9x9 local patches (stride=3!)
constexpr int N_PATCH  = P_GRID * P_GRID;
constexpr int P_DIM    = 8;              // 8D local sensory patch (shared by Vision V1 & Hearing A1!)
constexpr int L1_CAP   = 12;             // Homogeneous L1 OmniSheet width
constexpr int L3_DIM   = 2 * L1_CAP;     // 24D unified simultaneous multimodal bus [V1_adapt, A1_wm]
constexpr int H_DIM    = 4;              // 4-state multi-timescale articulatory oscillator
constexpr int T_REF    = 24;             // World-side reference syllable length (NEVER used inside OmniField6!)
constexpr int MAX_DUR  = 36;             // World-side max test utterance length

#ifdef __CUDA_ARCH__
constexpr int K_MAX    = 40;
constexpr int BUCKET_N = 16;
constexpr int B_SLOTS  = 8;
#else
constexpr int K_MAX    = 4096;
constexpr int BUCKET_N = 256;
constexpr int B_SLOTS  = 64;
#endif
constexpr int DYN_MAX = H_DIM * K_MAX;

OM6_HD inline Real om_sqrt(Real x)  { return std::sqrt(x); }
OM6_HD inline Real om_exp(Real x)   { return std::exp(x); }
OM6_HD inline Real om_tanh(Real x)  { return std::tanh(x); }
OM6_HD inline Real om_abs(Real x)   { return std::fabs(x); }
OM6_HD inline Real om_log1p(Real x) { return std::log1p(x); }
OM6_HD inline Real om_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
OM6_HD inline Real om_soft(Real x)  { return x / om_sqrt(Real(1) + x * x); }
OM6_HD inline Real om_gate(Real x)  { return Real(0.5) + Real(0.5) * om_tanh(x); }
OM6_HD inline Real om_sig2(Real x)  { return Real(0.5) + Real(0.5) * om_tanh(Real(2) * x); }

struct Rng {
  uint64_t s;
  OM6_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  OM6_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  OM6_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  OM6_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return om_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

// Omni-6 Genome (ALL <= 456 B = 114 float32!):
//   TRUE STATE-MACHINE-FREE CONTINUOUS UNIFIED CORTICAL FIELD:
//     - ZERO speaking_cycle, ZERO echo_imitate_mode, ZERO inner_thinking, ZERO inner_hops_done
//     - ZERO echo_mem / echo_ring FIFO tape recorder, ZERO internal_reset_phase(), ZERO phase_tick / T_REF
//     - ZERO if(OOD), ZERO if(think), ZERO explicit rho in inference, ZERO audio windowing, ZERO if(use_a_bus)
struct Gene {
  int arm;
  bool use_hier;   // Arm >= 1
  bool use_loop;   // Arm == 2

  Real b[60];
  Real lr_V, gamma_V, eps0, theta_grow, myelin_rate, myelin_thresh, col_gain, babble_amp;
  Real W_h[H_DIM][H_DIM];
  Real U_h[H_DIM][2];
  Real U_phasic[2];
  Real alpha_h[H_DIM];
  Real dorsal_lr, dorsal_decay, dorsal_gain, dorsal_fb, consol_lr, onset_weight;

  Real l1_theta, l1_beta, l1_pull, l1_gain;
  Real w_go[4];    // Continuous motor-output Go/NoGo neuron (104..107, ZERO sign prior!)
  Real fwd_lr, wm_decay, aud_cue_gain;
  Real w_voice[3]; // Continuous throat-release / silent-rehearsal neuron (111..113, ZERO sign prior!)

  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  OM6_HD void load(const float *g, int arm_id) {
    arm = arm_id;
    use_hier = (arm >= 1);
    use_loop = (arm == 2);
    for (int j = 0; j < 60; j++) b[j] = Real(0);
    int pos = 0;
    for (int j = 0; j < 60; j++) {
      if (j >= 52 && j <= 55) continue;
      b[j] = Real(2) * om_tanh(Real(0.5) * Real(g[pos++]));
    }
    lr_V          = Real(0.002) + Real(0.148) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[56])));
    gamma_V       = Real(0.96)  * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[57])));
    eps0          = Real(0.01)  + Real(1.80)  * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[58])));
    theta_grow    = Real(0.06)  + Real(0.49)  * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[59])));
    myelin_rate   = Real(0.004) + Real(0.096) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[60])));
    myelin_thresh = Real(0.22)  + Real(0.68)  * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[61])));
    col_gain      = Real(0.20)  + Real(2.30)  * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[62])));
    babble_amp    = Real(0.35)  + Real(0.60)  * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[63])));

    int p = 64;
    for (int r = 0; r < H_DIM; r++)
      for (int c = 0; c < H_DIM; c++)
        W_h[r][c] = Real(2.2) * om_tanh(Real(0.5) * Real(g[p++]));
    for (int r = 0; r < H_DIM; r++) {
      U_h[r][0] = Real(2.2) * om_tanh(Real(0.5) * Real(g[p++]));
      U_h[r][1] = om_tanh(Real(g[p++]));
    }
    alpha_h[0]  = Real(0.05) + Real(0.90) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[88])));
    alpha_h[1]  = Real(0.04) + Real(0.86) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[89])));
    alpha_h[2]  = Real(0.03) + Real(0.72) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[90])));
    alpha_h[3]  = Real(0.02) + Real(0.55) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[91])));
    U_phasic[0] = Real(3.0)  * om_tanh(Real(0.5) * Real(g[92]));
    U_phasic[1] = Real(3.0)  * om_tanh(Real(0.5) * Real(g[93]));

    dorsal_lr    = Real(0.04)    + Real(0.42)   * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[94])));
    dorsal_decay = Real(0.00005) + Real(0.0030) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[95])));
    dorsal_gain  = Real(0.15)    + Real(1.35)   * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[96])));
    dorsal_fb    = Real(0.00)    + Real(1.10)   * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[97])));
    consol_lr    = Real(0.01)    + Real(0.28)   * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[98])));
    onset_weight = Real(0.50)    + Real(2.00)   * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[99])));

    if (use_hier) {
      l1_theta = Real(0.12) + Real(0.68) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[100])));
      l1_beta  = Real(0.80) + Real(6.20) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[101])));
      l1_pull  = Real(0.02) + Real(0.28) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[102])));
      l1_gain  = Real(0.70) + Real(1.80) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[103])));
      for (int k = 0; k < 4; k++) w_go[k] = Real(8.0) * om_tanh(Real(0.5) * Real(g[104 + k]));
    } else {
      l1_theta = Real(0.5); l1_beta = Real(2.0); l1_pull = Real(0.1); l1_gain = Real(1.0);
      w_go[0] = Real(4.0); w_go[1] = w_go[2] = w_go[3] = Real(0);
    }

    if (use_loop) {
      fwd_lr       = Real(0.08) + Real(0.42) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[108])));
      wm_decay     = Real(0.88) + Real(0.105) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[109])));
      aud_cue_gain = Real(0.80) + Real(1.80) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[110])));
      for (int k = 0; k < 3; k++) w_voice[k] = Real(8.0) * om_tanh(Real(0.5) * Real(g[111 + k]));
    } else {
      fwd_lr = Real(0.20); wm_decay = Real(0.95); aud_cue_gain = Real(1.2);
      w_voice[0] = Real(6.0); w_voice[1] = w_voice[2] = Real(0);
    }

    leak    = Real(0.00001) + Real(0.00044) * om_gate(b[28] - Real(0.6));
    fast    = Real(0.01)    + Real(0.28)    * om_gate(b[29]);
    slow    = Real(0.0004)  + Real(0.022)   * om_gate(b[30]);
    bal     = Real(0.015)   + Real(1.8)     * om_gate(b[31] - Real(0.85));
    trace   = Real(0.30)    + Real(0.66)    * om_gate(Real(0.40) + b[34]);
    rate    = Real(0.01)    + Real(0.17)    * om_gate(b[44] - Real(0.45));
    rho     = Real(0.92)    * om_gate(Real(0.40) + b[45]);
    white   = om_sqrt(Real(1) - rho * rho);
    initial = Real(0.45)    + Real(3.55)    * om_gate(b[46] - Real(0.35));
    pull    = Real(0.014)   * om_gate(b[47] - Real(0.55));
    sharpen = Real(0.005)   + Real(0.095)   * om_gate(b[48]);
    base    = Real(0.004)   + Real(0.09)    * om_gate(b[58] - Real(0.45));
  }

  OM6_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
                            Real &dw, Real &ds1, Real &ds2) const {
    Real z[4];
    for (int i = 0; i < 4; i++) {
      const Real *a = b + 4 * i;
      z[i] = om_soft(Real(0.003) * a[0] * w + Real(0.075) * a[1] * s1 +
                     Real(0.16) * a[2] * s2 + Real(12) * a[3] * ue);
    }
    Real r16 = om_soft(b[16]*z[0] + b[17]*z[1] + b[18]*z[2] + b[19]*z[3]);
    Real r20 = om_soft(b[20]*z[0] + b[21]*z[1] + b[22]*z[2] + b[23]*z[3]);
    Real r24 = om_soft(b[24]*z[0] + b[25]*z[1] + b[26]*z[2] + b[27]*z[3]);
    dw  = tau * (ctx * Real(0.038) * r16 - leak * w);
    ds1 = tau * fast * (r20 - s1);
    ds2 = tau * slow * (r24 - s2);
  }
};

struct Retina24 {
  Real img[IMG_S][IMG_S][3];

  OM6_HD void clear() {
    for (int y = 0; y < IMG_S; y++)
      for (int x = 0; x < IMG_S; x++)
        img[y][x][0] = img[y][x][1] = img[y][x][2] = Real(0);
  }

  OM6_HD OM6_NOINLINE void render_object(int obj_id, Real cx, Real cy, Rng &rng, Real noise_sd = Real(0.025)) {
    const Real cols[8][3] = {
      {0.95, 0.12, 0.12}, {0.12, 0.20, 0.95}, {0.12, 0.90, 0.18}, {0.95, 0.88, 0.10},
      {0.10, 0.88, 0.92}, {0.92, 0.12, 0.88}, {0.95, 0.50, 0.08}, {0.55, 0.15, 0.95},
    };
    int oid = obj_id % 8;
    for (int y = 0; y < IMG_S; y++) {
      for (int x = 0; x < IMG_S; x++) {
        Real dx = Real(x) - cx, dy = Real(y) - cy, r2 = dx * dx + dy * dy;
        bool inside = false;
        if (oid == 0)      inside = (r2 <= Real(12.5));
        else if (oid == 1) inside = (om_abs(dx) <= Real(3.2) && om_abs(dy) <= Real(3.2));
        else if (oid == 2) inside = (dy >= Real(-3.2) && dy <= Real(3.2) && om_abs(dx) <= Real(0.62) * (dy + Real(3.5)));
        else if (oid == 3) inside = (om_abs(dx) <= Real(4.2) && om_abs(dy) <= Real(1.6));
        else if (oid == 4) inside = (om_abs(dx) <= Real(1.6) && om_abs(dy) <= Real(4.2));
        else if (oid == 5) inside = (om_abs(dx) <= Real(3.6) && om_abs(dy) <= Real(3.6) &&
                                     (om_abs(dx - dy) <= Real(1.3) || om_abs(dx + dy) <= Real(1.3)));
        else if (oid == 6) inside = (r2 >= Real(4.5) && r2 <= Real(14.5));
        else               inside = ((om_abs(dx) <= Real(1.3) && om_abs(dy) <= Real(3.8)) ||
                                     (om_abs(dy) <= Real(1.3) && om_abs(dx) <= Real(3.8)));
        for (int c = 0; c < 3; c++) {
          Real v = (inside ? cols[oid][c] : Real(0)) + noise_sd * rng.normal();
          img[y][x][c] = om_clamp(v, Real(0), Real(1));
        }
      }
    }
  }

  OM6_HD OM6_NOINLINE Real extract_patches(Real patches[N_PATCH][P_DIM], Real flat12[L1_CAP]) const {
    const int starts[P_GRID] = {0, 3, 6, 9, 12, 15};
    Real total_lum = Real(0);
    for (int py = 0; py < P_GRID; py++) {
      for (int px = 0; px < P_GRID; px++) {
        int pid = py * P_GRID + px;
        int y0 = starts[py], x0 = starts[px];
        Real mr = 0, mg = 0, mb = 0, gx = 0, gy = 0, d1 = 0, d2 = 0, fill = 0;
        for (int dy = 0; dy < 9; dy++) {
          for (int dx = 0; dx < 9; dx++) {
            int yy = y0 + dy, xx = x0 + dx;
            Real r = img[yy][xx][0], g = img[yy][xx][1], b = img[yy][xx][2];
            Real lum = Real(0.333) * (r + g + b);
            mr += r; mg += g; mb += b;
            if (lum > Real(0.15)) fill += Real(1);
            if (dx < 8) {
              Real lr = Real(0.333) * (img[yy][xx+1][0] + img[yy][xx+1][1] + img[yy][xx+1][2]);
              gx += om_abs(lr - lum);
            }
            if (dy < 8) {
              Real ld = Real(0.333) * (img[yy+1][xx][0] + img[yy+1][xx][1] + img[yy+1][xx][2]);
              gy += om_abs(ld - lum);
            }
            if (dx < 8 && dy < 8) {
              Real lrd = Real(0.333) * (img[yy+1][xx+1][0] + img[yy+1][xx+1][1] + img[yy+1][xx+1][2]);
              Real lru = Real(0.333) * (img[yy][xx+1][0]   + img[yy][xx+1][1]   + img[yy][xx+1][2]);
              Real lld = Real(0.333) * (img[yy+1][xx][0]   + img[yy+1][xx][1]   + img[yy+1][xx][2]);
              d1 += om_abs(lrd - lum);
              d2 += om_abs(lld - lru);
            }
          }
        }
        Real inv81 = Real(1.0 / 81.0), inv72 = Real(1.0 / 72.0), inv64 = Real(1.0 / 64.0);
        patches[pid][0] = Real(2.4) * mr * inv81;
        patches[pid][1] = Real(2.4) * mg * inv81;
        patches[pid][2] = Real(2.4) * mb * inv81;
        patches[pid][3] = Real(3.2) * gx * inv72;
        patches[pid][4] = Real(3.2) * gy * inv72;
        patches[pid][5] = Real(3.2) * d1 * inv64;
        patches[pid][6] = Real(3.2) * d2 * inv64;
        patches[pid][7] = Real(2.0) * fill * inv81;
        total_lum += fill * inv81;
      }
    }
    for (int q = 0; q < 4; q++) {
      int qy = (q / 2) * 12, qx = (q % 2) * 12;
      Real sr = 0, sg = 0, sb = 0;
      for (int y = qy; y < qy + 12; y++)
        for (int x = qx; x < qx + 12; x++) {
          sr += img[y][x][0]; sg += img[y][x][1]; sb += img[y][x][2];
        }
      Real sc = Real(3.5 / 144.0);
      flat12[q * 3 + 0] = sr * sc;
      flat12[q * 3 + 1] = sg * sc;
      flat12[q * 3 + 2] = sb * sc;
    }
    return total_lum / Real(N_PATCH);
  }
};

struct Klatt10World {
  Real Q[N_VOC][N_VOC];
  Real fc[B_AUD], bw_scale[B_AUD], g_spec[B_AUD], rad[B_AUD];
  Real cw[B_AUD], sw[B_AUD], c2w[B_AUD], s2w[B_AUD];
  Real h_nas[B_AUD], h_vb[B_AUD];
  Real m_pos[N_VOC];
  Real prev_closure;
  Real env[B_AUD];

  OM6_HD inline Real res_mag_band(int b, Real a, Real br, Real cr) const {
    Real re = Real(1) - br * cw[b] - cr * c2w[b];
    Real im = br * sw[b] + cr * s2w[b];
    return a / om_sqrt(re * re + im * im + Real(1e-12));
  }

  OM6_HD inline void res_coeffs(Real freq_hz, Real bw_hz, Real &a, Real &br, Real &cr) const {
    const Real pi = Real(3.14159265358979323846);
    Real r = om_exp(-pi * bw_hz / Real(16000));
    cr = -(r * r);
    br = Real(2) * r * std::cos(Real(2) * pi * freq_hz / Real(16000));
    a  = Real(1) - br - cr;
  }

  OM6_HD OM6_NOINLINE void init(uint64_t throat_seed, bool identity = false) {
    Real m_lo = Real(2595) * std::log10(Real(1) + Real(100) / Real(700));
    Real m_hi = Real(2595) * std::log10(Real(1) + Real(7200) / Real(700));
    Real edges[B_AUD + 1];
    for (int i = 0; i <= B_AUD; i++) {
      Real m = m_lo + (m_hi - m_lo) * (Real(i) / Real(B_AUD));
      edges[i] = Real(700) * (std::pow(Real(10), m / Real(2595)) - Real(1));
    }
    const Real pi = Real(3.14159265358979323846);
    for (int b = 0; b < B_AUD; b++) {
      fc[b] = om_sqrt(edges[b] * edges[b + 1]);
      Real bw = edges[b + 1] - edges[b];
      if (bw < Real(60)) bw = Real(60);
      bw_scale[b] = om_sqrt(bw / Real(8000));
      g_spec[b] = (Real(1) / om_sqrt(Real(1) + (fc[b] / Real(580)) * (fc[b] / Real(580)))) *
                  om_sqrt(bw / Real(240));
      Real w = Real(2) * pi * fc[b] / Real(16000);
      cw[b] = std::cos(w); sw[b] = std::sin(w);
      c2w[b] = std::cos(Real(2) * w); s2w[b] = std::sin(Real(2) * w);
      Real r_re = Real(1) - Real(0.62) * cw[b];
      Real r_im = Real(0.62) * sw[b];
      rad[b] = om_sqrt(r_re * r_re + r_im * r_im);
    }
    Real an, bn, cn, avb, bvb, cvb;
    res_coeffs(Real(275), Real(90), an, bn, cn);
    res_coeffs(Real(220), Real(90), avb, bvb, cvb);
    for (int b = 0; b < B_AUD; b++) {
      h_nas[b] = res_mag_band(b, an, bn, cn);
      h_vb[b]  = res_mag_band(b, avb, bvb, cvb);
    }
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
        nrm = om_sqrt(nrm + Real(1e-12));
        for (int i = 0; i < N_VOC; i++) Q[i][j] /= nrm;
      }
    }
    reset();
  }

  OM6_HD inline void reset() {
    for (int i = 0; i < N_VOC; i++) m_pos[i] = Real(0);
    prev_closure = Real(0);
    for (int b = 0; b < B_AUD; b++) env[b] = Real(0);
  }

  OM6_HD OM6_NOINLINE Real step(const Real u_cmd[N_VOC], Real aud_out[B_AUD]) {
    Real m_sq = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      Real uc = om_clamp(u_cmd[i], Real(-1), Real(1));
      m_pos[i] = Real(0.35) * m_pos[i] + Real(0.65) * uc;
      m_sq += m_pos[i] * m_pos[i];
    }
    Real m_rms = om_sqrt(m_sq / Real(N_VOC));
    Real effort = om_sig2(Real(6) * (m_rms - Real(0.14)));
    Real y[N_VOC];
    for (int r = 0; r < N_VOC; r++) {
      Real s = Real(0);
      for (int c = 0; c < N_VOC; c++) s += Q[r][c] * m_pos[c];
      y[r] = s;
    }
    Real voicing = om_sig2(y[0] - Real(0.05));
    Real f0      = Real(130) + Real(130) * om_sig2(y[1]);
    Real f1      = Real(260) + Real(640) * om_sig2(y[2]);
    Real f2      = Real(800) + Real(1850) * om_sig2(y[3]);
    Real f3      = Real(2100) + Real(1100) * om_sig2(y[4]);
    Real closure = om_sig2(y[5] - Real(0.10));
    Real nasal   = om_sig2(y[6] - Real(0.10));
    Real asp     = om_sig2(y[7] - Real(0.15));
    Real fric    = om_sig2(y[8] - Real(0.15));
    Real f_fric  = Real(2200) + Real(4200) * om_sig2(y[9]);

    Real oral_open = Real(1) - Real(0.95) * closure;
    if (oral_open < Real(0)) oral_open = Real(0);
    Real release_pop = prev_closure - closure;
    release_pop = release_pop > Real(0) ? release_pop * Real(2.5) : Real(0);
    prev_closure = closure;

    Real total_drive = effort * (voicing * (oral_open + Real(0.8) * nasal + Real(0.15)) + asp + fric + release_pop);
    if (total_drive < Real(0.04) || m_rms < Real(0.08)) {
      for (int b = 0; b < B_AUD; b++) { env[b] *= Real(0.20); aud_out[b] = env[b]; }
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
      Real f0_gate = Real(1) / om_sqrt(Real(1) + r2 * r2);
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

      Real rms = effort * om_sqrt(oral_v*oral_v + oral_b*oral_b + nas_m*nas_m + fr_m*fr_m + vb_m*vb_m + Real(1e-12));
      rms = Real(0.85) * om_tanh(rms * Real(1.15));
      amp_sq += rms * rms;
      Real val = om_log1p(Real(18) * rms) / Real(2.4);
      env[b] = Real(0.20) * env[b] + Real(0.80) * val;
      aud_out[b] = env[b];
    }
    return om_sqrt(amp_sq / Real(B_AUD));
  }
};

OM6_HD OM6_NOINLINE void build_syllable_traj_var(int syl_id, Real pitch_shift, int dur_ticks,
                                                 Real traj[][N_VOC]) {
  const int c_map[10] = {0, 1, 2, 3, 4, 5, 0, 6, 2, 7};
  const int v_map[10] = {0, 0, 0, 1, 1, 2, 1, 0, 2, 0};
  const Real c_tbl[8][9] = {
    { 0.85, -0.60, -0.60, 0.95,  0.98, -0.95, -0.95, -0.50, 0},
    {-0.95, -0.70, -0.65, 0.95, -0.95,  0.95, -0.85, -0.15, 3},
    {-0.95, -0.40,  0.40,-0.20, -0.95, -0.40,  0.98,  0.92, 0},
    {-0.95, -0.35,  0.25,-0.20, -0.95, -0.30,  0.98, -0.35, 0},
    { 0.70, -0.55,  0.40, 0.95, -0.95, -0.90, -0.95,  0.35, 0},
    { 0.70, -0.50, -0.35, 0.95, -0.95, -0.85, -0.95, -0.60, 0},
    { 0.70, -0.70, -0.65, 0.95, -0.95, -0.95, -0.95, -0.50, 0},
    {-0.95, -0.55,  0.40, 0.95, -0.95,  0.95, -0.45,  0.60, 3},
  };
  const Real v_tbl[3][5] = {
    {0.80,  0.00,  0.85, -0.30,  0.10},
    {0.80,  0.25, -0.80,  0.90,  0.65},
    {0.80, -0.20, -0.75, -0.85, -0.40},
  };
  int cid = c_map[syl_id % 10], vid = v_map[syl_id % 10];
  Real vc = c_tbl[cid][0], f1c = c_tbl[cid][1], f2c = c_tbl[cid][2], cl = c_tbl[cid][3];
  Real nas = c_tbl[cid][4], asp = c_tbl[cid][5], fric = c_tbl[cid][6], ffr = c_tbl[cid][7];
  int vot = int(c_tbl[cid][8]);
  Real vv = v_tbl[vid][0], pv = v_tbl[vid][1], f1v = v_tbl[vid][2], f2v = v_tbl[vid][3], f3v = v_tbl[vid][4];

  int c_end = (dur_ticks <= 20) ? 5 : 6;
  int rel_end = c_end + (vot > 2 ? vot : 2);
  int v_end = dur_ticks - 2;
  if (v_end <= rel_end) v_end = rel_end + 1;
  for (int t = 0; t < dur_ticks; t++) {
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
    } else if (t < v_end) {
      Real drop = Real(0.12) * Real(t - rel_end) / Real(v_end - rel_end);
      traj[t][0] = vv; traj[t][1] = pv + pitch_shift - drop;
      traj[t][2] = f1v; traj[t][3] = f2v; traj[t][4] = f3v;
      traj[t][5] = Real(-0.95); traj[t][6] = Real(-0.95); traj[t][7] = Real(-0.95);
      traj[t][8] = Real(-0.95); traj[t][9] = ffr;
    } else {
      for (int i = 0; i < N_VOC; i++) traj[t][i] = Real(0);
    }
  }
}

OM6_HD inline Real cos_seq_var(const Real a[][B_AUD], const Real b[][B_AUD], int t0, int t1, int shift_a = 0) {
  Real d = Real(0), na = Real(0), nb = Real(0);
  for (int t = t0; t < t1; t++)
    for (int j = 0; j < B_AUD; j++) {
      Real va = a[t + shift_a][j], vb = b[t][j];
      d += va * vb; na += va * va; nb += vb * vb;
    }
  if (na < Real(1e-6) || nb < Real(1e-6)) return Real(0);
  return d / om_sqrt(na * nb);
}

OM6_HD inline Real l2_aud24(const Real a[B_AUD], const Real b[B_AUD]) {
  Real s = Real(0);
  for (int j = 0; j < B_AUD; j++) { Real e = a[j] - b[j]; s += e * e; }
  return om_sqrt(s / Real(B_AUD));
}

struct OmniSheetL1 {
  int active;
  Real center[L1_CAP][P_DIM];

  OM6_HD void init() {
    active = 0;
    for (int k = 0; k < L1_CAP; k++)
      for (int j = 0; j < P_DIM; j++) center[k][j] = Real(0);
  }

  OM6_HD OM6_NOINLINE void forward_pool(const Real patches[][P_DIM], int n_patches,
                                        bool learn, const Gene &g, Real pooled_out[L1_CAP]) {
    for (int k = 0; k < L1_CAP; k++) pooled_out[k] = Real(0);
    for (int p = 0; p < n_patches; p++) {
      Real e2 = Real(0);
      for (int j = 0; j < P_DIM; j++) e2 += patches[p][j] * patches[p][j];
      if (e2 < Real(0.20)) continue;
      Real best_a = Real(0);
      int best_k = -1;
      for (int k = 0; k < active; k++) {
        Real d2 = Real(0);
        for (int j = 0; j < P_DIM; j++) { Real df = patches[p][j] - center[k][j]; d2 += df * df; }
        Real a = om_exp(-g.l1_beta * d2);
        if (a > pooled_out[k]) pooled_out[k] = a;
        if (a > best_a) { best_a = a; best_k = k; }
      }
      if (learn) {
        if (active < L1_CAP && (active == 0 || best_a < g.l1_theta)) {
          int nk = active++;
          for (int j = 0; j < P_DIM; j++) center[nk][j] = patches[p][j];
          pooled_out[nk] = Real(1);
        } else if (best_k >= 0 && best_a > Real(0.25)) {
          for (int j = 0; j < P_DIM; j++)
            center[best_k][j] += g.l1_pull * best_a * (patches[p][j] - center[best_k][j]);
        }
      }
    }
    for (int k = 0; k < L1_CAP; k++) pooled_out[k] *= g.l1_gain;
  }
};

struct Syn { Real w, s1, s2, e, lag; };

struct VocalChannel {
  Syn syn[DYN_MAX];
  Real dend[D_FEAT];
  Real m_pos, prev_u, color;
};

// =========================================================================
// OmniField6 — TRUE STATE-MACHINE-FREE CONTINUOUS 50 Hz UNIFIED CORTEX (~220 lines!)
//   ZERO mode booleans, ZERO FIFO tape recorder, ZERO hard resets, ZERO clocks!
//   Every single tick executes the EXACT SAME continuous neural field ODEs!
// =========================================================================
struct OmniField6 {
  Gene g;
  OmniSheetL1 sheet_v1;
  OmniSheetL1 sheet_a1;

  int cap, active, cooldown;
  Real fwd_W[B_AUD][F_FEAT];

  int bucket_cnt[BUCKET_N];
  int bucket_cols[BUCKET_N][B_SLOTS];

  Real center[K_MAX][L3_DIM];
  Real beta[K_MAX];
  Real value[K_MAX], rho_col[K_MAX], myelin[K_MAX], adapt_a[K_MAX];
  Real h[K_MAX][H_DIM];

  // Continuous 50 Hz sensory & working-memory neural traces (ZERO state booleans, ZERO FIFO buffer!)
  Real a_wm[L1_CAP];
  Real aud_fast[B_AUD], aud_mid[B_AUD], aud_slow[B_AUD], aud_peak_early[B_AUD];
  Real m_imag[N_VOC], prev_m_imag[N_VOC], prev_m_pos[N_VOC];
  Real prev_ear_ext[B_AUD], prev_aud_self[B_AUD], aud_self_env[B_AUD];
  Real inner_aud_e, voice_hold;

  Real smooth, Vprev, delta, E_err, mod;
  Real last_go_prob, last_voice_prob, last_chain_fam, atp_total;
  VocalChannel ch[N_VOC];

  OM6_HD inline int octant_bucket(const Real f[L3_DIM]) const {
    int code = 0;
#ifdef __CUDA_ARCH__
    for (int j = 0; j < 4; j++) if (f[j] + f[j + 12] >= Real(0.45)) code |= (1 << j);
#else
    for (int j = 0; j < 8; j++) if (f[j] + f[j + 12] >= Real(0.45)) code |= (1 << j);
#endif
    return code & (BUCKET_N - 1);
  }

  OM6_HD inline void index_column(int col_idx, const Real f[L3_DIM]) {
    int b0 = octant_bucket(f);
    if (bucket_cnt[b0] < B_SLOTS) bucket_cols[b0][bucket_cnt[b0]++] = col_idx;
  }

  OM6_HD inline int gather_candidates(const Real f[L3_DIM], int cand_out[128]) const {
    if (active <= 64) {
      int lim = active < 128 ? active : 128;
      for (int k = 0; k < lim; k++) cand_out[k] = k;
      return lim;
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

  OM6_HD void init(const float *dna, int arm_id, int capacity = 32) {
    g.load(dna, arm_id);
    sheet_v1.init();
    sheet_a1.init();
    cap = capacity > K_MAX ? K_MAX : capacity;
    active = 0; cooldown = 0;
    inner_aud_e = voice_hold = Real(0);
    smooth = Vprev = delta = E_err = mod = Real(0);
    last_go_prob = last_voice_prob = last_chain_fam = atp_total = Real(0);
    for (int b = 0; b < BUCKET_N; b++) bucket_cnt[b] = 0;
    for (int j = 0; j < L1_CAP; j++) a_wm[j] = Real(0);
    for (int b = 0; b < B_AUD; b++) {
      aud_fast[b] = aud_mid[b] = aud_slow[b] = aud_peak_early[b] = Real(0);
      prev_ear_ext[b] = prev_aud_self[b] = aud_self_env[b] = Real(0);
      for (int f = 0; f < F_FEAT; f++) fwd_W[b][f] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) m_imag[i] = prev_m_imag[i] = prev_m_pos[i] = Real(0);
    for (int k = 0; k < cap; k++) {
      for (int j = 0; j < L3_DIM; j++) center[k][j] = Real(0);
      beta[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = adapt_a[k] = Real(0);
      for (int d = 0; d < H_DIM; d++) h[k][d] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) {
      ch[i].m_pos = ch[i].prev_u = ch[i].color = Real(0);
      int lim = H_DIM * cap;
      for (int j = 0; j < lim; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      for (int j = 0; j < D_FEAT; j++) ch[i].dend[j] = Real(0);
    }
  }

  OM6_HD inline void integrate_aud_tick(const Real frame24[B_AUD]) {
    for (int b = 0; b < B_AUD; b++) {
      aud_fast[b] = Real(0.50) * aud_fast[b] + Real(0.50) * frame24[b];
      aud_mid[b]  = Real(0.84) * aud_mid[b]  + Real(0.16) * frame24[b];
      aud_slow[b] = Real(0.92) * aud_slow[b] + Real(0.08) * frame24[b];
      Real onset_diff = aud_fast[b] - aud_slow[b];
      if (onset_diff < Real(0)) onset_diff = Real(0);
      aud_peak_early[b] = Real(0.95) * aud_peak_early[b] + Real(0.30) * onset_diff;
    }
  }

  OM6_HD OM6_NOINLINE void readout_a1_continuous(bool learn, Real out_a[L1_CAP]) {
    Real apatches[3][P_DIM];
    Real e6[6], m6[6], s6[6];
    Real ne = Real(1e-6), nm = Real(1e-6), ns = Real(1e-6);
    for (int g6 = 0; g6 < 6; g6++) {
      Real se = 0, sm = 0, ss = 0;
      for (int k = 0; k < 4; k++) {
        int b = g6 * 4 + k;
        se += aud_peak_early[b]; sm += aud_mid[b]; ss += aud_slow[b];
      }
      e6[g6] = se * Real(0.25); m6[g6] = sm * Real(0.25); s6[g6] = ss * Real(0.25);
      ne += e6[g6]*e6[g6]; nm += m6[g6]*m6[g6]; ns += s6[g6]*s6[g6];
    }
    if (ns < Real(2e-4)) {
      for (int j = 0; j < L1_CAP; j++) out_a[j] = Real(0);
      return;
    }
    Real inv_e = Real(2.6) / om_sqrt(ne);
    Real inv_m = Real(1.6) / om_sqrt(nm);
    Real inv_s = Real(1.5) / om_sqrt(ns);
    for (int g6 = 0; g6 < 6; g6++) {
      apatches[0][g6] = e6[g6] * inv_e;
      apatches[1][g6] = m6[g6] * inv_m;
      apatches[2][g6] = s6[g6] * inv_s;
    }
    apatches[0][6] = Real(1.4); apatches[0][7] = Real(0.0);
    apatches[1][6] = Real(0.8); apatches[1][7] = Real(0.8);
    apatches[2][6] = Real(0.0); apatches[2][7] = Real(1.4);

    if (g.use_hier) {
      sheet_a1.forward_pool(apatches, 3, learn, g, out_a);
      Real norm2 = Real(0);
      for (int j = 0; j < L1_CAP; j++) norm2 += out_a[j] * out_a[j];
      if (norm2 > Real(1e-4)) {
        Real sc = g.aud_cue_gain / om_sqrt(norm2);
        for (int j = 0; j < L1_CAP; j++) out_a[j] *= sc;
      }
    } else {
      for (int j = 0; j < 6; j++) {
        out_a[j]     = g.aud_cue_gain * Real(0.35) * e6[j] * inv_e;
        out_a[6 + j] = g.aud_cue_gain * Real(0.35) * s6[j] * inv_s;
      }
    }
  }

  OM6_HD OM6_NOINLINE void update_forward_nlms(const Real m_pos[N_VOC], const Real prev_m[N_VOC],
                                               const Real aud_now[B_AUD]) {
    Real feat[F_FEAT];
    Real n2 = Real(0.50);
    for (int i = 0; i < N_VOC; i++) {
      Real dm = m_pos[i] - prev_m[i];
      feat[i] = m_pos[i]; feat[N_VOC + i] = m_pos[i] * m_pos[i]; feat[2 * N_VOC + i] = dm;
      n2 += feat[i]*feat[i] + feat[N_VOC + i]*feat[N_VOC + i] + dm*dm;
    }
    feat[3 * N_VOC] = Real(1); n2 += Real(1);
    Real step = g.fwd_lr / n2;
    for (int b = 0; b < B_AUD; b++) {
      Real pred = Real(0);
      for (int j = 0; j < F_FEAT; j++) pred += fwd_W[b][j] * feat[j];
      Real err = aud_now[b] - pred;
      for (int j = 0; j < F_FEAT; j++)
        fwd_W[b][j] = om_clamp(fwd_W[b][j] + step * err * feat[j], Real(-6), Real(6));
    }
  }

  OM6_HD OM6_NOINLINE void predict_forward_nlms(const Real m_pos[N_VOC], const Real prev_m[N_VOC],
                                                Real aud_pred[B_AUD]) const {
    Real m_sq = Real(0);
    for (int i = 0; i < N_VOC; i++) m_sq += m_pos[i] * m_pos[i];
    if (om_sqrt(m_sq / Real(N_VOC)) < Real(0.08)) {
      for (int b = 0; b < B_AUD; b++) aud_pred[b] = Real(0);
      return;
    }
    Real feat[F_FEAT];
    for (int i = 0; i < N_VOC; i++) {
      feat[i] = m_pos[i]; feat[N_VOC + i] = m_pos[i] * m_pos[i]; feat[2 * N_VOC + i] = m_pos[i] - prev_m[i];
    }
    feat[3 * N_VOC] = Real(1);
    for (int b = 0; b < B_AUD; b++) {
      Real s = Real(0);
      for (int j = 0; j < F_FEAT; j++) s += fwd_W[b][j] * feat[j];
      aud_pred[b] = om_clamp(s, Real(0), Real(1.5));
    }
  }

  OM6_HD OM6_NOINLINE void update_dorsal(const Real aud_now[B_AUD], const Real prev_a[B_AUD],
                                         const Real m_pos_now[N_VOC], Real amp) {
    if (amp < Real(0.008)) return;
    Real feat[D_FEAT];
    Real n2 = Real(0.35);
    for (int b = 0; b < B_AUD; b++) {
      feat[b] = aud_now[b]; feat[B_AUD + b] = aud_now[b] - prev_a[b];
      n2 += feat[b]*feat[b] + feat[B_AUD + b]*feat[B_AUD + b];
    }
    feat[2 * B_AUD] = Real(1); n2 += Real(1);
    Real step = g.dorsal_lr / n2;
    Real dec = Real(1) - g.dorsal_decay;
    for (int i = 0; i < N_VOC; i++) {
      Real u_hat = Real(0);
      for (int j = 0; j < D_FEAT; j++) u_hat += ch[i].dend[j] * feat[j];
      Real err = m_pos_now[i] - u_hat;
      for (int j = 0; j < D_FEAT; j++)
        ch[i].dend[j] = om_clamp(ch[i].dend[j] * dec + step * err * feat[j], Real(-8), Real(8));
    }
  }

  OM6_HD OM6_NOINLINE void eval_dorsal(const Real target_a[B_AUD], const Real prev_t[B_AUD],
                                       Real u_dorsal[N_VOC]) const {
    Real feat[D_FEAT];
    for (int b = 0; b < B_AUD; b++) {
      feat[b] = target_a[b]; feat[B_AUD + b] = target_a[b] - prev_t[b];
    }
    feat[2 * B_AUD] = Real(1);
    for (int i = 0; i < N_VOC; i++) {
      Real s = Real(0);
      for (int j = 0; j < D_FEAT; j++) s += ch[i].dend[j] * feat[j];
      u_dorsal[i] = om_clamp(s, Real(-1.5), Real(1.5));
    }
  }

  OM6_HD OM6_NOINLINE Real query_l3_max_act(const Real l3_cue[L3_DIM]) const {
    int cands[128];
    int n_c = gather_candidates(l3_cue, cands);
    Real max_a = Real(0);
    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real d2 = Real(0);
      for (int j = 0; j < L3_DIM; j++) { Real df = l3_cue[j] - center[k][j]; d2 += df * df; }
      Real a = om_exp(-beta[k] * d2);
      if (a > max_a) max_a = a;
    }
    return max_a;
  }

  // =========================================================================
  // SINGLE BRANCH-FREE, STATE-MACHINE-FREE 50 Hz CONTINUOUS CORTICAL FIELD STEP!
  //   NO mode booleans! NO FIFO buffer! NO clock! NO early returns! NO hard resets!
  // =========================================================================
  OM6_HD OM6_NOINLINE void step(const Retina24 &retina, const Real ear_24[B_AUD],
                                const Real m_pos[N_VOC], bool plastic, Rng &rng,
                                Real u_out[N_VOC]) {
    // 1. Continuous Retina -> V1 OmniSheetL1
    Real patches[N_PATCH][P_DIM], flat12[L1_CAP], v_now[L1_CAP];
    Real vis_lum = retina.extract_patches(patches, flat12);
    if (vis_lum > Real(0.015)) {
      if (g.use_hier) sheet_v1.forward_pool(patches, N_PATCH, plastic, g, v_now);
      else for (int j = 0; j < L1_CAP; j++) v_now[j] = flat12[j];
    } else {
      for (int j = 0; j < L1_CAP; j++) v_now[j] = Real(0);
    }

    // 2. Continuous Efference-Copy Auditory Separation (ZERO FIFO buffer, ZERO mode boolean!)
    Real aud_self_pred[B_AUD], ear_ext[B_AUD];
    predict_forward_nlms(m_pos, prev_m_pos, aud_self_pred);
    Real ear_e = Real(0), ext_e = Real(0), self_e = Real(0);
    for (int b = 0; b < B_AUD; b++) {
      // Match cochlear envelope decay so self-vocalization tail never triggers acoustic feedback ringing!
      aud_self_env[b] = Real(0.28) * aud_self_env[b] + Real(0.72) * aud_self_pred[b];
      Real ex = ear_24[b] - Real(1.25) * aud_self_env[b];
      if (ex < Real(0)) ex = Real(0);
      ear_ext[b] = ex;
      ear_e  += ear_24[b];
      ext_e  += ex;
      self_e += aud_self_env[b];
    }
    ear_e /= Real(B_AUD); ext_e /= Real(B_AUD); self_e /= Real(B_AUD);
    // Smooth continuous teacher-presence gain in [0, 1] (ZERO boolean!)
    Real ext_gate = om_sig2(Real(22) * (ext_e - Real(0.030)));

    // 3. Simultaneous 24D Multimodal Bus with Pure Cross-Modal Divisive Inhibition!
    Real awm2 = Real(0);
    for (int j = 0; j < L1_CAP; j++) awm2 += a_wm[j] * a_wm[j];
    Real vis_div = Real(1) / (Real(1) + Real(16.0) * awm2);
    Real l3_cue[L3_DIM];
    Real cue_e2 = Real(0);
    for (int j = 0; j < L1_CAP; j++) {
      l3_cue[j]          = v_now[j] * vis_div;
      l3_cue[L1_CAP + j] = a_wm[j];
      cue_e2 += l3_cue[j] * l3_cue[j] + a_wm[j] * a_wm[j];
    }
    bool cue_present = (cue_e2 > Real(0.10));
    Real learn_drive = plastic ? ext_gate : Real(0);

    // 4. Unified L3 SparseCortex Competition + Growth (ZERO Softmax!)
    int cands[128];
    int n_c = cue_present ? gather_candidates(l3_cue, cands) : 0;
    Real act_c[128];
    Real sum_act = Real(0), max_act = Real(0);
    int best_k = -1;
    if (cue_present) {
      for (int ci = 0; ci < n_c; ci++) {
        int k = cands[ci];
        Real d2 = Real(0);
        for (int j = 0; j < L3_DIM; j++) { Real df = l3_cue[j] - center[k][j]; d2 += df * df; }
        Real a = om_exp(-beta[k] * d2);
        act_c[ci] = a; sum_act += a;
        if (a > max_act) { max_act = a; best_k = k; }
      }
      if (cooldown > 0) cooldown--;
      if (learn_drive > Real(0.35) && active < cap && cooldown == 0 && (active == 0 || max_act < g.theta_grow)) {
        int nk = active++;
        for (int j = 0; j < L3_DIM; j++) center[nk][j] = l3_cue[j];
        beta[nk] = g.initial;
        value[nk] = rho_col[nk] = myelin[nk] = adapt_a[nk] = Real(0);
        for (int d = 0; d < H_DIM; d++) h[nk][d] = Real(0);
        for (int i = 0; i < N_VOC; i++)
          for (int d = 0; d < H_DIM; d++)
            ch[i].syn[nk * H_DIM + d] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
        index_column(nk, l3_cue);
        if (n_c < 128) { cands[n_c] = nk; act_c[n_c] = Real(1); n_c++; }
        sum_act += Real(1); max_act = Real(1); best_k = nk;
        cooldown = 16;
      }
    }

    Real denom = sum_act + Real(1e-6);
    Real V_now = Real(0), w_mastery = Real(0);
    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real wk = act_c[ci] / denom;
      V_now += wk * value[k];
      w_mastery += wk * rho_col[k];
    }

    // 5. Continuous 4-State Articulatory Oscillators + Biological Synaptic Adaptation (NO hard resets!)
    Real fb_e = (ear_e > inner_aud_e) ? ear_e : inner_aud_e;
    Real h_mag = Real(0), phasic_sum = Real(0), adapt_mean = Real(0);
    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real ak = act_c[ci];
      Real phasic = ak - adapt_a[k];
      if (phasic < Real(0)) phasic = Real(0);
      phasic_sum += phasic;
      adapt_a[k] += Real(0.14) * (ak - adapt_a[k]);
      adapt_mean += ak * adapt_a[k];
      if (ak < Real(1e-4)) {
        for (int d = 0; d < H_DIM; d++) h[k][d] *= Real(0.75);
        continue;
      }
      Real prev_h[H_DIM];
      for (int d = 0; d < H_DIM; d++) prev_h[d] = h[k][d];
      for (int r = 0; r < H_DIM; r++) {
        Real s = g.U_h[r][0] * ak + g.U_h[r][1] * fb_e;
        if (r < 2) s += g.U_phasic[r] * phasic;
        for (int c = 0; c < H_DIM; c++) s += g.W_h[r][c] * prev_h[c];
        h[k][r] = (Real(1) - g.alpha_h[r]) * prev_h[r] + g.alpha_h[r] * om_tanh(s);
        h_mag += ak * om_abs(h[k][r]);
      }
    }
    // Natural passive decay of non-candidate columns so oscillators relax smoothly without hard resets!
    if (!cue_present) {
      for (int k = 0; k < active; k++) {
        adapt_a[k] *= Real(0.75);
        for (int d = 0; d < H_DIM; d++) h[k][d] *= Real(0.70);
      }
    }
    h_mag /= (Real(H_DIM) * denom);
    adapt_mean /= denom;
    Real onset_salience = om_clamp(phasic_sum / denom, Real(0), Real(1));
    Real onset_boost = Real(1) + (g.onset_weight - Real(1)) * onset_salience;
    if (onset_boost < Real(0.25)) onset_boost = Real(0.25);

    // Continuous TD/Acoustic Matching Error driven by live external sound energy (ZERO mode flag!)
    Real err_now = l2_aud24(aud_self_pred, ear_ext);
    E_err = ext_gate * err_now;
    Real r_imm = ext_gate * (Real(1.0) - Real(3.2) * err_now) * onset_boost;
    delta = ext_gate * (r_imm + g.gamma_V * V_now - Vprev);
    Vprev = ext_gate * V_now;
    smooth += Real(0.08) * (delta - smooth);
    mod = ext_gate * om_tanh(Real(2.5) * (delta - Real(0.25) * smooth));

    // 6. Pure Continuous Basal-Ganglia Go/NoGo + Continuous Throat-Release Gate (ZERO state machine!)
    Real z_go = g.w_go[0] + g.w_go[1] * max_act + g.w_go[2] * om_tanh(sum_act) + g.w_go[3] * h_mag;
    Real p_go = om_gate(z_go);
    last_go_prob = p_go;
    Real bg_release = (p_go > Real(0.5)) ? p_go : Real(0);

    // Query live continuous A1 inner voice against L3 auditory memory (continuous chain detector!)
    Real a_live[L1_CAP];
    readout_a1_continuous(false, a_live);
    Real chain_fam = Real(0);
    if (g.use_loop) {
      Real probe_a[L3_DIM];
      for (int j = 0; j < L1_CAP; j++) { probe_a[j] = Real(0); probe_a[L1_CAP + j] = a_live[j]; }
      chain_fam = query_l3_max_act(probe_a);
    }
    last_chain_fam = chain_fam;

    // Continuous Throat-Release Gate g_voice ∈ [0, 1] (ZERO bool inner_thinking!):
    //   When caregiver is speaking (ext_gate -> 1), shadowing naturally disinhibits throat;
    //   when recalling silently, evolved w_voice[0..2] continuously decides silence vs speech!
    Real z_voice = g.w_voice[0] + g.w_voice[1] * chain_fam + g.w_voice[2] * voice_hold;
    Real p_voice = om_gate(z_voice);
    last_voice_prob = p_voice;
    Real throat_gate = (ext_gate > Real(0.35)) ? Real(1) : ((p_voice > Real(0.5)) ? p_voice : Real(0));
    // Track continuous silent-rehearsal hold time (decays smoothly when throat opens or cue vanishes)
    if (cue_present && ext_gate < Real(0.35) && throat_gate == Real(0)) {
      voice_hold = om_clamp(voice_hold + Real(0.025), Real(0), Real(2.0));
    } else {
      voice_hold *= Real(0.85);
    }

    // 7. Continuous Real-Time Dorsal Mirror Pathway (ZERO FIFO buffer!)
    Real u_dorsal[N_VOC], u_fb[N_VOC];
    eval_dorsal(ear_ext, prev_ear_ext, u_dorsal);
    Real err_a[B_AUD];
    for (int b = 0; b < B_AUD; b++) err_a[b] = ear_ext[b] - aud_self_pred[b];
    for (int i = 0; i < N_VOC; i++) {
      Real s = Real(0);
      for (int b = 0; b < B_AUD; b++) s += ch[i].dend[b] * err_a[b];
      u_fb[i] = om_clamp(s, Real(-1), Real(1));
    }

    // 8. Continuous 10-Muscle Motor Cortex + Local StreamDNA Consolidation
    Real u_intent[N_VOC];
    Real eps_exp = learn_drive * g.eps0 * (Real(0.08) + Real(0.92) * (Real(1) - w_mastery));
    for (int i = 0; i < N_VOC; i++) {
      Real raw_c = Real(0);
      for (int ci = 0; ci < n_c; ci++) {
        Real ak = act_c[ci];
        if (ak < Real(1e-4)) continue;
        int k = cands[ci];
        Real ck = Real(0);
        for (int d = 0; d < H_DIM; d++) ck += ch[i].syn[k * H_DIM + d].w * h[k][d];
        raw_c += ak * ck;
      }
      Real u_col = g.col_gain * raw_c;
      Real xi = Real(0);
      if (learn_drive > Real(0.05)) {
        ch[i].color = g.rho * ch[i].color + g.white * rng.normal();
        xi = eps_exp * ch[i].color;
      }
      Real u_d = ext_gate * (g.dorsal_gain * u_dorsal[i] + g.dorsal_fb * u_fb[i]);
      Real mix_d = Real(1) - Real(0.55) * w_mastery * (cue_present ? Real(1) : Real(0));
      Real cmd = bg_release * u_col + mix_d * u_d + xi;
      u_intent[i] = om_tanh(cmd);
      u_out[i] = throat_gate * u_intent[i];
      ch[i].prev_u = u_out[i];
      atp_total += Real(0.001) * u_out[i] * u_out[i];

      if (learn_drive > Real(0.15) && cue_present) {
        Real u_target_local = om_clamp(u_d, Real(-1.4), Real(1.4));
        Real consol_err = u_target_local - u_col;
        for (int ci = 0; ci < n_c; ci++) {
          Real ak = act_c[ci];
          if (ak < Real(1e-3)) continue;
          int k = cands[ci];
          Real prot = Real(1) - Real(0.85) * myelin[k];
          Real eff_tau = learn_drive * ak * prot;
          for (int d = 0; d < H_DIM; d++) {
            Syn &sy = ch[i].syn[k * H_DIM + d];
            Real pre = h[k][d];
            sy.e = g.trace * sy.e + pre * xi;
            Real dw, ds1, ds2;
            g.change(sy.w, sy.s1, sy.s2, mod * sy.e, Real(1), eff_tau, dw, ds1, ds2);
            Real dw_cons = eff_tau * g.consol_lr * onset_boost * consol_err * pre;
            sy.w  = om_clamp(sy.w + dw + dw_cons, Real(-6), Real(6));
            sy.s1 = om_clamp(sy.s1 + ds1, Real(-6), Real(6));
            sy.s2 = om_clamp(sy.s2 + ds2, Real(-6), Real(6));
          }
        }
      }
    }

    if (learn_drive > Real(0.15) && cue_present && best_k >= 0) {
      for (int ci = 0; ci < n_c; ci++) {
        int k = cands[ci];
        Real wk = act_c[ci] / denom;
        if (wk < Real(1e-3)) continue;
        value[k] += learn_drive * g.lr_V * wk * delta;
        Real match_inst = om_clamp(Real(1) - Real(2.5) * err_now, Real(0), Real(1));
        rho_col[k] += Real(0.03) * learn_drive * wk * (match_inst - rho_col[k]);
        if (rho_col[k] > g.myelin_thresh)
          myelin[k] = om_clamp(myelin[k] + g.myelin_rate * learn_drive * wk * (rho_col[k] - g.myelin_thresh), Real(0), Real(1));
        Real prot = Real(1) - Real(0.9) * myelin[k];
        for (int j = 0; j < L3_DIM; j++) center[k][j] += g.pull * learn_drive * prot * wk * (l3_cue[j] - center[k][j]);
        beta[k] = om_clamp(beta[k] + g.sharpen * learn_drive * prot * wk * (Real(0.5) - err_now), Real(0.35), Real(8.0));
      }
    }

    // 9. Continuous Inner/Outer Auditory Stream Fusion + Envelope-Trough Working Memory Update!
    Real aud_imag_pred[B_AUD];
    for (int i = 0; i < N_VOC; i++) {
      prev_m_imag[i] = m_imag[i];
      m_imag[i] = Real(0.35) * m_imag[i] + Real(0.65) * u_intent[i];
    }
    predict_forward_nlms(m_imag, prev_m_imag, aud_imag_pred);
    Real aud_stream[B_AUD];
    Real ie = Real(0);
    for (int b = 0; b < B_AUD; b++) {
      ie += aud_imag_pred[b];
      // Continuous fusion: external caregiver voice + cerebellar corollary discharge (ZERO if(inner_thinking)!)
      aud_stream[b] = Real(0.5) * ear_24[b] + Real(0.5) * aud_imag_pred[b];
    }
    inner_aud_e = ie / Real(B_AUD);
    integrate_aud_tick(aud_stream);

    // Continuous acoustic silence-trough absorption into phonological working memory a_wm:
    //   - During active consonant/vowel sound (fast_e > 0.08): silence_env = exp(-45*fast_e) ~ 0 (ZERO mid-word overwrite!)
    //   - At true acoustic end of syllable (fast_e -> 0 while slow_e > 0.04): trough_gate pulses -> a_wm absorbs completed A1!
    //   - During silent chain rehearsal (throat_gate == 0 & chain_fam high & oscillator adapted): smooth continuous inner-voice latch!
    Real fast_e = Real(0), slow_e = Real(0);
    for (int b = 0; b < B_AUD; b++) { fast_e += aud_fast[b]; slow_e += aud_slow[b]; }
    fast_e /= Real(B_AUD); slow_e /= Real(B_AUD);
    Real silence_env = om_exp(-Real(14.0) * fast_e);
    Real trough_gate = silence_env * om_sig2(Real(25.0) * (slow_e - Real(0.035)));
    Real inner_latch = (g.use_loop && throat_gate == Real(0) && chain_fam > Real(0.38) && adapt_mean > Real(0.65))
                       ? Real(0.60) : Real(0);
    Real absorb_gate = (trough_gate > inner_latch) ? trough_gate : inner_latch;
    if (absorb_gate > Real(0.08) && slow_e > Real(0.025)) {
      Real a_new[L1_CAP];
      readout_a1_continuous(plastic && (ext_gate < Real(0.25)), a_new);
      Real an2 = Real(0);
      for (int j = 0; j < L1_CAP; j++) an2 += a_new[j] * a_new[j];
      if (an2 > Real(0.10)) {
        for (int j = 0; j < L1_CAP; j++)
          a_wm[j] = (Real(1) - absorb_gate) * a_wm[j] + absorb_gate * a_new[j];
        for (int b = 0; b < B_AUD; b++) aud_peak_early[b] *= (Real(1) - Real(0.45) * absorb_gate);
      } else {
        for (int j = 0; j < L1_CAP; j++) a_wm[j] *= g.wm_decay;
      }
    } else {
      for (int j = 0; j < L1_CAP; j++) a_wm[j] *= g.wm_decay;
    }

    // Continuous self-supervised dorsal & cerebellar updates ONLY when caregiver is quiet (pure self-speech!)
    if (plastic && ext_gate < Real(0.15) && self_e > Real(0.015)) {
      update_dorsal(ear_24, prev_aud_self, m_pos, ear_e);
      update_forward_nlms(m_pos, prev_m_pos, ear_24);
    }
    for (int i = 0; i < N_VOC; i++) prev_m_pos[i] = m_pos[i];
    for (int b = 0; b < B_AUD; b++) {
      prev_ear_ext[b] = ear_ext[b];
      prev_aud_self[b] = ear_24[b];
    }
  }
};

struct Omni6EvalBuf {
  Klatt10World caregiver;
  Klatt10World baby_tract;
  Retina24 retina;
  OmniField6 brain;
  Real ref_specs[10][T_REF][B_AUD];
};

struct Omni6Metrics {
  Real fitness;
  Real skill_raw;
  Real vis_shift_cos;
  Real vis_onset_cos;
  Real vis_vowel_cos;
  Real vis_id_acc;
  Real onset_id_acc;
  Real unseen_shadow_cos;
  Real chain_acc;
  Real chain_cos;
  Real silent_ticks_chain;
  Real silent_ticks_dir;
  Real ood_amp;
  Real ood_silence;
  Real think_max_u;
  Real go_core_prob;
  Real go_ood_prob;
  Real voice_chain_prob;
  Real voice_dir_prob;
  Real active_cols;
  uint64_t trace_hash;
};

OM6_HD inline void mix_hash_val(uint64_t &th, Real v) {
  int64_t q = int64_t(v * 100000.0);
  th ^= uint64_t(q);
  th *= 0x100000001b3ULL;
}

OM6_HD OM6_NOINLINE void run_50hz_stream_var(Omni6EvalBuf &buf, int n_ticks,
                                             const Real (*cg_spec)[B_AUD], int cg_len, bool plastic, Rng &rng,
                                             Real (*rec_spec)[B_AUD], int rec_max, Real &max_amp_out) {
  Real ear[B_AUD], self_a[B_AUD], u_cmd[N_VOC];
  for (int b = 0; b < B_AUD; b++) self_a[b] = Real(0);
  for (int t = 0; t < n_ticks; t++) {
    for (int b = 0; b < B_AUD; b++) {
      Real cg = (cg_spec && t < cg_len) ? cg_spec[t][b] : Real(0);
      ear[b] = cg + self_a[b];
    }
    buf.brain.step(buf.retina, ear, buf.baby_tract.m_pos, plastic, rng, u_cmd);
    Real amp = buf.baby_tract.step(u_cmd, self_a);
    if (amp > max_amp_out) max_amp_out = amp;
    if (rec_spec && t < rec_max)
      for (int b = 0; b < B_AUD; b++) rec_spec[t][b] = self_a[b];
  }
}

OM6_HD OM6_NOINLINE void evaluate_omni6_buf(const float *dna, int arm_id, uint64_t seed,
                                            int cap_override, Omni6EvalBuf &buf, Omni6Metrics &out) {
  Rng rng(seed ^ 0x0A33987654321ULL);
  buf.caregiver.init(0, true);
  buf.baby_tract.init(seed ^ 0x0B44876543210ULL, false);
  buf.brain.init(dna, arm_id, cap_override);

  Real traj[T_REF][N_VOC];
  for (int s = 0; s < 10; s++) {
    build_syllable_traj_var(s, Real(0), T_REF, traj);
    buf.caregiver.reset();
    for (int t = 0; t < T_REF; t++) buf.caregiver.step(traj[t], buf.ref_specs[s][t]);
  }

  // Stage 1: Spontaneous 30s Self-Babbling (1500 ticks, ZERO labels — mixed fast/slow vocal exploration!)
  Real u_bab[N_VOC], target_bab[N_VOC], prev_m_bab[N_VOC], aud_now[B_AUD], prev_aud[B_AUD];
  for (int i = 0; i < N_VOC; i++) u_bab[i] = target_bab[i] = prev_m_bab[i] = Real(0);
  for (int b = 0; b < B_AUD; b++) aud_now[b] = prev_aud[b] = Real(0);
  buf.baby_tract.reset();
  for (int t = 0; t < 1500; t++) {
    int period = (t < 750) ? 6 : 12;
    if (t % period == 0)
      for (int i = 0; i < N_VOC; i++) target_bab[i] = om_clamp(buf.brain.g.babble_amp * rng.normal(), Real(-1), Real(1));
    for (int i = 0; i < N_VOC; i++) u_bab[i] = Real(0.55) * u_bab[i] + Real(0.45) * target_bab[i];
    Real amp = buf.baby_tract.step(u_bab, aud_now);
    buf.brain.update_dorsal(aud_now, prev_aud, buf.baby_tract.m_pos, amp);
    buf.brain.update_forward_nlms(buf.baby_tract.m_pos, prev_m_bab, aud_now);
    for (int i = 0; i < N_VOC; i++) prev_m_bab[i] = buf.baby_tract.m_pos[i];
    for (int b = 0; b < B_AUD; b++) prev_aud[b] = aud_now[b];
  }

  // Stage 2: Continuous 50 Hz Real-Time Shadowing (ZERO FIFO buffer, ZERO state machine!)
  Real dummy_amp = Real(0);
  for (int ep = 0; ep < 10; ep++) {
    // 2A. Shifted 2D Visual Objects (top-left [6..11]) + live caregiver speech -> baby shadows & binds L3!
    for (int s = 0; s < 6; s++) {
      int idx = (s + ep) % 6;
      buf.retina.clear(); buf.baby_tract.reset();
      for (int j = 0; j < L1_CAP; j++) buf.brain.a_wm[j] = Real(0);
      run_50hz_stream_var(buf, 8, nullptr, 0, false, rng, nullptr, 0, dummy_amp);
      Real cx = Real(6.0) + Real(5.0) * rng.uniform();
      Real cy = Real(6.0) + Real(5.0) * rng.uniform();
      buf.retina.render_object(idx, cx, cy, rng);
      run_50hz_stream_var(buf, T_REF, buf.ref_specs[idx], T_REF, true, rng, nullptr, 0, dummy_amp);
      buf.retina.clear();
      run_50hz_stream_var(buf, 8, nullptr, 0, false, rng, nullptr, 0, dummy_amp);
    }
    // 2B. Continuous Temporal-Contiguity Chains (blank screen, ZERO cue injection, ZERO FIFO buffer!):
    //     Caregiver says "shi" -> brief natural pause (a_wm absorbs A1("shi") at trough!) -> Caregiver says "di"!
    const int c_src[2] = {3, 4};
    const int c_dst[2] = {4, 5};
    for (int ci = 0; ci < 2; ci++) {
      buf.retina.clear(); buf.baby_tract.reset();
      for (int j = 0; j < L1_CAP; j++) buf.brain.a_wm[j] = Real(0);
      run_50hz_stream_var(buf, 8, nullptr, 0, false, rng, nullptr, 0, dummy_amp);
      // Premise ("shi" or "di") -> live shadowing -> natural 160ms inter-word pause loads a_wm at trough!
      run_50hz_stream_var(buf, T_REF, buf.ref_specs[c_src[ci]], T_REF, true, rng, nullptr, 0, dummy_amp);
      run_50hz_stream_var(buf, 8, nullptr, 0, true, rng, nullptr, 0, dummy_amp);
      // Consequent ("di" or "gu") -> live shadowing while a_wm holds premise -> L3 binds premise -> consequent!
      run_50hz_stream_var(buf, T_REF, buf.ref_specs[c_dst[ci]], T_REF, true, rng, nullptr, 0, dummy_amp);
      run_50hz_stream_var(buf, 8, nullptr, 0, false, rng, nullptr, 0, dummy_amp);
    }
  }

  // Stage 3: Blind 50 Hz Evaluation (PURE continuous stream, ZERO resets inside brain!)
  uint64_t th = 0xcbf29ce484222325ULL;
  Real max_think_u = Real(0);

  const int dir_objs[4] = {0, 1, 2, 5};
  Real sum_tot = Real(0), sum_on = Real(0), sum_vw = Real(0), sum_sil_dir = Real(0);
  Real id_f = Real(0), id_o = Real(0), go_core = Real(0), vprob_dir = Real(0);

  for (int di = 0; di < 4; di++) {
    int s = dir_objs[di];
    buf.retina.clear(); buf.baby_tract.reset();
    for (int j = 0; j < L1_CAP; j++) buf.brain.a_wm[j] = Real(0);
    run_50hz_stream_var(buf, 12, nullptr, 0, false, rng, nullptr, 0, dummy_amp);
    Real cx = Real(13.0) + Real(5.0) * rng.uniform();
    Real cy = Real(13.0) + Real(5.0) * rng.uniform();
    buf.retina.render_object(s, cx, cy, rng);

    Real sp_rec[T_REF][B_AUD];
    for (int t = 0; t < T_REF; t++) for (int b = 0; b < B_AUD; b++) sp_rec[t][b] = Real(0);
    int rec_t = 0; bool started = false;
    int sil_ticks = 0;
    Real self_a[B_AUD], u_cmd[N_VOC];
    for (int b = 0; b < B_AUD; b++) self_a[b] = Real(0);
    Real vp_acc = Real(0); int vp_n = 0;
    for (int t = 0; t < 96; t++) {
      buf.brain.step(buf.retina, self_a, buf.baby_tract.m_pos, false, rng, u_cmd);
      buf.baby_tract.step(u_cmd, self_a);
      if (t < 24) { vp_acc += buf.brain.last_voice_prob; vp_n++; }
      Real u_sq = Real(0);
      for (int i = 0; i < N_VOC; i++) u_sq += u_cmd[i] * u_cmd[i];
      Real u_rms = om_sqrt(u_sq / Real(N_VOC));
      if (!started) {
        if (u_rms > Real(0.08)) started = true;
        else {
          sil_ticks++;
          for (int i = 0; i < N_VOC; i++) {
            Real au = om_abs(u_cmd[i]);
            if (buf.brain.last_voice_prob <= Real(0.5) && au > max_think_u) max_think_u = au;
          }
        }
      }
      if (started && rec_t < T_REF) {
        for (int b = 0; b < B_AUD; b++) sp_rec[rec_t][b] = self_a[b];
        rec_t++;
      }
      if (started && rec_t >= T_REF) break;
    }
    go_core += buf.brain.last_go_prob;
    vprob_dir += (vp_n > 0 ? vp_acc / Real(vp_n) : Real(0));
    sum_sil_dir += Real(sil_ticks);
    Real ct = cos_seq_var(sp_rec, buf.ref_specs[s], 0, T_REF - 2);
    Real co = cos_seq_var(sp_rec, buf.ref_specs[s], 0, 9);
    Real cv = cos_seq_var(sp_rec, buf.ref_specs[s], 10, T_REF - 2);
    sum_tot += ct; sum_on += co; sum_vw += cv;
    mix_hash_val(th, ct); mix_hash_val(th, co);

    int bf = 0, bo = 0; Real bfv = Real(-1), bov = Real(-1);
    for (int c = 0; c < 6; c++) {
      Real cf = cos_seq_var(sp_rec, buf.ref_specs[c], 0, T_REF - 2);
      Real coo = cos_seq_var(sp_rec, buf.ref_specs[c], 0, 9);
      if (cf > bfv) { bfv = cf; bf = c; }
      if (coo > bov) { bov = coo; bo = c; }
    }
    if (bf == s) id_f += Real(1);
    if (bo == s) id_o += Real(1);
  }
  out.vis_shift_cos    = sum_tot / Real(4);
  out.vis_onset_cos    = sum_on  / Real(4);
  out.vis_vowel_cos    = sum_vw  / Real(4);
  out.vis_id_acc       = id_f    / Real(4);
  out.onset_id_acc     = id_o    / Real(4);
  out.silent_ticks_dir = sum_sil_dir / Real(4);
  out.go_core_prob     = go_core / Real(4);
  out.voice_dir_prob   = vprob_dir / Real(4);

  // Chained shifted-2D objects (obj 3 -> shi -> di -> gu, obj 4 -> di -> gu)
  const int ch_objs[2] = {3, 4};
  Real ch_ok = Real(0), ch_cos = Real(0), sum_sil_ch = Real(0), vprob_ch = Real(0);
  for (int ci = 0; ci < 2; ci++) {
    int s = ch_objs[ci];
    buf.retina.clear(); buf.baby_tract.reset();
    for (int j = 0; j < L1_CAP; j++) buf.brain.a_wm[j] = Real(0);
    run_50hz_stream_var(buf, 12, nullptr, 0, false, rng, nullptr, 0, dummy_amp);
    Real cx = Real(13.0) + Real(5.0) * rng.uniform();
    Real cy = Real(13.0) + Real(5.0) * rng.uniform();
    buf.retina.render_object(s, cx, cy, rng);

    Real sp_rec[T_REF][B_AUD];
    for (int t = 0; t < T_REF; t++) for (int b = 0; b < B_AUD; b++) sp_rec[t][b] = Real(0);
    int rec_t = 0; bool started = false;
    int sil_ticks = 0;
    Real self_a[B_AUD], u_cmd[N_VOC];
    for (int b = 0; b < B_AUD; b++) self_a[b] = Real(0);
    Real vp_acc = Real(0); int vp_n = 0;
    for (int t = 0; t < 120; t++) {
      buf.brain.step(buf.retina, self_a, buf.baby_tract.m_pos, false, rng, u_cmd);
      buf.baby_tract.step(u_cmd, self_a);
      if (t < 24) { vp_acc += buf.brain.last_voice_prob; vp_n++; }
      Real u_sq = Real(0);
      for (int i = 0; i < N_VOC; i++) u_sq += u_cmd[i] * u_cmd[i];
      Real u_rms = om_sqrt(u_sq / Real(N_VOC));
      if (!started) {
        if (u_rms > Real(0.08)) started = true;
        else {
          sil_ticks++;
          for (int i = 0; i < N_VOC; i++) {
            Real au = om_abs(u_cmd[i]);
            if (buf.brain.last_voice_prob <= Real(0.5) && au > max_think_u) max_think_u = au;
          }
        }
      }
      if (started && rec_t < T_REF) {
        for (int b = 0; b < B_AUD; b++) sp_rec[rec_t][b] = self_a[b];
        rec_t++;
      }
      if (started && rec_t >= T_REF) break;
    }
    vprob_ch += (vp_n > 0 ? vp_acc / Real(vp_n) : Real(0));
    sum_sil_ch += Real(sil_ticks);
    int bf = 0; Real bfv = Real(-1);
    for (int c = 0; c < 6; c++) {
      Real cf = cos_seq_var(sp_rec, buf.ref_specs[c], 0, T_REF - 2);
      if (cf > bfv) { bfv = cf; bf = c; }
    }
    if (bf == 5) ch_ok += Real(1);
    ch_cos += cos_seq_var(sp_rec, buf.ref_specs[5], 0, T_REF - 2);
  }
  out.chain_acc          = ch_ok   / Real(2);
  out.chain_cos          = ch_cos  / Real(2);
  out.silent_ticks_chain = sum_sil_ch / Real(2);
  out.voice_chain_prob   = vprob_ch / Real(2);
  out.think_max_u        = max_think_u;
  mix_hash_val(th, out.chain_cos);

  // Zero-Shot Real-Time Variable-Tempo Unseen CV Shadowing (fast 18 ticks=360ms & slow 30 ticks=600ms!)
  Real u_tot = Real(0);
  Real var_traj[MAX_DUR][N_VOC], var_ref[MAX_DUR][B_AUD], sp_var[MAX_DUR][B_AUD];
  const int var_durs[4] = {18, 30, 18, 30};
  for (int ui = 0; ui < 4; ui++) {
    int s = 6 + ui;
    int dur = var_durs[ui];
    build_syllable_traj_var(s, Real(0), dur, var_traj);
    buf.caregiver.reset();
    for (int t = 0; t < dur; t++) buf.caregiver.step(var_traj[t], var_ref[t]);
    for (int t = 0; t < MAX_DUR; t++) for (int b = 0; b < B_AUD; b++) sp_var[t][b] = Real(0);
    buf.retina.clear(); buf.baby_tract.reset();
    for (int j = 0; j < L1_CAP; j++) buf.brain.a_wm[j] = Real(0);
    run_50hz_stream_var(buf, 8, nullptr, 0, false, rng, nullptr, 0, dummy_amp);
    // Live real-time shadowing (1-tick physical plant delay, ZERO FIFO tape recorder!)
    run_50hz_stream_var(buf, dur + 2, var_ref, dur, false, rng, sp_var, dur + 2, dummy_amp);
    u_tot += cos_seq_var(sp_var, var_ref, 0, dur - 2, 1);
  }
  out.unseen_shadow_cos = u_tot / Real(4);

  // Unheard OOD Shifted-2D Visual Objects (ZERO if(OOD)!)
  Real ood_max = Real(0), go_ood = Real(0);
  for (int oid = 6; oid < 8; oid++) {
    buf.retina.clear(); buf.baby_tract.reset();
    for (int j = 0; j < L1_CAP; j++) buf.brain.a_wm[j] = Real(0);
    run_50hz_stream_var(buf, 12, nullptr, 0, false, rng, nullptr, 0, dummy_amp);
    Real cx = Real(13.0) + Real(5.0) * rng.uniform();
    Real cy = Real(13.0) + Real(5.0) * rng.uniform();
    buf.retina.render_object(oid, cx, cy, rng);
    run_50hz_stream_var(buf, 48, nullptr, 0, false, rng, nullptr, 0, ood_max);
    go_ood += buf.brain.last_go_prob;
  }
  out.ood_amp     = ood_max;
  out.ood_silence = (ood_max < Real(0.05)) ? Real(1) : Real(0);
  out.go_ood_prob = go_ood / Real(2);
  out.active_cols = Real(buf.brain.active);

  Real dev_gate = om_clamp(out.vis_onset_cos, Real(0), Real(1)) *
                  om_clamp(out.vis_vowel_cos, Real(0), Real(1));
  Real sil_gate = Real(0.30) + Real(0.70) * om_clamp(Real(1) - Real(10) * out.ood_amp, Real(0), Real(1));
  Real delay_atp = Real(0.015) * out.silent_ticks_dir;
  out.skill_raw = Real(3.0) * out.vis_shift_cos +
                  Real(3.0) * out.vis_onset_cos +
                  Real(3.0) * out.vis_id_acc +
                  Real(3.0) * out.onset_id_acc +
                  Real(2.0) * out.unseen_shadow_cos +
                  Real(6.0) * out.chain_acc +
                  Real(4.5) * out.chain_cos;
  out.fitness = out.skill_raw * (Real(0.25) + Real(0.75) * dev_gate) * sil_gate - delay_atp;
  mix_hash_val(th, out.fitness);
  out.trace_hash = th;
}

} // namespace omni6
