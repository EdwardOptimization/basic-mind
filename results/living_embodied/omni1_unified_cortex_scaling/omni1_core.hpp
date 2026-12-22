#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define OMNI_HD __host__ __device__
#define OMNI_NOINLINE __noinline__
#else
#define OMNI_HD
#define OMNI_NOINLINE
#endif

namespace omni1 {

#ifdef OMNI_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD   = 116;
constexpr int N_VOC   = 10;             // 10 continuous Klatt vocal-tract muscles
constexpr int B_AUD   = 24;             // 24-band Mel cochlea (100 Hz .. 7,200 Hz)
constexpr int D_FEAT  = 2 * B_AUD + 1;  // 49 local dorsal auditory-motor features
constexpr int IMG_S   = 24;             // 24x24 continuous RGB visual retina
constexpr int P_GRID  = 6;              // 6x6 = 36 densely overlapping 9x9 local retinal patches (stride=3!)
constexpr int N_PATCH = P_GRID * P_GRID;
constexpr int P_DIM   = 8;              // 8D local sensory patch vector (shared by Vision L1 & Audio L1!)
constexpr int L1_CAP  = 12;             // Homogeneous L1 OmniSheet width (12 V1 + 12 A1 = 24D L2->L3!)
constexpr int L3_DIM  = 2 * L1_CAP;     // 24D unified multimodal bus into L3 (ZERO modality tags!)
constexpr int H_DIM   = 4;              // 4-state multi-timescale articulatory oscillator
constexpr int T_SYL   = 24;             // 24 ticks = 480 ms per CV human syllable
constexpr int M_FWD   = 128;            // Self-babble cerebellar forward prototypes (m_pos -> 24-Mel)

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

OMNI_HD inline Real om_sqrt(Real x)  { return std::sqrt(x); }
OMNI_HD inline Real om_exp(Real x)   { return std::exp(x); }
OMNI_HD inline Real om_tanh(Real x)  { return std::tanh(x); }
OMNI_HD inline Real om_abs(Real x)   { return std::fabs(x); }
OMNI_HD inline Real om_log1p(Real x) { return std::log1p(x); }
OMNI_HD inline Real om_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
OMNI_HD inline Real om_soft(Real x)  { return x / om_sqrt(Real(1) + x * x); }
OMNI_HD inline Real om_gate(Real x)  { return Real(0.5) + Real(0.5) * om_tanh(x); }
OMNI_HD inline Real om_sig2(Real x)  { return Real(0.5) + Real(0.5) * om_tanh(Real(2) * x); }

struct Rng {
  uint64_t s;
  OMNI_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  OMNI_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  OMNI_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  OMNI_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return om_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

// Unified Zero-Switch Constant-Rate Omni-StreamDNA Genome (ALL <= 448 B = 112 float32!)
struct Gene {
  int arm;
  bool use_hier;   // Arm >= 1: unified homogeneous V1/A1 patch-invariant OmniSheetL1
  bool use_inner;  // Arm >= 2: autonomous internal cerebellar speech loop (ZERO external silent_think switch!)
  bool use_sparse; // Arm == 3: O(1) octant spatial-bucket SparseCortex scaling

  Real b[60];
  Real lr_V, gamma_V, eps0, theta_grow, myelin_rate, myelin_thresh, col_gain, babble_amp;
  Real W_h[H_DIM][H_DIM];
  Real U_h[H_DIM][2];
  Real U_phasic[2];
  Real alpha_h[H_DIM];
  Real dorsal_lr, dorsal_decay, dorsal_gain, dorsal_fb, consol_lr, onset_weight;

  // Homogeneous L1 OmniSheet genes (shared identically by Vision V1 & Hearing A1!)
  Real l1_theta, l1_beta, l1_pull, l1_gain;
  // Autonomous internal-thinking & motor-release genes (NO external mode flags!)
  Real fwd_lr, fwd_sharp, fwd_thresh, inner_gain, aud_cue_gain, vis_cue_gain, sil_thresh, think_thresh;

  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  OMNI_HD void load(const float *g, int arm_id) {
    arm = arm_id;
    use_hier   = (arm >= 1);
    use_inner  = (arm >= 2);
    use_sparse = (arm == 3);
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
    } else {
      l1_theta = Real(0.5); l1_beta = Real(2.0); l1_pull = Real(0.1); l1_gain = Real(1.0);
    }

    if (use_inner) {
      fwd_lr       = Real(0.05) + Real(0.35) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[104])));
      fwd_sharp    = Real(2.5)  + Real(12.5) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[105])));
      fwd_thresh   = Real(0.04) + Real(0.24) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[106])));
      inner_gain   = Real(0.60) + Real(1.20) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[107])));
      aud_cue_gain = Real(0.60) + Real(1.60) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[108])));
      vis_cue_gain = Real(0.60) + Real(1.60) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[109])));
      sil_thresh   = Real(0.16) + Real(0.44) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[110])));
      think_thresh = Real(0.18) + Real(0.55) * om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[111])));
    } else {
      fwd_lr = Real(0.1); fwd_sharp = Real(6.0); fwd_thresh = Real(0.15);
      inner_gain = Real(0); aud_cue_gain = Real(1.0); vis_cue_gain = Real(1.0);
      sil_thresh = Real(0.30); think_thresh = Real(0.99);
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

  OMNI_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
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

// =========================================================================
// 1. Real 24x24 Continuous RGB 2D Retina (50 Hz stream — dark when blank!)
// =========================================================================
struct Retina24 {
  Real img[IMG_S][IMG_S][3];

  OMNI_HD void clear() {
    for (int y = 0; y < IMG_S; y++)
      for (int x = 0; x < IMG_S; x++)
        img[y][x][0] = img[y][x][1] = img[y][x][2] = Real(0);
  }

  OMNI_HD OMNI_NOINLINE void render_object(int obj_id, Real cx, Real cy, Rng &rng, Real noise_sd = Real(0.025)) {
    const Real cols[8][3] = {
      {0.95, 0.12, 0.12}, // 0: Red Circle
      {0.12, 0.20, 0.95}, // 1: Blue Square
      {0.12, 0.90, 0.18}, // 2: Green Triangle
      {0.95, 0.88, 0.10}, // 3: Yellow H-Bar
      {0.10, 0.88, 0.92}, // 4: Cyan V-Bar
      {0.92, 0.12, 0.88}, // 5: Magenta X-Cross
      {0.95, 0.50, 0.08}, // 6: OOD Orange Ring
      {0.55, 0.15, 0.95}, // 7: OOD Purple Plus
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

  OMNI_HD OMNI_NOINLINE Real extract_patches(Real patches[N_PATCH][P_DIM], Real flat12[L1_CAP]) const {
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

// =========================================================================
// 2. Exact Parseval 24-Band Mel Analytical Klatt Vocal Tract Twin (cos=0.9524)
// =========================================================================
struct Klatt10World {
  Real Q[N_VOC][N_VOC];
  Real fc[B_AUD], bw_scale[B_AUD], g_spec[B_AUD], rad[B_AUD];
  Real cw[B_AUD], sw[B_AUD], c2w[B_AUD], s2w[B_AUD];
  Real h_nas[B_AUD], h_vb[B_AUD];
  Real m_pos[N_VOC];
  Real prev_closure;
  Real env[B_AUD];

  OMNI_HD inline Real res_mag_band(int b, Real a, Real br, Real cr) const {
    Real re = Real(1) - br * cw[b] - cr * c2w[b];
    Real im = br * sw[b] + cr * s2w[b];
    return a / om_sqrt(re * re + im * im + Real(1e-12));
  }

  OMNI_HD inline void res_coeffs(Real freq_hz, Real bw_hz, Real &a, Real &br, Real &cr) const {
    const Real pi = Real(3.14159265358979323846);
    Real r = om_exp(-pi * bw_hz / Real(16000));
    cr = -(r * r);
    br = Real(2) * r * std::cos(Real(2) * pi * freq_hz / Real(16000));
    a  = Real(1) - br - cr;
  }

  OMNI_HD OMNI_NOINLINE void init(uint64_t throat_seed, bool identity = false) {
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

  OMNI_HD inline void reset() {
    for (int i = 0; i < N_VOC; i++) m_pos[i] = Real(0);
    prev_closure = Real(0);
    for (int b = 0; b < B_AUD; b++) env[b] = Real(0);
  }

  OMNI_HD OMNI_NOINLINE Real step(const Real u_cmd[N_VOC], Real aud_out[B_AUD]) {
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

OMNI_HD OMNI_NOINLINE void build_syllable_traj(int syl_id, Real pitch_shift, Real traj[T_SYL][N_VOC]) {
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

  int c_end = 6, rel_end = c_end + (vot > 2 ? vot : 2);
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
      for (int i = 0; i < N_VOC; i++) traj[t][i] = Real(0);
    }
  }
}

OMNI_HD OMNI_NOINLINE void extract_audio_patches(const Real spec[T_SYL][B_AUD], Real patches[6][P_DIM]) {
  const int t_lo[2] = {0, 10};
  const int t_hi[2] = {9, 22};
  for (int tw = 0; tw < 2; tw++) {
    Real inv_t = Real(1) / Real(t_hi[tw] - t_lo[tw]);
    for (int sb = 0; sb < 3; sb++) {
      int pid = tw * 3 + sb;
      for (int j = 0; j < P_DIM; j++) {
        Real s = Real(0);
        for (int t = t_lo[tw]; t < t_hi[tw]; t++) s += spec[t][sb * 8 + j];
        patches[pid][j] = Real(2.8) * s * inv_t;
      }
    }
  }
}

OMNI_HD inline Real cos_seq(const Real a[T_SYL][B_AUD], const Real b[T_SYL][B_AUD], int t0, int t1) {
  Real d = Real(0), na = Real(0), nb = Real(0);
  for (int t = t0; t < t1; t++)
    for (int j = 0; j < B_AUD; j++) {
      d += a[t][j] * b[t][j]; na += a[t][j] * a[t][j]; nb += b[t][j] * b[t][j];
    }
  if (na < Real(1e-6) || nb < Real(1e-6)) return Real(0);
  return d / om_sqrt(na * nb);
}

OMNI_HD inline Real l2_aud24(const Real a[B_AUD], const Real b[B_AUD]) {
  Real s = Real(0);
  for (int j = 0; j < B_AUD; j++) { Real e = a[j] - b[j]; s += e * e; }
  return om_sqrt(s / Real(B_AUD));
}

// =========================================================================
// 3. UNIFIED HOMOGENEOUS L1 OmniSheet (IDENTICAL code for Vision V1 & Hearing A1!)
// =========================================================================
struct OmniSheetL1 {
  int active;
  Real center[L1_CAP][P_DIM];

  OMNI_HD void init() {
    active = 0;
    for (int k = 0; k < L1_CAP; k++)
      for (int j = 0; j < P_DIM; j++) center[k][j] = Real(0);
  }

  OMNI_HD OMNI_NOINLINE void forward_pool(const Real patches[][P_DIM], int n_patches,
                                          bool learn, const Gene &g, Real pooled_out[L1_CAP]) {
    for (int k = 0; k < L1_CAP; k++) pooled_out[k] = Real(0);
    for (int p = 0; p < n_patches; p++) {
      Real e2 = Real(0);
      for (int j = 0; j < P_DIM; j++) e2 += patches[p][j] * patches[p][j];
      if (e2 < Real(0.45)) continue;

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
// 4. ZERO-SWITCH 50 Hz CONSTANT-RATE Unified OmniBrain!
//    ONE single step(retina, ext_ear_24, self_ear_24, m_pos, plastic, rng, u_out)
//    ZERO has_vis, ZERO has_echo, ZERO is_onset, ZERO silent_think flags!
//    Cortex autonomously decides:
//      - sensory onset reset (pure visual/auditory novelty edge!)
//      - when to listen vs imitate vs recall vs stay silent (efference-copy + familiarity!)
//      - when to think silently inside its own head vs open mouth and speak (autonomous convergence gate!)
// =========================================================================
struct OmniBrain {
  Gene g;
  OmniSheetL1 sheet_v1;
  OmniSheetL1 sheet_a1;

  int cap, active, cooldown, fwd_active;
  Real fwd_u[M_FWD][N_VOC];
  Real fwd_a[M_FWD][B_AUD];

  int bucket_cnt[BUCKET_N];
  int bucket_cols[BUCKET_N][B_SLOTS];

  Real center[K_MAX][L3_DIM];
  Real beta[K_MAX];
  Real value[K_MAX], rho_col[K_MAX], myelin[K_MAX], adapt_a[K_MAX];
  Real h[K_MAX][H_DIM];

  // Continuous 50 Hz internal cortical state (NO external mode flags!)
  Real prev_v_cue[L1_CAP];
  Real held_a_cue[L1_CAP];        // Sustained auditory perception from last heard/imagined syllable
  Real echo_ring[T_SYL][B_AUD];   // Biological 480 ms phonological loop buffer
  int  ring_len;                  // Auto-counted ticks of active external sound
  int  phase_tick;                // Internal autonomous utterance phase (reset by sensory ON-cell!)
  bool speaking_cycle;            // Cortex's own internal speech-execution state
  bool echo_imitate_mode;         // Cortex's own flag: fresh caregiver utterance waiting in echo_ring
  bool inner_thinking;            // Cortex's own internal silent-thinking state (u_out == 0.0!)
  int  inner_hops_done;           // Autonomous inner-thought cycle counter (prevents infinite loops)
  Real imag_spec[T_SYL][B_AUD];   // Internal self-imagined 24-Mel spectrogram (from cerebellar forward model)
  Real m_imag[N_VOC];             // Internal imagined muscle trajectory during silent thought
  Real prev_aud_self[B_AUD], prev_aud_echo[B_AUD];

  Real smooth, Vprev, delta, E_err, mod;
  Real total_act, weighted_mastery, g_fam_last, atp_total;
  Real last_think_u;              // Audited overt |u| while cortex is internally thinking!
  VocalChannel ch[N_VOC];

  OMNI_HD inline int octant_bucket(const Real f[L3_DIM]) const {
    int code = 0;
#ifdef __CUDA_ARCH__
    for (int j = 0; j < 4; j++) if (f[j] + f[j + 12] >= Real(0.45)) code |= (1 << j);
#else
    for (int j = 0; j < 8; j++) if (f[j] + f[j + 12] >= Real(0.45)) code |= (1 << j);
#endif
    return code & (BUCKET_N - 1);
  }

  OMNI_HD inline void index_column(int col_idx, const Real f[L3_DIM]) {
    int b0 = octant_bucket(f);
    if (bucket_cnt[b0] < B_SLOTS) bucket_cols[b0][bucket_cnt[b0]++] = col_idx;
  }

  OMNI_HD inline int gather_candidates(const Real f[L3_DIM], int cand_out[128]) const {
    if (!g.use_sparse || active <= 64) {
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

  OMNI_HD void init(const float *dna, int arm_id, int capacity = 32) {
    g.load(dna, arm_id);
    sheet_v1.init();
    sheet_a1.init();
    cap = capacity > K_MAX ? K_MAX : capacity;
    active = 0; cooldown = 0; fwd_active = 0;
    ring_len = 0; phase_tick = 0;
    speaking_cycle = false; echo_imitate_mode = false;
    inner_thinking = false; inner_hops_done = 0;
    smooth = Vprev = delta = E_err = mod = Real(0);
    total_act = weighted_mastery = g_fam_last = atp_total = last_think_u = Real(0);
    for (int b = 0; b < BUCKET_N; b++) bucket_cnt[b] = 0;
    for (int j = 0; j < L1_CAP; j++) prev_v_cue[j] = held_a_cue[j] = Real(0);
    for (int t = 0; t < T_SYL; t++)
      for (int b = 0; b < B_AUD; b++) echo_ring[t][b] = imag_spec[t][b] = Real(0);
    for (int i = 0; i < N_VOC; i++) m_imag[i] = Real(0);
    for (int m = 0; m < M_FWD; m++) {
      for (int i = 0; i < N_VOC; i++) fwd_u[m][i] = Real(0);
      for (int b = 0; b < B_AUD; b++) fwd_a[m][b] = Real(0);
    }
    for (int b = 0; b < B_AUD; b++) prev_aud_self[b] = prev_aud_echo[b] = Real(0);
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

  OMNI_HD inline void internal_reset_phase() {
    phase_tick = 0;
    for (int k = 0; k < active; k++) {
      adapt_a[k] = Real(0);
      for (int d = 0; d < H_DIM; d++) h[k][d] = Real(0);
    }
    for (int b = 0; b < B_AUD; b++) prev_aud_self[b] = prev_aud_echo[b] = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      ch[i].prev_u = Real(0);
      m_imag[i] = Real(0);
      int lim = H_DIM * active;
      for (int j = 0; j < lim; j++) { ch[i].syn[j].e = Real(0); ch[i].syn[j].lag = Real(0); }
    }
    Vprev = Real(0);
  }

  OMNI_HD OMNI_NOINLINE void update_forward(const Real m_pos[N_VOC], const Real aud_now[B_AUD], Real amp) {
    if (!g.use_inner || amp < Real(0.01)) return;
    int best_m = -1; Real best_d2 = Real(1e9);
    for (int m = 0; m < fwd_active; m++) {
      Real d2 = Real(0);
      for (int i = 0; i < N_VOC; i++) { Real df = m_pos[i] - fwd_u[m][i]; d2 += df * df; }
      if (d2 < best_d2) { best_d2 = d2; best_m = m; }
    }
    if (fwd_active < M_FWD && (fwd_active == 0 || best_d2 > g.fwd_thresh * Real(N_VOC))) {
      int nm = fwd_active++;
      for (int i = 0; i < N_VOC; i++) fwd_u[nm][i] = m_pos[i];
      for (int b = 0; b < B_AUD; b++) fwd_a[nm][b] = aud_now[b];
    } else if (best_m >= 0) {
      for (int i = 0; i < N_VOC; i++) fwd_u[best_m][i] += g.fwd_lr * (m_pos[i] - fwd_u[best_m][i]);
      for (int b = 0; b < B_AUD; b++) fwd_a[best_m][b] += g.fwd_lr * (aud_now[b] - fwd_a[best_m][b]);
    }
  }

  OMNI_HD OMNI_NOINLINE void predict_forward(const Real m_pos[N_VOC], Real aud_pred[B_AUD]) const {
    for (int b = 0; b < B_AUD; b++) aud_pred[b] = Real(0);
    if (fwd_active == 0) return;
    Real m_sq = Real(0);
    for (int i = 0; i < N_VOC; i++) m_sq += m_pos[i] * m_pos[i];
    if (om_sqrt(m_sq / Real(N_VOC)) < Real(0.08)) return;
    Real wsum = Real(0);
    for (int m = 0; m < fwd_active; m++) {
      Real d2 = Real(0);
      for (int i = 0; i < N_VOC; i++) { Real df = m_pos[i] - fwd_u[m][i]; d2 += df * df; }
      Real w = om_exp(-g.fwd_sharp * d2 / Real(N_VOC));
      wsum += w;
      for (int b = 0; b < B_AUD; b++) aud_pred[b] += w * fwd_a[m][b];
    }
    Real inv = Real(1) / (wsum + Real(1e-6));
    for (int b = 0; b < B_AUD; b++) aud_pred[b] *= inv;
  }

  OMNI_HD OMNI_NOINLINE void update_dorsal(const Real aud_now[B_AUD], const Real prev_a[B_AUD],
                                           const Real m_pos_now[N_VOC], Real amp) {
    if (amp < Real(0.008)) return;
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
      for (int j = 0; j < D_FEAT; j++)
        ch[i].dend[j] = om_clamp(ch[i].dend[j] * dec + step * err * feat[j], Real(-8), Real(8));
    }
  }

  OMNI_HD OMNI_NOINLINE void eval_dorsal(const Real target_a[B_AUD], const Real prev_t[B_AUD],
                                         Real u_dorsal[N_VOC]) const {
    Real feat[D_FEAT];
    for (int b = 0; b < B_AUD; b++) {
      feat[b] = target_a[b];
      feat[B_AUD + b] = target_a[b] - prev_t[b];
    }
    feat[2 * B_AUD] = Real(1);
    for (int i = 0; i < N_VOC; i++) {
      Real s = Real(0);
      for (int j = 0; j < D_FEAT; j++) s += ch[i].dend[j] * feat[j];
      u_dorsal[i] = om_clamp(s, Real(-1.5), Real(1.5));
    }
  }

  OMNI_HD OMNI_NOINLINE void compute_a1_from_spec(const Real spec[T_SYL][B_AUD], bool learn, Real out_a[L1_CAP]) {
    Real apatches[6][P_DIM];
    extract_audio_patches(spec, apatches);
    if (g.use_hier) {
      sheet_a1.forward_pool(apatches, 6, learn, g, out_a);
      for (int j = 0; j < L1_CAP; j++) out_a[j] *= g.aud_cue_gain;
    } else {
      for (int j = 0; j < L1_CAP; j++) {
        Real s = Real(0);
        for (int t = 0; t < T_SYL - 2; t++) s += spec[t][j * 2] + spec[t][j * 2 + 1];
        out_a[j] = g.aud_cue_gain * Real(1.8 / 22.0) * s;
      }
    }
  }

  // Query L3 max familiarity on a candidate 24D multimodal cue (purely internal cortex check!)
  OMNI_HD OMNI_NOINLINE Real query_l3_max_act(const Real l3_cue[L3_DIM]) const {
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
  // THE SINGLE UNIFIED 50 Hz CONSTANT-RATE CORTEX STEP!
  //   Inputs arrive every 20 ms unconditionally:
  //     retina     : 24x24x3 continuous RGB frame (dark if blank)
  //     ear_24     : 24-band Mel cochlea signal arriving at the ear (caregiver + own voice)
  //     m_pos      : 10D continuous vocal proprioception
  //   ZERO external mode switches (NO has_vis, NO has_echo, NO is_onset, NO silent_think)!
  //   The cortex itself decides when to listen, when to imitate, when to think silently,
  //   and when to open its mouth and speak!
  // =========================================================================
  OMNI_HD OMNI_NOINLINE void step(const Retina24 &retina, const Real ear_24[B_AUD],
                                  const Real m_pos[N_VOC], bool plastic, Rng &rng,
                                  Real u_out[N_VOC]) {
    // 1. Constant-rate Retina -> V1 OmniSheet (every 20 ms!)
    Real patches[N_PATCH][P_DIM], flat12[L1_CAP], v_cue[L1_CAP];
    Real vis_lum = retina.extract_patches(patches, flat12);
    if (vis_lum > Real(0.015)) {
      if (g.use_hier) {
        sheet_v1.forward_pool(patches, N_PATCH, plastic, g, v_cue);
        for (int j = 0; j < L1_CAP; j++) v_cue[j] *= g.vis_cue_gain;
      } else {
        for (int j = 0; j < L1_CAP; j++) v_cue[j] = g.vis_cue_gain * flat12[j];
      }
    } else {
      for (int j = 0; j < L1_CAP; j++) v_cue[j] = Real(0);
    }

    // Detect visual ON-cell novelty (purely local change in V1 population!)
    Real vis_diff2 = Real(0), vis_norm2 = Real(0);
    for (int j = 0; j < L1_CAP; j++) {
      Real d = v_cue[j] - prev_v_cue[j];
      vis_diff2 += d * d;
      vis_norm2 += v_cue[j] * v_cue[j];
      prev_v_cue[j] = v_cue[j];
    }

    // 2. Constant-rate Ear + Efference-Copy Self-Cancellation (turns-taking without external flags!)
    //    When baby's own vocal tract is resting (||m_pos|| < 0.08), incoming ear_24 is EXTERNAL speech!
    Real m_sq = Real(0), ear_e = Real(0);
    for (int i = 0; i < N_VOC; i++) m_sq += m_pos[i] * m_pos[i];
    for (int b = 0; b < B_AUD; b++) ear_e += ear_24[b];
    ear_e /= Real(B_AUD);
    bool self_quiet = (om_sqrt(m_sq / Real(N_VOC)) < Real(0.08));
    bool ext_sound_now = self_quiet && (ear_e > Real(0.018));

    // If external caregiver is speaking right now -> listen quietly & stream into 480 ms echo_ring!
    if (ext_sound_now && !speaking_cycle) {
      if (ring_len < T_SYL) {
        for (int b = 0; b < B_AUD; b++) echo_ring[ring_len][b] = ear_24[b];
        ring_len++;
      }
      // Natural biological turn-taking: stay quiet while caregiver is speaking!
      for (int i = 0; i < N_VOC; i++) u_out[i] = Real(0);
      return;
    }

    // Caregiver just finished a syllable (silence gap after active sound in echo_ring)!
    if (!ext_sound_now && ring_len >= 12 && !speaking_cycle) {
      // Pad remaining echo_ring slots if slightly shorter than T_SYL
      for (int t = ring_len; t < T_SYL; t++)
        for (int b = 0; b < B_AUD; b++) echo_ring[t][b] = Real(0);
      ring_len = 0;
      // Cortex autonomously decides: imitate/consolidate this freshly heard syllable!
      echo_imitate_mode = true;
      speaking_cycle = true;
      inner_thinking = false;
      inner_hops_done = 0;
      internal_reset_phase();
    } else if (!speaking_cycle && vis_diff2 > Real(0.18) && vis_norm2 > Real(0.15)) {
      // A new visual object just appeared on the retina (with no caregiver audio)!
      // Clear stale auditory cue & let cortex autonomously decide: think silently OR speak!
      for (int j = 0; j < L1_CAP; j++) held_a_cue[j] = Real(0);
      echo_imitate_mode = false;
      speaking_cycle = true;
      inner_hops_done = 0;
      // Autonomous check: if use_inner, begin an internal thought pass if this concept has downstream chain!
      // Wait: how does the cortex know whether to think silently FIRST before speaking?
      // Look! On the very first thought pass, we check if the imagined output activates a downstream A1->L3 column
      // above `think_thresh`! If it DOES, keep thinking silently (u_out == 0.0!) until it reaches a terminal
      // concept that has NO further downstream chain (max_act_next < think_thresh), then release mouth & speak!
      inner_thinking = g.use_inner;
      internal_reset_phase();
    }

    // If neither external sound nor active speaking/thinking cycle -> resting silence!
    if (!speaking_cycle) {
      for (int i = 0; i < N_VOC; i++) u_out[i] = Real(0);
      return;
    }

    // 3. Build the unified 24D multimodal L3 cue [v_cue (0..11), held_a_cue (12..23)]!
    //    Notice: during pure visual onset, held_a_cue = 0; during inner thinking hops, held_a_cue takes over!
    Real l3_cue[L3_DIM];
    Real a_norm2 = Real(0);
    for (int j = 0; j < L1_CAP; j++) a_norm2 += held_a_cue[j] * held_a_cue[j];
    bool use_a_bus = (a_norm2 > Real(0.10));
    for (int j = 0; j < L1_CAP; j++) {
      l3_cue[j]          = use_a_bus ? Real(0) : v_cue[j];
      l3_cue[L1_CAP + j] = use_a_bus ? held_a_cue[j] : Real(0);
    }
    bool cue_present = (vis_norm2 > Real(0.10)) || use_a_bus;
    bool learn_now = plastic && echo_imitate_mode;
    bool is_onset = (phase_tick < 9);
    const Real *echo_t = echo_ring[phase_tick < T_SYL ? phase_tick : T_SYL - 1];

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
      if (learn_now && active < cap && cooldown == 0 && (active == 0 || max_act < g.theta_grow)) {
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

    total_act = sum_act;
    Real denom = sum_act + Real(1e-6);
    Real V_now = Real(0), w_mastery = Real(0);
    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real wk = act_c[ci] / denom;
      V_now += wk * value[k];
      w_mastery += wk * rho_col[k];
    }
    weighted_mastery = w_mastery;
    Real g_fam = om_gate(Real(10) * (max_act - g.sil_thresh));
    g_fam_last = g_fam;

    // If OOD unheard object during autonomous recall -> relax immediately (100% honest silence!)
    if (!echo_imitate_mode && cue_present && max_act < g.sil_thresh * Real(0.85)) {
      for (int i = 0; i < N_VOC; i++) u_out[i] = Real(0);
      phase_tick++;
      if (phase_tick >= T_SYL) { speaking_cycle = false; inner_thinking = false; }
      return;
    }

    // 5. Neuromodulation & 4-state E/I Articulatory Oscillator
    if (echo_imitate_mode) {
      Real err_now = l2_aud24(ear_24, echo_t);
      E_err = err_now;
      Real r_imm = Real(1.0) - Real(3.2) * err_now;
      if (is_onset) r_imm *= g.onset_weight;
      delta = r_imm + g.gamma_V * V_now - Vprev;
      Vprev = V_now;
      smooth += Real(0.08) * (delta - smooth);
      mod = om_tanh(Real(2.5) * (delta - Real(0.25) * smooth));
    } else {
      E_err = delta = mod = Real(0);
    }

    for (int ci = 0; ci < n_c; ci++) {
      int k = cands[ci];
      Real ak = act_c[ci];
      if (ak < Real(1e-4)) {
        for (int d = 0; d < H_DIM; d++) h[k][d] *= Real(0.85);
        continue;
      }
      Real phasic = ak - adapt_a[k];
      if (phasic < Real(0)) phasic = Real(0);
      adapt_a[k] += Real(0.14) * (ak - adapt_a[k]);
      Real prev_h[H_DIM];
      for (int d = 0; d < H_DIM; d++) prev_h[d] = h[k][d];
      for (int r = 0; r < H_DIM; r++) {
        Real s = g.U_h[r][0] * ak + g.U_h[r][1] * ear_e;
        if (r < 2) s += g.U_phasic[r] * phasic;
        for (int c = 0; c < H_DIM; c++) s += g.W_h[r][c] * prev_h[c];
        h[k][r] = (Real(1) - g.alpha_h[r]) * prev_h[r] + g.alpha_h[r] * om_tanh(s);
      }
    }

    // 6. Local Dorsal Auditory-Motor Mirror Stream
    Real u_dorsal[N_VOC], u_fb[N_VOC];
    if (echo_imitate_mode) {
      eval_dorsal(echo_t, prev_aud_echo, u_dorsal);
      Real err_a[B_AUD];
      for (int b = 0; b < B_AUD; b++) err_a[b] = echo_t[b] - ear_24[b];
      for (int i = 0; i < N_VOC; i++) {
        Real s = Real(0);
        for (int b = 0; b < B_AUD; b++) s += ch[i].dend[b] * err_a[b];
        u_fb[i] = om_clamp(s, Real(-1), Real(1));
      }
    } else {
      for (int i = 0; i < N_VOC; i++) { u_dorsal[i] = Real(0); u_fb[i] = Real(0); }
    }

    // 7. Motor Assembly + Autonomous Silent Thinking vs Overt Speaking!
    Real u_imag_now[N_VOC];
    Real eps_exp = learn_now ? (g.eps0 * (Real(0.08) + Real(0.92) * (Real(1) - w_mastery))) : Real(0);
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
      if (learn_now) {
        ch[i].color = g.rho * ch[i].color + g.white * rng.normal();
        xi = eps_exp * ch[i].color;
      }
      Real cmd = Real(0);
      if (!cue_present && echo_imitate_mode) {
        // Pure zero-shot auditory echo (unseen CV!)
        cmd = g.dorsal_gain * u_dorsal[i] + g.dorsal_fb * u_fb[i];
      } else if (cue_present && echo_imitate_mode) {
        Real mix_d = Real(1) - Real(0.55) * w_mastery;
        cmd = u_col + mix_d * (g.dorsal_gain * u_dorsal[i] + g.dorsal_fb * u_fb[i]) + xi;
      } else if (cue_present) {
        cmd = g_fam * (inner_thinking ? g.inner_gain * u_col : u_col);
      }
      Real u_val = om_tanh(cmd);
      u_imag_now[i] = u_val;
      u_out[i] = inner_thinking ? Real(0) : u_val;
      if (inner_thinking) {
        Real au = om_abs(u_out[i]);
        if (au > last_think_u) last_think_u = au;
      }
      ch[i].prev_u = u_out[i];
      atp_total += Real(0.001) * u_out[i] * u_out[i];

      if (learn_now && cue_present) {
        Real u_target_local = om_clamp(g.dorsal_gain * u_dorsal[i] + g.dorsal_fb * u_fb[i], Real(-1.4), Real(1.4));
        Real consol_err = u_target_local - u_col;
        Real onset_boost = is_onset ? g.onset_weight : Real(1);
        for (int ci = 0; ci < n_c; ci++) {
          Real ak = act_c[ci];
          if (ak < Real(1e-3)) continue;
          int k = cands[ci];
          Real prot = Real(1) - Real(0.85) * myelin[k];
          Real eff_tau = ak * prot;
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

    // 8. Column consolidation & cerebellar forward self-imagination
    if (learn_now && cue_present && best_k >= 0) {
      for (int ci = 0; ci < n_c; ci++) {
        int k = cands[ci];
        Real wk = act_c[ci] / denom;
        if (wk < Real(1e-3)) continue;
        value[k] += g.lr_V * wk * delta;
        Real match_inst = om_clamp(Real(1) - Real(2.5) * E_err, Real(0), Real(1));
        rho_col[k] += Real(0.03) * wk * (match_inst - rho_col[k]);
        if (rho_col[k] > g.myelin_thresh)
          myelin[k] = om_clamp(myelin[k] + g.myelin_rate * wk * (rho_col[k] - g.myelin_thresh), Real(0), Real(1));
        Real prot = Real(1) - Real(0.9) * myelin[k];
        for (int j = 0; j < L3_DIM; j++) center[k][j] += g.pull * prot * wk * (l3_cue[j] - center[k][j]);
        beta[k] = om_clamp(beta[k] + g.sharpen * prot * wk * (Real(0.5) - E_err), Real(0.35), Real(8.0));
      }
    }

    if (inner_thinking && phase_tick < T_SYL) {
      for (int i = 0; i < N_VOC; i++)
        m_imag[i] = Real(0.35) * m_imag[i] + Real(0.65) * u_imag_now[i];
      predict_forward(m_imag, imag_spec[phase_tick]);
    }
    if (plastic && !inner_thinking) {
      update_dorsal(ear_24, prev_aud_self, m_pos, ear_e);
      update_forward(m_pos, ear_24, ear_e);
    }
    for (int b = 0; b < B_AUD; b++) {
      prev_aud_self[b] = ear_24[b];
      if (echo_imitate_mode) prev_aud_echo[b] = echo_t[b];
    }

    // 9. Autonomous End-of-Syllable Transition (Cortex decides: keep thinking silently OR speak aloud OR finish!)
    phase_tick++;
    if (phase_tick >= T_SYL) {
      if (inner_thinking) {
        // Feed self-imagined 24-Mel syllable through IDENTICAL A1 OmniSheet!
        Real next_a[L1_CAP];
        compute_a1_from_spec(imag_spec, false, next_a);
        Real probe_cue[L3_DIM];
        for (int j = 0; j < L1_CAP; j++) { probe_cue[j] = Real(0); probe_cue[L1_CAP + j] = next_a[j]; }
        Real next_fam = query_l3_max_act(probe_cue);
        // AUTONOMOUS HALTING RULE (ZERO external hop-count or silent_think switch!):
        //   If self-imagined syllable activates a learned downstream association (next_fam >= think_thresh)
        //   and hasn't exceeded max physiological WM span (4), continue thinking silently!
        //   Otherwise, the thought has reached its terminal answer -> release vocal tract and SPEAK ALOUD!
        if (next_fam >= g.think_thresh && inner_hops_done < 4) {
          for (int j = 0; j < L1_CAP; j++) held_a_cue[j] = next_a[j];
          inner_hops_done++;
          internal_reset_phase();
        } else {
          // Terminal answer reached! Keep current cue (held_a_cue or v_cue), turn off silent inhibition, SPEAK!
          inner_thinking = false;
          internal_reset_phase();
        }
      } else {
        // Finished overt utterance!
        speaking_cycle = false;
        echo_imitate_mode = false;
        // If we just spoke after listening to a caregiver audio-only prompt, hold its A1 code briefly for chain learning
      }
    }
  }
};

struct Omni1EvalBuf {
  Klatt10World caregiver;
  Klatt10World baby_tract;
  Retina24 retina;
  OmniBrain brain;
  Real ref_specs[10][T_SYL][B_AUD];
  Real spoken_specs[6][T_SYL][B_AUD];
};

struct Omni1Metrics {
  Real fitness;
  Real skill_raw;
  Real vis_shift_cos;
  Real vis_onset_cos;
  Real vis_vowel_cos;
  Real vis_id_acc;
  Real onset_id_acc;
  Real unseen_echo_cos;
  Real chain_acc;      // Autonomous multi-hop chain arrival accuracy (ZERO hop-count hint!)
  Real chain_cos;      // Acoustic cosine of autonomously spoken terminal answer!
  Real chain_hops;     // Emergent autonomous silent-thinking steps on chains vs direct objects!
  Real direct_hops;    // Emergent silent-thinking steps on direct (non-chained) objects!
  Real ood_amp;
  Real ood_silence;
  Real think_max_u;
  Real active_cols;
  uint64_t trace_hash;
};

OMNI_HD inline void mix_hash_val(uint64_t &th, Real v) {
  int64_t q = int64_t(v * 100000.0);
  th ^= uint64_t(q);
  th *= 0x100000001b3ULL;
}

// Helper: tick the continuous 50 Hz world for `n_ticks` with optional caregiver audio stream!
OMNI_HD OMNI_NOINLINE void run_50hz_stream(Omni1EvalBuf &buf, int n_ticks,
                                           const Real (*cg_spec)[B_AUD], bool plastic, Rng &rng,
                                           Real (*rec_spec)[B_AUD], Real &max_amp_out) {
  Real ear[B_AUD], self_a[B_AUD], u_cmd[N_VOC];
  for (int b = 0; b < B_AUD; b++) self_a[b] = Real(0);
  for (int t = 0; t < n_ticks; t++) {
    for (int b = 0; b < B_AUD; b++) {
      Real cg = (cg_spec && t < T_SYL) ? cg_spec[t][b] : Real(0);
      ear[b] = cg + self_a[b]; // Real physics: ONE ear receives caregiver + own voice!
    }
    buf.brain.step(buf.retina, ear, buf.baby_tract.m_pos, plastic, rng, u_cmd);
    Real amp = buf.baby_tract.step(u_cmd, self_a);
    if (amp > max_amp_out) max_amp_out = amp;
    if (rec_spec && t < T_SYL)
      for (int b = 0; b < B_AUD; b++) rec_spec[t][b] = self_a[b];
  }
}

OMNI_HD OMNI_NOINLINE void evaluate_omni1_buf(const float *dna, int arm_id, uint64_t seed,
                                              int cap_override, Omni1EvalBuf &buf, Omni1Metrics &out) {
  Rng rng(seed ^ 0x0A11987654321ULL);
  buf.caregiver.init(0, true);
  buf.baby_tract.init(seed ^ 0x0B22876543210ULL, false); // Random 10x10 orthogonal baby throat!
  int cap_use = (arm_id == 2 && cap_override > 12) ? 12 : cap_override;
  buf.brain.init(dna, arm_id, cap_use);

  // 1. Caregiver canonical 24x24 Mel spectrograms (6 core + 4 unseen CV)
  Real traj[T_SYL][N_VOC];
  for (int s = 0; s < 10; s++) {
    build_syllable_traj(s, Real(0), traj);
    buf.caregiver.reset();
    for (int t = 0; t < T_SYL; t++) buf.caregiver.step(traj[t], buf.ref_specs[s][t]);
  }

  // 2. Stage 1 — Spontaneous 10s Self-Babbling (500 ticks, ZERO labels!)
  Real u_bab[N_VOC], target_bab[N_VOC], aud_now[B_AUD], prev_aud[B_AUD];
  for (int i = 0; i < N_VOC; i++) u_bab[i] = target_bab[i] = Real(0);
  for (int b = 0; b < B_AUD; b++) aud_now[b] = prev_aud[b] = Real(0);
  buf.baby_tract.reset();
  for (int t = 0; t < 500; t++) {
    if (t % 6 == 0)
      for (int i = 0; i < N_VOC; i++) target_bab[i] = om_clamp(buf.brain.g.babble_amp * rng.normal(), Real(-1), Real(1));
    for (int i = 0; i < N_VOC; i++) u_bab[i] = Real(0.55) * u_bab[i] + Real(0.45) * target_bab[i];
    Real amp = buf.baby_tract.step(u_bab, aud_now);
    buf.brain.update_dorsal(aud_now, prev_aud, buf.baby_tract.m_pos, amp);
    buf.brain.update_forward(buf.baby_tract.m_pos, aud_now, amp);
    for (int b = 0; b < B_AUD; b++) prev_aud[b] = aud_now[b];
  }

  // 3. Stage 2 — Pure 50 Hz Constant-Rate Interactive Caregiver Experience!
  //    - 3 Direct Terminal Objects: obj 0 -> "ma"(0), obj 1 -> "pa"(1), obj 2 -> "sa"(2) (NO downstream chain!)
  //    - 3 Chained Objects:
  //        obj 3 -> "shi"(3), and "shi"(3) -> "di"(4) -> "gu"(5) (terminal "gu"!)
  //        obj 4 -> "di"(4),  and "di"(4)  -> "gu"(5)           (1-hop to "gu"!)
  //        obj 5 -> "gu"(5)                                     (0-hop direct "gu"!)
  //    Notice how CLEAN & UNFAKEABLE this is with ZERO external switches:
  //      * Show shifted obj 0/1/2/5 -> cortex autonomously halts at 0 inner hops and speaks "ma/pa/sa/gu"!
  //      * Show shifted obj 4 -> cortex autonomously thinks 1 silent hop ("di"->"gu") and speaks "gu"!
  //      * Show shifted obj 3 -> cortex autonomously thinks 2 silent hops ("shi"->"di"->"gu") and speaks "gu"!
  //      * ZERO hop-count hint, ZERO silent_think switch — the cortex ITSELF decides when to think vs speak!
  Real dummy_amp = Real(0);
  for (int ep = 0; ep < 10; ep++) {
    // 3A. Shifted 2D Visual Objects (train in top-left [6..11]) + Caregiver speaks syllable -> Baby listens & imitates!
    for (int s = 0; s < 6; s++) {
      int idx = (s + ep) % 6;
      buf.retina.clear();
      buf.baby_tract.reset();
      run_50hz_stream(buf, 4, nullptr, false, rng, nullptr, dummy_amp); // Brief blank gap
      Real cx = Real(6.0) + Real(5.0) * rng.uniform();
      Real cy = Real(6.0) + Real(5.0) * rng.uniform();
      buf.retina.render_object(idx, cx, cy, rng);
      // Caregiver speaks syllable (24 ticks) while object is visible -> then 28 ticks silence for baby to respond!
      run_50hz_stream(buf, T_SYL, buf.ref_specs[idx], true, rng, nullptr, dummy_amp);
      run_50hz_stream(buf, T_SYL + 4, nullptr, true, rng, nullptr, dummy_amp);
    }
    // 3B. Spoken Chain Rules (blank screen!): Caregiver says "shi"(3) -> pause -> "di"(4), and "di"(4) -> "gu"(5)!
    const int c_src[2] = {3, 4};
    const int c_dst[2] = {4, 5};
    for (int ci = 0; ci < 2; ci++) {
      buf.retina.clear();
      buf.baby_tract.reset();
      run_50hz_stream(buf, 4, nullptr, false, rng, nullptr, dummy_amp);
      // Cortex encodes heard premise into held_a_cue via A1 OmniSheet, then listens to target & imitates!
      buf.brain.compute_a1_from_spec(buf.ref_specs[c_src[ci]], true, buf.brain.held_a_cue);
      run_50hz_stream(buf, T_SYL, buf.ref_specs[c_dst[ci]], true, rng, nullptr, dummy_amp);
      run_50hz_stream(buf, T_SYL + 4, nullptr, true, rng, nullptr, dummy_amp);
      for (int j = 0; j < L1_CAP; j++) buf.brain.held_a_cue[j] = Real(0);
    }
  }

  // 4. Stage 3 — Blind 50 Hz Constant-Rate Evaluation (ZERO learning, ZERO mode flags!)
  uint64_t th = 0xcbf29ce484222325ULL;
  buf.brain.last_think_u = Real(0);

  // 4A. Direct Shifted-2D Visual Naming (obj 0="ma", 1="pa", 2="sa", 5="gu" at UNSEEN [13..18]!)
  const int dir_objs[4] = {0, 1, 2, 5};
  Real sum_tot = Real(0), sum_on = Real(0), sum_vw = Real(0), sum_dir_hops = Real(0);
  Real id_f = Real(0), id_o = Real(0);

  for (int di = 0; di < 4; di++) {
    int s = dir_objs[di];
    buf.retina.clear(); buf.baby_tract.reset();
    run_50hz_stream(buf, 4, nullptr, false, rng, nullptr, dummy_amp);
    Real cx = Real(13.0) + Real(5.0) * rng.uniform();
    Real cy = Real(13.0) + Real(5.0) * rng.uniform();
    buf.retina.render_object(s, cx, cy, rng);
    // Stream 50 Hz unconditionally! Capture the baby's FIRST overt utterance (when amp > 0.01)!
    Real sp_rec[T_SYL][B_AUD];
    for (int t = 0; t < T_SYL; t++) for (int b = 0; b < B_AUD; b++) sp_rec[t][b] = Real(0);
    int rec_t = 0; bool started = false;
    Real self_a[B_AUD], u_cmd[N_VOC];
    for (int b = 0; b < B_AUD; b++) self_a[b] = Real(0);
    for (int t = 0; t < 6 * T_SYL; t++) {
      buf.brain.step(buf.retina, self_a, buf.baby_tract.m_pos, false, rng, u_cmd);
      buf.baby_tract.step(u_cmd, self_a);
      if (!started && !buf.brain.inner_thinking && buf.brain.speaking_cycle) started = true;
      if (started && rec_t < T_SYL) {
        for (int b = 0; b < B_AUD; b++) sp_rec[rec_t][b] = self_a[b];
        rec_t++;
      }
      if (started && rec_t >= T_SYL) break;
    }
    sum_dir_hops += Real(buf.brain.inner_hops_done);
    Real ct = cos_seq(sp_rec, buf.ref_specs[s], 0, T_SYL - 2);
    Real co = cos_seq(sp_rec, buf.ref_specs[s], 0, 9);
    Real cv = cos_seq(sp_rec, buf.ref_specs[s], 10, T_SYL - 2);
    sum_tot += ct; sum_on += co; sum_vw += cv;
    mix_hash_val(th, ct); mix_hash_val(th, co);

    int bf = 0, bo = 0; Real bfv = Real(-1), bov = Real(-1);
    for (int c = 0; c < 6; c++) {
      Real cf = cos_seq(sp_rec, buf.ref_specs[c], 0, T_SYL - 2);
      Real coo = cos_seq(sp_rec, buf.ref_specs[c], 0, 9);
      if (cf > bfv) { bfv = cf; bf = c; }
      if (coo > bov) { bov = coo; bo = c; }
    }
    if (bf == s) id_f += Real(1);
    if (bo == s) id_o += Real(1);
  }
  out.vis_shift_cos = sum_tot / Real(4);
  out.vis_onset_cos = sum_on  / Real(4);
  out.vis_vowel_cos = sum_vw  / Real(4);
  out.vis_id_acc    = id_f    / Real(4);
  out.onset_id_acc  = id_o    / Real(4);
  out.direct_hops   = sum_dir_hops / Real(4);

  // 4B. Autonomous Multi-Hop Silent Reasoning on Chained Shifted-2D Objects (obj 3 -> "gu", obj 4 -> "gu")!
  //     ZERO hop-count hint, ZERO silent_think switch! Cortex must autonomously think silently & speak "gu"(5)!
  const int ch_objs[2] = {3, 4};
  Real ch_ok = Real(0), ch_cos = Real(0), ch_hops = Real(0);
  for (int ci = 0; ci < 2; ci++) {
    int s = ch_objs[ci];
    buf.retina.clear(); buf.baby_tract.reset();
    run_50hz_stream(buf, 4, nullptr, false, rng, nullptr, dummy_amp);
    Real cx = Real(13.0) + Real(5.0) * rng.uniform();
    Real cy = Real(13.0) + Real(5.0) * rng.uniform();
    buf.retina.render_object(s, cx, cy, rng);
    Real sp_rec[T_SYL][B_AUD];
    for (int t = 0; t < T_SYL; t++) for (int b = 0; b < B_AUD; b++) sp_rec[t][b] = Real(0);
    int rec_t = 0; bool started = false;
    Real self_a[B_AUD], u_cmd[N_VOC];
    for (int b = 0; b < B_AUD; b++) self_a[b] = Real(0);
    for (int t = 0; t < 7 * T_SYL; t++) {
      buf.brain.step(buf.retina, self_a, buf.baby_tract.m_pos, false, rng, u_cmd);
      buf.baby_tract.step(u_cmd, self_a);
      if (!started && !buf.brain.inner_thinking && buf.brain.speaking_cycle) started = true;
      if (started && rec_t < T_SYL) {
        for (int b = 0; b < B_AUD; b++) sp_rec[rec_t][b] = self_a[b];
        rec_t++;
      }
      if (started && rec_t >= T_SYL) break;
    }
    ch_hops += Real(buf.brain.inner_hops_done);
    int bf = 0; Real bfv = Real(-1);
    for (int c = 0; c < 6; c++) {
      Real cf = cos_seq(sp_rec, buf.ref_specs[c], 0, T_SYL - 2);
      if (cf > bfv) { bfv = cf; bf = c; }
    }
    if (bf == 5) ch_ok += Real(1);
    ch_cos += cos_seq(sp_rec, buf.ref_specs[5], 0, T_SYL - 2);
  }
  out.chain_acc   = ch_ok   / Real(2);
  out.chain_cos   = ch_cos  / Real(2);
  out.chain_hops  = ch_hops / Real(2);
  out.think_max_u = buf.brain.last_think_u;
  mix_hash_val(th, out.chain_cos);

  // 4C. Zero-Shot Unseen Consonant x Vowel Echo (mi, ba, su, ta) via pure 50 Hz audio stream!
  Real u_tot = Real(0);
  Real sp_tmp[T_SYL][B_AUD];
  for (int s = 6; s < 10; s++) {
    buf.retina.clear(); buf.baby_tract.reset();
    for (int j = 0; j < L1_CAP; j++) buf.brain.held_a_cue[j] = Real(0);
    run_50hz_stream(buf, 4, nullptr, false, rng, nullptr, dummy_amp);
    run_50hz_stream(buf, T_SYL, buf.ref_specs[s], false, rng, nullptr, dummy_amp);
    run_50hz_stream(buf, T_SYL, nullptr, false, rng, sp_tmp, dummy_amp);
    u_tot += cos_seq(sp_tmp, buf.ref_specs[s], 0, T_SYL - 2);
  }
  out.unseen_echo_cos = u_tot / Real(4);

  // 4D. Unheard OOD Shifted-2D Visual Objects Honest Silence (50 Hz stream!)
  Real ood_max = Real(0);
  for (int oid = 6; oid < 8; oid++) {
    buf.retina.clear(); buf.baby_tract.reset();
    run_50hz_stream(buf, 4, nullptr, false, rng, nullptr, dummy_amp);
    Real cx = Real(13.0) + Real(5.0) * rng.uniform();
    Real cy = Real(13.0) + Real(5.0) * rng.uniform();
    buf.retina.render_object(oid, cx, cy, rng);
    run_50hz_stream(buf, 2 * T_SYL, nullptr, false, rng, nullptr, ood_max);
  }
  out.ood_amp     = ood_max;
  out.ood_silence = (ood_max < Real(0.05)) ? Real(1) : Real(0);
  out.active_cols = Real(buf.brain.active);

  Real dev_gate = om_clamp(out.vis_onset_cos, Real(0), Real(1)) *
                  om_clamp(out.vis_vowel_cos, Real(0), Real(1));
  Real sil_gate = Real(0.35) + Real(0.65) * om_clamp(Real(1) - Real(10) * out.ood_amp, Real(0), Real(1));
  // Reward emergent adaptive halting: chain_hops > direct_hops without over-thinking!
  Real adapt_bonus = (out.chain_hops > out.direct_hops + Real(0.4)) ? Real(1.5) : Real(0);
  out.skill_raw = Real(3.0) * out.vis_shift_cos +
                  Real(3.0) * out.vis_onset_cos +
                  Real(3.0) * out.vis_id_acc +
                  Real(3.0) * out.onset_id_acc +
                  Real(2.0) * out.unseen_echo_cos +
                  Real(4.5) * out.chain_acc +
                  Real(3.5) * out.chain_cos +
                  adapt_bonus;
  out.fitness = out.skill_raw * (Real(0.25) + Real(0.75) * dev_gate) * sil_gate;
  mix_hash_val(th, out.fitness);
  out.trace_hash = th;
}

// Zero-Retrain Cortical Width Scaling (W = 32 -> 256 -> 4,096) on CPU!
#ifndef __CUDA_ARCH__
inline void evaluate_omni1_sparse256(const float *dna, int arm_id, uint64_t seed, int cap_n,
                                     Omni1EvalBuf &buf, double out3[3]) {
  Rng rng(seed ^ 0x5CA1E256ULL);
  buf.caregiver.init(0, true);
  buf.baby_tract.init(seed ^ 0x5CA1E999ULL, false);
  buf.brain.init(dna, arm_id, cap_n);

  Real traj[T_SYL][N_VOC];
  for (int s = 0; s < 10; s++) {
    build_syllable_traj(s, Real(0), traj);
    buf.caregiver.reset();
    for (int t = 0; t < T_SYL; t++) buf.caregiver.step(traj[t], buf.ref_specs[s][t]);
  }
  Real u_bab[N_VOC], target_bab[N_VOC], aud_now[B_AUD], prev_aud[B_AUD];
  for (int i = 0; i < N_VOC; i++) u_bab[i] = target_bab[i] = Real(0);
  for (int b = 0; b < B_AUD; b++) aud_now[b] = prev_aud[b] = Real(0);
  buf.baby_tract.reset();
  for (int t = 0; t < 400; t++) {
    if (t % 6 == 0)
      for (int i = 0; i < N_VOC; i++) target_bab[i] = om_clamp(buf.brain.g.babble_amp * rng.normal(), Real(-1), Real(1));
    for (int i = 0; i < N_VOC; i++) u_bab[i] = Real(0.55) * u_bab[i] + Real(0.45) * target_bab[i];
    Real amp = buf.baby_tract.step(u_bab, aud_now);
    buf.brain.update_dorsal(aud_now, prev_aud, buf.baby_tract.m_pos, amp);
    for (int b = 0; b < B_AUD; b++) prev_aud[b] = aud_now[b];
  }

  constexpr int N_CON = 256;
  Real cues[N_CON][L1_CAP];
  int labels[N_CON];
  for (int c = 0; c < N_CON; c++) {
    labels[c] = c % 6;
    for (int j = 0; j < L1_CAP; j++) cues[c][j] = Real(0);
    for (int bit = 0; bit < 8; bit++) {
      cues[c][bit] = ((c >> bit) & 1) ? Real(1.30) : Real(0.05);
    }
    cues[c][8 + (c % 4)] = Real(1.10);
  }
  Real dummy_amp = Real(0);
  buf.retina.clear();
  for (int pass = 0; pass < 2; pass++) {
    for (int c = 0; c < N_CON; c++) {
      int lbl = labels[c];
      buf.baby_tract.reset();
      buf.brain.cooldown = 0;
      for (int j = 0; j < L1_CAP; j++) buf.brain.held_a_cue[j] = cues[c][j];
      run_50hz_stream(buf, T_SYL, buf.ref_specs[lbl], true, rng, nullptr, dummy_amp);
      run_50hz_stream(buf, T_SYL + 2, nullptr, true, rng, nullptr, dummy_amp);
    }
  }
  // Blind recall across ALL 256 concepts via same constant-rate 50 Hz stream!
  Real sp_tmp[T_SYL][B_AUD];
  double sum_cos = 0.0;
  int mastered = 0;
  for (int c = 0; c < N_CON; c++) {
    int lbl = labels[c];
    buf.baby_tract.reset();
    for (int j = 0; j < L1_CAP; j++) buf.brain.held_a_cue[j] = cues[c][j];
    buf.brain.speaking_cycle = true;
    buf.brain.echo_imitate_mode = false;
    buf.brain.inner_thinking = false;
    buf.brain.internal_reset_phase();
    run_50hz_stream(buf, T_SYL, nullptr, false, rng, sp_tmp, dummy_amp);
    int best_k = 0; Real bv = Real(-1);
    for (int k = 0; k < 6; k++) {
      Real cf = cos_seq(sp_tmp, buf.ref_specs[k], 0, T_SYL - 2);
      if (cf > bv) { bv = cf; best_k = k; }
    }
    Real tc = cos_seq(sp_tmp, buf.ref_specs[lbl], 0, T_SYL - 2);
    sum_cos += double(tc);
    if (best_k == lbl && tc > Real(0.80)) mastered++;
  }
  out3[0] = sum_cos / double(N_CON);
  out3[1] = double(mastered);
  out3[2] = double(buf.brain.active);
}
#endif

} // namespace omni1
