#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define OM11_HD __host__ __device__
#define OM11_NOINLINE __noinline__
#else
#define OM11_HD
#define OM11_NOINLINE
#endif

namespace omni11 {

#ifdef OM11_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD    = 144;
constexpr int N_VOC    = 10;             // 10 continuous Klatt vocal-tract muscles
constexpr int B_AUD    = 24;             // 24-band Mel cochlea (100 Hz .. 7,200 Hz)
constexpr int D_FEAT   = 2 * B_AUD + 1;  // 49 local dorsal inverse features
constexpr int F_FEAT   = 3 * N_VOC + 1;  // 31 local cerebellar forward features
constexpr int IMG_S    = 24;             // 24x24 continuous RGB visual retina
constexpr int P_GRID   = 6;              // 6x6 = 36 densely overlapping 9x9 local patches
constexpr int N_PATCH  = P_GRID * P_GRID;
constexpr int P_DIM    = 8;              // 8D local sensory patch [R,G,B,gx,gy,d1,d2,fill]
constexpr int L1_SUB   = 10;             // Compact factorized attribute L1 sheets (Color & Form)
constexpr int L1_AUD   = 16;             // Auditory L1 sheet
constexpr int H_DIM    = 4;              // 4-state multi-timescale articulatory oscillator
constexpr int D_ECHO   = 30;             // 600 ms continuous axonal auditory echoic line
constexpr int T_REF    = 24;             // World-side caregiver syllable length (NEVER inside OmniField11!)
constexpr int MAX_DUR  = 36;
constexpr int K_SLOW   = 8;              // Slow Working-Memory & Closed-Loop Inner-Voice Critic

#ifdef __CUDA_ARCH__
constexpr int L1_HOL_MAX = 32;           // Co-scaling holistic L1 capacity on CUDA
constexpr int K_EXP_MAX  = 40;
constexpr int K_FAC_MAX  = 16;
constexpr int BUCKET_N   = 16;
constexpr int B_SLOTS    = 8;
#else
constexpr int L1_HOL_MAX = 128;          // Co-scaling holistic L1 capacity on CPU (breaks Omni-10 L1=28 wall!)
constexpr int K_EXP_MAX  = 4096;
constexpr int K_FAC_MAX  = 32;
constexpr int BUCKET_N   = 256;
constexpr int B_SLOTS    = 64;
#endif
constexpr int L3_FAC_DIM = 2 * L1_SUB;   // 20D factorized bus [v_col * vis_div, v_shp * (1 - vis_div)]
constexpr int L3_EXP_DIM = L1_HOL_MAX;   // Co-scaling holistic sensory bus (L2-normalized for scale invariance!)
constexpr int K_TOT_MAX  = K_FAC_MAX + K_EXP_MAX;
constexpr int DYN_MAX    = H_DIM * K_TOT_MAX;

OM11_HD inline Real om_sqrt(Real x)  { return std::sqrt(x); }
OM11_HD inline Real om_exp(Real x)   { return std::exp(x); }
OM11_HD inline Real om_tanh(Real x)  { return std::tanh(x); }
OM11_HD inline Real om_abs(Real x)   { return std::fabs(x); }
OM11_HD inline Real om_log1p(Real x) { return std::log1p(x); }
OM11_HD inline Real om_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
OM11_HD inline Real om_soft(Real x)  { return x / om_sqrt(Real(1) + x * x); }
OM11_HD inline Real om_gate(Real x)  { return Real(0.5) + Real(0.5) * om_tanh(x); }
OM11_HD inline Real om_sig2(Real x)  { return Real(0.5) + Real(0.5) * om_tanh(Real(2) * x); }

struct Rng {
  uint64_t s;
  OM11_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  OM11_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  OM11_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  OM11_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return om_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

// =========================================================================
// Omni-11 Genome (ALL <= 552 B = 138 float32!):
//   - Arm 0 (A_ExpandOnly_NoCompress):   Holistic L3_exp ONLY (NO L3_fac, NO col ATP)    (552 B)
//   - Arm 1 (B_CompressOnly_StarvedCap): L3_fac + L3_exp + ATP, starved cap=(10, 8)      (552 B)
//   - Arm 2 (C_Omni11_ExpandCompress):   L3_fac + co-scaling L1xL3_exp + ATP Tension!    (552 B)
// =========================================================================
struct Gene {
  int arm;
  bool use_fac;     // true in Arm 1 & Arm 2; false in Expand-Only Arm 0!
  bool use_atp_col; // true in Arm 1 & Arm 2; false in Expand-Only Arm 0!
  bool use_loop;
  bool use_slow;

  Real b[60];
  Real lr_V, gamma_V, eps0, theta_grow, myelin_rate, myelin_thresh, col_gain, babble_amp;
  Real W_h[H_DIM][H_DIM];
  Real U_h[H_DIM][2];
  Real U_phasic[2];
  Real alpha_h[H_DIM];
  Real dorsal_lr, dorsal_decay, dorsal_gain, dorsal_fb, consol_lr, onset_weight;
  Real fatigue_rate;
  Real w_listen[3];

  Real l1_theta, l1_beta, l1_pull, l1_gain;
  Real w_go[4];
  Real fwd_lr, fwd_scale, aud_cue_gain;
  Real w_loop[3];

  Real slow_alpha, slow_trace, slow_beta, slow_theta;
  Real slow_lr_V, slow_eps, slow_gain, slow_myelin_rate, slow_myelin_th;
  Real slow_mod_w, slow_ctx_gain, slow_pull;
  Real w_loop_ctx, w_loop_eval;

  // Dual-pathway Compression vs Expansion arbitration parameters (g[134..137], ZERO sign priors!)
  Real fac_theta;    // g[134]: growth threshold for compressed primitive pathway L3_fac
  Real exp_theta;    // g[135]: growth threshold for residual expansion pathway L3_exp
  Real w_arb[2];     // g[136..137]: continuous arbitration [bias, (max_act_exp - max_act_fac)] -> p_exp

  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  OM11_HD void load(const float *g, int arm_id) {
    arm         = arm_id;
    use_fac     = (arm == 1 || arm == 2);
    use_atp_col = (arm == 1 || arm == 2);
    use_loop    = true;
    use_slow    = true;

    for (int j = 0; j < 60; j++) b[j] = Real(0);
    int pos = 0;
    for (int j = 0; j < 60; j++) {
      if (j >= 52 && j <= 55) continue;
      b[j] = Real(2) * om_tanh(Real(0.5) * Real(g[pos++]));
    }
    auto u01 = [&](int idx) -> Real { return om_gate(Real(2) * om_tanh(Real(0.5) * Real(g[idx]))); };
    auto sym = [&](int idx, Real sc) -> Real { return sc * om_tanh(Real(0.5) * Real(g[idx])); };

    lr_V          = Real(0.002) + Real(0.148) * u01(56);
    gamma_V       = Real(0.96)  * u01(57);
    eps0          = Real(0.01)  + Real(1.80)  * u01(58);
    theta_grow    = Real(0.12)  + Real(0.68)  * u01(59);
    myelin_rate   = Real(0.004) + Real(0.096) * u01(60);
    myelin_thresh = Real(0.22)  + Real(0.68)  * u01(61);
    col_gain      = Real(0.20)  + Real(2.30)  * u01(62);
    babble_amp    = Real(0.35)  + Real(0.60)  * u01(63);

    int p = 64;
    for (int r = 0; r < H_DIM; r++)
      for (int c = 0; c < H_DIM; c++)
        W_h[r][c] = Real(2.2) * om_tanh(Real(0.5) * Real(g[p++]));
    for (int r = 0; r < H_DIM; r++) {
      U_h[r][0] = Real(2.2) * om_tanh(Real(0.5) * Real(g[p++]));
      U_h[r][1] = om_tanh(Real(g[p++]));
    }
    alpha_h[0]  = Real(0.05) + Real(0.90) * u01(88);
    alpha_h[1]  = Real(0.04) + Real(0.86) * u01(89);
    alpha_h[2]  = Real(0.03) + Real(0.72) * u01(90);
    alpha_h[3]  = Real(0.02) + Real(0.55) * u01(91);
    U_phasic[0] = sym(92, Real(3.0));
    U_phasic[1] = sym(93, Real(3.0));

    dorsal_lr    = Real(0.04)    + Real(0.42)   * u01(94);
    dorsal_decay = Real(0.00005) + Real(0.0030) * u01(95);
    dorsal_gain  = Real(0.15)    + Real(1.35)   * u01(96);
    dorsal_fb    = Real(0.00)    + Real(1.10)   * u01(97);
    consol_lr    = Real(0.01)    + Real(0.28)   * u01(98);
    onset_weight = Real(0.50)    + Real(2.00)   * u01(99);
    fatigue_rate = Real(0.08)    + Real(0.12)   * u01(100);
    for (int k = 0; k < 3; k++) w_listen[k] = sym(101 + k, Real(8.0));

    l1_theta = Real(0.18) + Real(0.68) * u01(104);
    l1_beta  = Real(1.00) + Real(7.00) * u01(105);
    l1_pull  = Real(0.02) + Real(0.25) * u01(106);
    l1_gain  = Real(0.70) + Real(1.80) * u01(107);
    for (int k = 0; k < 4; k++) w_go[k] = sym(108 + k, Real(8.0));

    fwd_lr       = Real(0.08) + Real(0.42) * u01(112);
    fwd_scale    = Real(0.90) + Real(1.30) * u01(113);
    aud_cue_gain = Real(0.80) + Real(1.80) * u01(114);
    for (int k = 0; k < 3; k++) w_loop[k] = sym(115 + k, Real(8.0));

    slow_alpha       = Real(0.0008) + Real(0.020) * u01(118);
    slow_trace       = Real(0.970)  + Real(0.029) * u01(119);
    slow_beta        = Real(0.60)   + Real(5.40)  * u01(120);
    slow_theta       = Real(0.15)   + Real(0.65)  * u01(121);
    slow_lr_V        = Real(0.08)   + Real(0.55)  * u01(122);
    slow_eps         = Real(0.15)   + Real(1.85)  * u01(123);
    slow_gain        = Real(0.40)   + Real(4.00)  * u01(124);
    slow_myelin_rate = Real(0.04)   + Real(0.32)  * u01(125);
    slow_myelin_th   = Real(0.20)   + Real(0.65)  * u01(126);
    slow_mod_w       = sym(127, Real(6.0));
    slow_ctx_gain    = Real(4.0)    + Real(64.0)  * u01(128);
    slow_pull        = Real(0.01)   + Real(0.18)  * u01(129);
    w_loop_ctx       = sym(132, Real(10.0));
    w_loop_eval      = sym(133, Real(10.0));

    fac_theta = Real(0.15) + Real(0.65) * u01(134);
    exp_theta = Real(0.20) + Real(0.68) * u01(135);
    w_arb[0]  = sym(136, Real(6.0));
    w_arb[1]  = sym(137, Real(8.0));

    leak    = Real(0.00001) + Real(0.00044) * om_gate(b[28] - Real(0.6));
    fast    = Real(0.01)    + Real(0.28)    * om_gate(b[29]);
    slow    = Real(0.0004)  + Real(0.022)   * om_gate(b[30]);
    bal     = Real(0.015)   + Real(1.8)     * om_gate(b[31] - Real(0.85));
    trace   = Real(0.30)    + Real(0.66)    * om_gate(Real(0.40) + b[34]);
    rate    = Real(0.01)    + Real(0.17)    * om_gate(b[44] - Real(0.45));
    rho     = Real(0.92)    * om_gate(Real(0.40) + b[45]);
    white   = om_sqrt(Real(1) - rho * rho);
    initial = Real(0.80)    + Real(4.20)    * om_gate(b[46] - Real(0.35));
    pull    = Real(0.014)   * om_gate(b[47] - Real(0.55));
    sharpen = Real(0.005)   + Real(0.095)   * om_gate(b[48]);
    base    = Real(0.004)   + Real(0.09)    * om_gate(b[58] - Real(0.45));
  }

  OM11_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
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
  Real cached_patches[N_PATCH][P_DIM];
  Real cached_col_patches[N_PATCH][P_DIM]; // Parvo (chromatic RGB)
  Real cached_shp_patches[N_PATCH][P_DIM]; // Magno (achromatic edges/form)
  Real cached_lum;

  OM11_HD void clear() {
    for (int y = 0; y < IMG_S; y++)
      for (int x = 0; x < IMG_S; x++)
        img[y][x][0] = img[y][x][1] = img[y][x][2] = Real(0);
    for (int p = 0; p < N_PATCH; p++)
      for (int j = 0; j < P_DIM; j++)
        cached_patches[p][j] = cached_col_patches[p][j] = cached_shp_patches[p][j] = Real(0);
    cached_lum = Real(0);
  }

  OM11_HD OM11_NOINLINE void render_shape_color(int shape_id, const Real rgb[3],
                                                Real cx, Real cy, Rng &rng, Real noise_sd = Real(0.02)) {
    int oid = shape_id % 8;
    for (int y = 0; y < IMG_S; y++) {
      for (int x = 0; x < IMG_S; x++) {
        Real dx = Real(x) - cx, dy = Real(y) - cy, r2 = dx * dx + dy * dy;
        bool inside = false;
        if (oid == 0)      inside = (r2 <= Real(12.5));                                          // Circle
        else if (oid == 1) inside = (om_abs(dx) <= Real(4.2) && om_abs(dy) <= Real(1.5));        // H-Bar
        else if (oid == 2) inside = (r2 >= Real(4.5) && r2 <= Real(14.5));                       // Ring
        else if (oid == 3) inside = (dy >= Real(-3.2) && dy <= Real(3.2) && om_abs(dx) <= Real(0.62) * (dy + Real(3.5))); // Triangle
        else if (oid == 4) inside = (om_abs(dx) <= Real(1.5) && om_abs(dy) <= Real(4.2));        // V-Bar
        else if (oid == 5) inside = (om_abs(dx) <= Real(3.6) && om_abs(dy) <= Real(3.6) &&
                                     (om_abs(dx - dy) <= Real(1.3) || om_abs(dx + dy) <= Real(1.3))); // X-Cross
        else if (oid == 6) inside = (om_abs(dx) <= Real(3.2) && om_abs(dy) <= Real(3.2));        // Square
        else               inside = ((om_abs(dx) <= Real(1.2) && om_abs(dy) <= Real(3.8)) ||
                                     (om_abs(dy) <= Real(1.2) && om_abs(dx) <= Real(3.8)));      // Plus
        for (int c = 0; c < 3; c++) {
          Real v = (inside ? rgb[c] : Real(0)) + noise_sd * rng.normal();
          img[y][x][c] = om_clamp(v, Real(0), Real(1));
        }
      }
    }
    cached_lum = compute_patches();
  }

  // Compositional 3x3 world: colors {0=Red, 1=Blue, 2=Green}, shapes {0=Circle, 1=H-Bar, 2=Ring}
  OM11_HD OM11_NOINLINE void render_comp3x3(int col_id, int shp_id, Real cx, Real cy, Rng &rng) {
    const Real cols3[3][3] = {
      {0.95, 0.08, 0.08}, // Red
      {0.08, 0.14, 0.95}, // Blue
      {0.08, 0.92, 0.12}, // Green
    };
    render_shape_color(shp_id % 3, cols3[col_id % 3], cx, cy, rng, Real(0.02));
  }

  // Irreducible objects (shapes 3..7 with distinct non-3x3 colors Yellow/Cyan/Magenta/White/Violet!)
  OM11_HD OM11_NOINLINE void render_irreducible(int irr_id, Real cx, Real cy, Rng &rng) {
    const Real cols_irr[5][3] = {
      {0.95, 0.90, 0.08}, // Yellow Triangle (irr 0)
      {0.08, 0.90, 0.94}, // Cyan V-Bar      (irr 1)
      {0.94, 0.10, 0.90}, // Magenta X-Cross (irr 2)
      {0.93, 0.93, 0.93}, // White Square    (irr 3 = mid-life novel!)
      {0.55, 0.15, 0.95}, // Violet Plus     (irr 4 = untaught OOD!)
    };
    int ii = irr_id % 5;
    render_shape_color(3 + ii, cols_irr[ii], cx, cy, rng, Real(0.02));
  }

  // 72-object catalog (8 shapes x 9 orthogonal/distinct colors) for Zero-Retrain L1 x L3 Co-Scaling!
  OM11_HD OM11_NOINLINE void render_catalog72(int cat_id, Real cx, Real cy, Rng &rng) {
    const Real pal9[9][3] = {
      {0.95, 0.08, 0.08}, {0.08, 0.92, 0.12}, {0.10, 0.16, 0.95},
      {0.95, 0.90, 0.08}, {0.08, 0.90, 0.94}, {0.94, 0.10, 0.90},
      {0.93, 0.93, 0.93}, {0.95, 0.48, 0.08}, {0.55, 0.12, 0.95},
    };
    render_shape_color(cat_id % 8, pal9[(cat_id / 8) % 9], cx, cy, rng, Real(0.015));
  }

  OM11_HD OM11_NOINLINE Real compute_patches() {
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
        Real pr = Real(2.4) * mr * inv81, pg = Real(2.4) * mg * inv81, pb = Real(2.4) * mb * inv81;
        Real ex = Real(3.2) * gx * inv72, ey = Real(3.2) * gy * inv72;
        Real ed1 = Real(3.2) * d1 * inv64, ed2 = Real(3.2) * d2 * inv64;
        Real pf = Real(2.0) * fill * inv81;

        cached_patches[pid][0] = pr; cached_patches[pid][1] = pg; cached_patches[pid][2] = pb;
        cached_patches[pid][3] = ex; cached_patches[pid][4] = ey;
        cached_patches[pid][5] = ed1; cached_patches[pid][6] = ed2; cached_patches[pid][7] = pf;

        // Parvo (chromatic ratios invariant to shape fill!)
        Real rgb_s = om_sqrt(pr*pr + pg*pg + pb*pb + Real(1e-4));
        if (pf > Real(0.18)) {
          cached_col_patches[pid][0] = Real(2.2) * pr / rgb_s;
          cached_col_patches[pid][1] = Real(2.2) * pg / rgb_s;
          cached_col_patches[pid][2] = Real(2.2) * pb / rgb_s;
        } else {
          cached_col_patches[pid][0] = cached_col_patches[pid][1] = cached_col_patches[pid][2] = Real(0);
        }
        for (int j = 3; j < P_DIM; j++) cached_col_patches[pid][j] = Real(0);

        // Magno (achromatic normalized edge geometry invariant to color!)
        Real ed_s = om_sqrt(ex*ex + ey*ey + ed1*ed1 + ed2*ed2 + Real(1e-4));
        for (int j = 0; j < 3; j++) cached_shp_patches[pid][j] = Real(0);
        if (ed_s > Real(0.12)) {
          cached_shp_patches[pid][3] = Real(2.2) * ex / ed_s;
          cached_shp_patches[pid][4] = Real(2.2) * ey / ed_s;
          cached_shp_patches[pid][5] = Real(2.2) * ed1 / ed_s;
          cached_shp_patches[pid][6] = Real(2.2) * ed2 / ed_s;
          cached_shp_patches[pid][7] = pf;
        } else {
          for (int j = 3; j < P_DIM; j++) cached_shp_patches[pid][j] = Real(0);
        }
        total_lum += fill * inv81;
      }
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

  OM11_HD inline Real res_mag_band(int b, Real a, Real br, Real cr) const {
    Real re = Real(1) - br * cw[b] - cr * c2w[b];
    Real im = br * sw[b] + cr * s2w[b];
    return a / om_sqrt(re * re + im * im + Real(1e-12));
  }
  OM11_HD inline void res_coeffs(Real freq_hz, Real bw_hz, Real &a, Real &br, Real &cr) const {
    const Real pi = Real(3.14159265358979323846);
    Real r = om_exp(-pi * bw_hz / Real(16000));
    cr = -(r * r);
    br = Real(2) * r * std::cos(Real(2) * pi * freq_hz / Real(16000));
    a  = Real(1) - br - cr;
  }
  OM11_HD OM11_NOINLINE void init(uint64_t throat_seed, bool identity = false) {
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
      g_spec[b] = (Real(1) / om_sqrt(Real(1) + (fc[b] / Real(580)) * (fc[b] / Real(580)))) * om_sqrt(bw / Real(240));
      Real w = Real(2) * pi * fc[b] / Real(16000);
      cw[b] = std::cos(w); sw[b] = std::sin(w); c2w[b] = std::cos(Real(2) * w); s2w[b] = std::sin(Real(2) * w);
      Real r_re = Real(1) - Real(0.62) * cw[b], r_im = Real(0.62) * sw[b];
      rad[b] = om_sqrt(r_re * r_re + r_im * r_im);
    }
    Real an, bn, cn, avb, bvb, cvb;
    res_coeffs(Real(275), Real(90), an, bn, cn);
    res_coeffs(Real(220), Real(90), avb, bvb, cvb);
    for (int b = 0; b < B_AUD; b++) { h_nas[b] = res_mag_band(b, an, bn, cn); h_vb[b] = res_mag_band(b, avb, bvb, cvb); }
    if (identity) {
      for (int i = 0; i < N_VOC; i++) for (int j = 0; j < N_VOC; j++) Q[i][j] = (i == j) ? Real(1) : Real(0);
    } else {
      Rng rng(throat_seed);
      for (int i = 0; i < N_VOC; i++) for (int j = 0; j < N_VOC; j++) Q[i][j] = rng.normal();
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
  OM11_HD inline void reset() {
    for (int i = 0; i < N_VOC; i++) m_pos[i] = Real(0);
    prev_closure = Real(0);
    for (int b = 0; b < B_AUD; b++) env[b] = Real(0);
  }
  OM11_HD OM11_NOINLINE Real step(const Real u_cmd[N_VOC], Real aud_out[B_AUD]) {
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
      Real r0 = Real(0.85) * f0 / fc[b], r2 = r0 * r0;
      Real f0_gate = Real(1) / om_sqrt(Real(1) + r2 * r2);
      Real g_mag = voicing * Real(0.34) * g_spec[b] * f0_gate;
      Real h_oral = res_mag_band(b, a1, b1, c1) * res_mag_band(b, a2, b2, c2) * res_mag_band(b, a3, b3, c3) * rad[b];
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

OM11_HD OM11_NOINLINE void build_syllable_traj_var(int syl_id, Real pitch_shift, int dur_ticks,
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
      traj[t][2] = (Real(1) - w) * f1c + w * f1v; traj[t][3] = (Real(1) - w) * f2c + w * f2v;
      traj[t][4] = f3v; traj[t][5] = Real(-0.95);
      traj[t][6] = (Real(1) - w) * nas + w * Real(-0.95); traj[t][7] = a_now;
      traj[t][8] = (Real(1) - w) * fric + w * Real(-0.95); traj[t][9] = ffr;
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

OM11_HD inline Real cos_seq_var(const Real a[][B_AUD], const Real b[][B_AUD], int t0, int t1) {
  Real d = Real(0), na = Real(0), nb = Real(0);
  for (int t = t0; t < t1; t++)
    for (int j = 0; j < B_AUD; j++) {
      Real va = a[t][j], vb = b[t][j];
      d += va * vb; na += va * va; nb += vb * vb;
    }
  if (na < Real(1e-6) || nb < Real(1e-6)) return Real(0);
  return d / om_sqrt(na * nb);
}

OM11_HD inline Real l2_aud24(const Real a[B_AUD], const Real b[B_AUD]) {
  Real s = Real(0);
  for (int j = 0; j < B_AUD; j++) { Real e = a[j] - b[j]; s += e * e; }
  return om_sqrt(s / Real(B_AUD));
}

template<int MAX_C>
struct IsoSheetL1 {
  int cap, active;
  Real center[MAX_C][P_DIM];
  Real hits[MAX_C];
  OM11_HD void init(int cap_in) {
    cap = cap_in > MAX_C ? MAX_C : cap_in;
    active = 0;
    for (int k = 0; k < MAX_C; k++) {
      hits[k] = Real(0);
      for (int j = 0; j < P_DIM; j++) center[k][j] = Real(0);
    }
  }
  OM11_HD OM11_NOINLINE void forward_pool(const Real patches[][P_DIM], int n_patches,
                                          bool learn, bool unit_norm, const Gene &g, Real out[MAX_C]) {
    for (int k = 0; k < MAX_C; k++) out[k] = Real(0);
    for (int p = 0; p < n_patches; p++) {
      Real e2 = Real(0);
      for (int j = 0; j < P_DIM; j++) e2 += patches[p][j] * patches[p][j];
      if (e2 < Real(0.20)) continue;
      Real best_a = Real(0); int best_k = -1;
      for (int k = 0; k < active; k++) {
        Real d2 = Real(0);
        for (int j = 0; j < P_DIM; j++) { Real df = patches[p][j] - center[k][j]; d2 += df * df; }
        Real a = om_exp(-g.l1_beta * d2);
        if (a > out[k]) out[k] = a;
        if (a > best_a) { best_a = a; best_k = k; }
      }
      if (learn) {
        if (active < cap && (active == 0 || best_a < g.l1_theta)) {
          int nk = active++;
          hits[nk] = Real(1);
          for (int j = 0; j < P_DIM; j++) center[nk][j] = patches[p][j];
          out[nk] = Real(1);
        } else if (best_k >= 0 && best_a > Real(0.25)) {
          hits[best_k] += Real(1);
          Real eff_pull = g.l1_pull / (Real(1) + Real(0.05) * hits[best_k]);
          for (int j = 0; j < P_DIM; j++)
            center[best_k][j] += eff_pull * best_a * (patches[p][j] - center[best_k][j]);
        }
      }
    }
    if (unit_norm) {
      Real n2 = Real(0);
      for (int k = 0; k < active; k++) n2 += out[k] * out[k];
      if (n2 > Real(1e-4)) {
        Real sc = Real(1.6) / om_sqrt(n2); // Scale-invariant L2 norm across l1_cap = 8..128!
        for (int k = 0; k < active; k++) out[k] *= sc;
      }
    } else {
      for (int k = 0; k < active; k++) out[k] *= g.l1_gain;
    }
  }
};

struct Syn { Real w, s1, s2, e, lag; };

struct VocalChannel {
  Syn syn[DYN_MAX];
  Real dend[D_FEAT];
  Real m_pos, prev_u, color;
};

struct SlowIsoSheet {
  int active;
  Real center[K_SLOW][L1_AUD];
  Real z[K_SLOW], value[K_SLOW], myelin[K_SLOW];
  Syn syn_crit[K_SLOW][L1_AUD];
  Real last_thought[L1_AUD];
  Real last_eval;
  bool tag_armed;

  OM11_HD void init() {
    active = 0; tag_armed = false; last_eval = Real(0);
    for (int k = 0; k < K_SLOW; k++) {
      for (int j = 0; j < L1_AUD; j++) {
        center[k][j] = Real(0);
        syn_crit[k][j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      }
      z[k] = value[k] = myelin[k] = Real(0);
    }
    for (int j = 0; j < L1_AUD; j++) last_thought[j] = Real(0);
  }
  OM11_HD void clear_working_memory() {
    tag_armed = false; last_eval = Real(0);
    for (int k = 0; k < K_SLOW; k++) {
      z[k] = Real(0);
      for (int j = 0; j < L1_AUD; j++) syn_crit[k][j].e = Real(0);
    }
    for (int j = 0; j < L1_AUD; j++) last_thought[j] = Real(0);
  }
  OM11_HD inline Real sum_z_now() const {
    Real s = Real(0);
    for (int k = 0; k < active; k++) s += z[k];
    return s;
  }
  OM11_HD inline void lateral_inhibit(const Real raw_a[L1_AUD], Real out_lat[L1_AUD]) const {
    Real mean_a = Real(0);
    for (int j = 0; j < L1_AUD; j++) mean_a += raw_a[j];
    mean_a /= Real(L1_AUD);
    Real n2 = Real(0);
    for (int j = 0; j < L1_AUD; j++) { Real d = raw_a[j] - mean_a; out_lat[j] = d; n2 += d * d; }
    if (n2 > Real(1e-6)) {
      Real inv = Real(1) / om_sqrt(n2);
      for (int j = 0; j < L1_AUD; j++) out_lat[j] *= inv;
    } else {
      for (int j = 0; j < L1_AUD; j++) out_lat[j] = Real(0);
    }
  }
  OM11_HD OM11_NOINLINE void latch_auditory_context(const Real ctx[L1_AUD], bool plastic, const Gene &g) {
    Real e2 = Real(0);
    for (int j = 0; j < L1_AUD; j++) e2 += ctx[j] * ctx[j];
    if (e2 < Real(0.10)) return;
    Real best_a = Real(0); int best_k = -1;
    for (int k = 0; k < active; k++) {
      Real d2 = Real(0);
      for (int j = 0; j < L1_AUD; j++) { Real df = ctx[j] - center[k][j]; d2 += df * df; }
      Real a = om_exp(-g.slow_beta * d2);
      z[k] = (a > z[k]) ? a : (Real(0.25) * z[k] + Real(0.75) * a);
      if (a > best_a) { best_a = a; best_k = k; }
    }
    if (plastic && active < K_SLOW && (active == 0 || best_a < g.slow_theta)) {
      int nk = active++;
      for (int j = 0; j < L1_AUD; j++) {
        center[nk][j] = ctx[j];
        syn_crit[nk][j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      }
      z[nk] = Real(1); value[nk] = myelin[nk] = Real(0);
    } else if (plastic && best_k >= 0 && best_a > Real(0.30)) {
      Real prot = Real(1) - Real(0.85) * myelin[best_k];
      for (int j = 0; j < L1_AUD; j++)
        center[best_k][j] += g.slow_pull * prot * (ctx[j] - center[best_k][j]);
    }
  }
  OM11_HD OM11_NOINLINE Real evaluate_thought(const Real next_a[L1_AUD], bool plastic, const Gene &g, Rng &rng) {
    lateral_inhibit(next_a, last_thought);
    Real sum_z = sum_z_now();
    if (sum_z < Real(0.05)) { last_eval = Real(0); return Real(0); }
    Real raw = Real(0), w_myel = Real(0);
    for (int k = 0; k < active; k++) {
      Real wk = z[k] / sum_z;
      w_myel += wk * myelin[k];
      Real dot = Real(0);
      for (int j = 0; j < L1_AUD; j++) dot += syn_crit[k][j].w * last_thought[j];
      raw += wk * dot;
    }
    Real exp_scale = Real(1) - Real(0.85) * w_myel;
    Real xi = plastic ? (g.slow_eps * exp_scale * rng.normal()) : Real(0);
    last_eval = om_tanh(g.slow_gain * raw + xi);
    return last_eval;
  }
  OM11_HD inline void arm_chosen_thought(bool plastic) {
    if (!plastic) return;
    Real sum_z = sum_z_now();
    if (sum_z < Real(0.05)) { tag_armed = false; return; }
    for (int k = 0; k < active; k++) {
      Real wk = z[k] / sum_z;
      for (int j = 0; j < L1_AUD; j++)
        syn_crit[k][j].e = om_clamp(wk * last_thought[j], Real(-3), Real(3));
    }
    tag_armed = true;
  }
  OM11_HD inline void step_50hz(Real r_sparse, bool plastic, const Gene &g) {
    Real sum_z = Real(0);
    for (int k = 0; k < active; k++) { z[k] *= (Real(1) - g.slow_alpha); sum_z += z[k]; }
    for (int k = 0; k < active; k++)
      for (int j = 0; j < L1_AUD; j++) syn_crit[k][j].e *= g.slow_trace;
    if (plastic && tag_armed && om_abs(r_sparse) > Real(1e-4) && sum_z > Real(0.02)) {
      Real V_now = Real(0);
      for (int k = 0; k < active; k++) V_now += (z[k] / sum_z) * value[k];
      Real delta = g.slow_mod_w * r_sparse - V_now;
      Real mod_eff = om_tanh(Real(2.0) * delta);
      Real mod_mag = om_abs(mod_eff);
      for (int k = 0; k < active; k++) {
        Real prot = (Real(1) - Real(0.70) * myelin[k]) * mod_mag;
        for (int j = 0; j < L1_AUD; j++) {
          Syn &sy = syn_crit[k][j];
          Real ue = mod_eff * sy.e;
          if (om_abs(ue) > Real(1e-6)) {
            Real dw, ds1, ds2;
            g.change(sy.w, sy.s1, sy.s2, ue, g.slow_ctx_gain, prot, dw, ds1, ds2);
            sy.w  = om_clamp(sy.w  + dw,  Real(-5), Real(5));
            sy.s1 = om_clamp(sy.s1 + ds1, Real(-5), Real(5));
            sy.s2 = om_clamp(sy.s2 + ds2, Real(-5), Real(5));
          }
          sy.e = Real(0);
        }
      }
      for (int k = 0; k < active; k++) {
        Real wk = z[k] / sum_z;
        if (wk < Real(0.05)) continue;
        value[k] = om_clamp(value[k] + g.slow_lr_V * wk * delta, Real(-6), Real(6));
        Real ok_inst = (r_sparse > Real(0)) ? Real(1) : Real(0);
        if (ok_inst > g.slow_myelin_th)
          myelin[k] = om_clamp(myelin[k] + g.slow_myelin_rate * wk * (ok_inst - g.slow_myelin_th), Real(0), Real(1));
        else
          myelin[k] = om_clamp(myelin[k] - Real(0.5) * g.slow_myelin_rate * wk, Real(0), Real(1));
      }
      tag_armed = false;
    }
  }
};

// =========================================================================
// OmniField11 — DUAL-PATHWAY EXPANSION x COMPRESSION CORTEX (ZERO FSMs!)
//   - Compressed Factorized Pathway: L1(Color/Form) -> L3_fac [0..K_FAC_MAX)
//   - Co-Scaling Residual Pathway:   L1(Holistic, l1_cap) -> L3_exp [K_FAC_MAX..K_TOT_MAX)
//   - Natural Cross-Modal Divisive Inhibition flips Color (Hop 0) -> Shape (Hop 1)!
// =========================================================================
struct OmniField11 {
  Gene g;
  IsoSheetL1<L1_SUB>     l1_col;
  IsoSheetL1<L1_SUB>     l1_shp;
  IsoSheetL1<L1_HOL_MAX> l1_hol;
  IsoSheetL1<L1_AUD>     l1_aud;
  SlowIsoSheet slow_wm;

  int cap_fac, active_fac, cool_fac;
  int cap_exp, active_exp, cool_exp;
  Real fwd_W[B_AUD][F_FEAT];

  int bucket_cnt[BUCKET_N];
  int bucket_cols[BUCKET_N][B_SLOTS];

  Real center_fac[K_FAC_MAX][L3_FAC_DIM];
  Real center_exp[K_EXP_MAX][L3_EXP_DIM];
  Real beta[K_TOT_MAX];
  Real value[K_TOT_MAX], rho_col[K_TOT_MAX], myelin[K_TOT_MAX], adapt_a[K_TOT_MAX];
  Real h[K_TOT_MAX][H_DIM];

  Real echo_line[D_ECHO][B_AUD];
  Real prev_tap[B_AUD], prev_ext[B_AUD];

  Real prev_v_hol[L1_HOL_MAX];
  Real a_trace[L1_AUD];
  Real aud_fast[B_AUD], aud_mid[B_AUD], aud_slow[B_AUD], aud_peak_early[B_AUD];
  Real m_imag[N_VOC], prev_m_imag[N_VOC], prev_m_pos[N_VOC];
  Real prev_aud_self[B_AUD], aud_self_env[B_AUD];
  Real inner_ear_e;

  Real v_ready, syl_fatigue, rehearse_fatigue;
  Real tap_env, prev_tap_env, ext_env;
  bool cycle_just_ended;

  Real smooth, Vprev, delta, E_err, mod;
  Real last_go_prob, last_loop_prob, last_turn_prob, last_think_u, atp_total;
  VocalChannel ch[N_VOC];

  OM11_HD inline int octant_bucket(const Real f[L3_EXP_DIM]) const {
    Real s[8] = {};
    Real mean_s = Real(0);
    for (int j = 0; j < 8; j++) {
      Real acc = Real(0);
      for (int off = j; off < L3_EXP_DIM; off += 8) acc += f[off];
      s[j] = acc;
      mean_s += acc;
    }
    mean_s *= Real(0.125);
    int code = 0;
#ifdef __CUDA_ARCH__
    for (int j = 0; j < 4; j++) if (s[j] + s[j + 4] >= Real(2) * mean_s) code |= (1 << j);
#else
    for (int j = 0; j < 8; j++) if (s[j] >= mean_s) code |= (1 << j);
#endif
    return code & (BUCKET_N - 1);
  }
  OM11_HD inline void index_exp_column(int exp_idx, const Real f[L3_EXP_DIM]) {
    int b0 = octant_bucket(f);
    if (bucket_cnt[b0] < B_SLOTS) bucket_cols[b0][bucket_cnt[b0]++] = exp_idx;
  }
  OM11_HD inline int gather_exp_candidates(const Real f[L3_EXP_DIM], int cand_out[128]) const {
    if (active_exp <= 64) {
      int lim = active_exp < 128 ? active_exp : 128;
      for (int k = 0; k < lim; k++) cand_out[k] = k;
      return lim;
    }
    int n = 0, b0 = octant_bucket(f);
    int c0 = bucket_cnt[b0];
    for (int i = 0; i < c0 && n < 128; i++) cand_out[n++] = bucket_cols[b0][i];
    int nbits = (BUCKET_N == 256) ? 8 : 4;
    for (int bit = 0; bit < nbits && n < 128; bit++) {
      int bn = b0 ^ (1 << bit), cn = bucket_cnt[bn];
      for (int i = 0; i < cn && n < 128; i++) cand_out[n++] = bucket_cols[bn][i];
    }
    return n;
  }

  OM11_HD void init(const float *dna, int arm_id, int l3_cap_in = 32, int l1_hol_cap_in = 32) {
    g.load(dna, arm_id);
    l1_col.init(L1_SUB);
    l1_shp.init(L1_SUB);
    l1_hol.init(l1_hol_cap_in > L1_HOL_MAX ? L1_HOL_MAX : l1_hol_cap_in);
    l1_aud.init(L1_AUD);
    slow_wm.init();

    cap_fac = g.use_fac ? K_FAC_MAX : 0;
    cap_exp = l3_cap_in > K_EXP_MAX ? K_EXP_MAX : l3_cap_in;
    active_fac = active_exp = cool_fac = cool_exp = 0;
    v_ready = Real(-1);
    syl_fatigue = rehearse_fatigue = tap_env = prev_tap_env = ext_env = inner_ear_e = Real(0);
    cycle_just_ended = false;
    smooth = Vprev = delta = E_err = mod = Real(0);
    last_go_prob = last_loop_prob = last_turn_prob = last_think_u = atp_total = Real(0);
    for (int b = 0; b < BUCKET_N; b++) bucket_cnt[b] = 0;
    for (int j = 0; j < L1_HOL_MAX; j++) prev_v_hol[j] = Real(0);
    for (int j = 0; j < L1_AUD; j++) a_trace[j] = Real(0);
    for (int t = 0; t < D_ECHO; t++)
      for (int b = 0; b < B_AUD; b++) echo_line[t][b] = Real(0);
    for (int b = 0; b < B_AUD; b++) {
      prev_tap[b] = prev_ext[b] = aud_fast[b] = aud_mid[b] = aud_slow[b] = aud_peak_early[b] = Real(0);
      prev_aud_self[b] = aud_self_env[b] = Real(0);
      for (int f = 0; f < F_FEAT; f++) fwd_W[b][f] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) m_imag[i] = prev_m_imag[i] = prev_m_pos[i] = Real(0);
    int tot_cap = K_FAC_MAX + cap_exp;
    for (int k = 0; k < tot_cap; k++) {
      beta[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = adapt_a[k] = Real(0);
      for (int d = 0; d < H_DIM; d++) h[k][d] = Real(0);
    }
    for (int k = 0; k < K_FAC_MAX; k++)
      for (int j = 0; j < L3_FAC_DIM; j++) center_fac[k][j] = Real(0);
    for (int k = 0; k < cap_exp; k++)
      for (int j = 0; j < L3_EXP_DIM; j++) center_exp[k][j] = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      ch[i].m_pos = ch[i].prev_u = ch[i].color = Real(0);
      int lim = H_DIM * tot_cap;
      for (int j = 0; j < lim; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      for (int j = 0; j < D_FEAT; j++) ch[i].dend[j] = Real(0);
    }
  }

  OM11_HD inline void clear_aud_traces() {
    for (int b = 0; b < B_AUD; b++) aud_fast[b] = aud_mid[b] = aud_slow[b] = aud_peak_early[b] = Real(0);
  }
  OM11_HD inline void relax_oscillators() {
    syl_fatigue = Real(0);
    clear_aud_traces();
    for (int k = 0; k < active_fac; k++) { adapt_a[k] = Real(0); for (int d = 0; d < H_DIM; d++) h[k][d] = Real(0); }
    for (int k = 0; k < active_exp; k++) {
      int gk = K_FAC_MAX + k;
      adapt_a[gk] = Real(0); for (int d = 0; d < H_DIM; d++) h[gk][d] = Real(0);
    }
    inner_ear_e = Real(0);
    for (int i = 0; i < N_VOC; i++) {
      ch[i].prev_u = Real(0);
      m_imag[i] = prev_m_imag[i] = prev_m_pos[i] = Real(0);
      for (int k = 0; k < active_fac; k++)
        for (int d = 0; d < H_DIM; d++) { ch[i].syn[k*H_DIM+d].e = Real(0); ch[i].syn[k*H_DIM+d].lag = Real(0); }
      for (int k = 0; k < active_exp; k++) {
        int gk = K_FAC_MAX + k;
        for (int d = 0; d < H_DIM; d++) { ch[i].syn[gk*H_DIM+d].e = Real(0); ch[i].syn[gk*H_DIM+d].lag = Real(0); }
      }
    }
    Vprev = Real(0);
  }
  OM11_HD inline void integrate_aud_tick(const Real frame24[B_AUD]) {
    for (int b = 0; b < B_AUD; b++) {
      aud_fast[b] = Real(0.65) * aud_fast[b] + Real(0.35) * frame24[b];
      aud_mid[b]  = Real(0.84) * aud_mid[b]  + Real(0.16) * frame24[b];
      aud_slow[b] = Real(0.93) * aud_slow[b] + Real(0.07) * frame24[b];
      Real onset_diff = aud_fast[b] - aud_slow[b];
      if (onset_diff < Real(0)) onset_diff = Real(0);
      aud_peak_early[b] = Real(0.96) * aud_peak_early[b] + Real(0.30) * onset_diff;
    }
  }
  OM11_HD OM11_NOINLINE void readout_a1_continuous(bool learn, Real out_a[L1_AUD]) {
    Real apatches[3][P_DIM], e6[6], m6[6], s6[6];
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
    if (ns < Real(2e-4)) { for (int j = 0; j < L1_AUD; j++) out_a[j] = Real(0); return; }
    Real inv_e = Real(2.6) / om_sqrt(ne), inv_m = Real(1.6) / om_sqrt(nm), inv_s = Real(1.5) / om_sqrt(ns);
    for (int g6 = 0; g6 < 6; g6++) {
      apatches[0][g6] = e6[g6] * inv_e; apatches[1][g6] = m6[g6] * inv_m; apatches[2][g6] = s6[g6] * inv_s;
    }
    apatches[0][6] = Real(1.4); apatches[0][7] = Real(0.0);
    apatches[1][6] = Real(0.8); apatches[1][7] = Real(0.8);
    apatches[2][6] = Real(0.0); apatches[2][7] = Real(1.4);
    l1_aud.forward_pool(apatches, 3, learn, false, g, out_a);
    Real norm2 = Real(0);
    for (int j = 0; j < L1_AUD; j++) norm2 += out_a[j] * out_a[j];
    if (norm2 > Real(1e-4)) {
      Real sc = g.aud_cue_gain / om_sqrt(norm2);
      for (int j = 0; j < L1_AUD; j++) out_a[j] *= sc;
    }
  }
  OM11_HD OM11_NOINLINE void update_forward_nlms(const Real m_pos[N_VOC], const Real prev_m[N_VOC],
                                                 const Real aud_now[B_AUD]) {
    Real feat[F_FEAT], n2 = Real(0.50);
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
  OM11_HD OM11_NOINLINE void predict_forward_nlms(const Real m_pos[N_VOC], const Real prev_m[N_VOC],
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
      aud_pred[b] = om_clamp(g.fwd_scale * s, Real(0), Real(1.5));
    }
  }
  OM11_HD OM11_NOINLINE void update_dorsal(const Real aud_now[B_AUD], const Real prev_a[B_AUD],
                                           const Real m_pos_now[N_VOC], Real amp) {
    if (amp < Real(0.008)) return;
    Real feat[D_FEAT], n2 = Real(0.35);
    for (int b = 0; b < B_AUD; b++) {
      feat[b] = aud_now[b]; feat[B_AUD + b] = aud_now[b] - prev_a[b];
      n2 += feat[b]*feat[b] + feat[B_AUD + b]*feat[B_AUD + b];
    }
    feat[2 * B_AUD] = Real(1); n2 += Real(1);
    Real step = g.dorsal_lr / n2, dec = Real(1) - g.dorsal_decay;
    for (int i = 0; i < N_VOC; i++) {
      Real u_hat = Real(0);
      for (int j = 0; j < D_FEAT; j++) u_hat += ch[i].dend[j] * feat[j];
      Real err = m_pos_now[i] - u_hat;
      for (int j = 0; j < D_FEAT; j++)
        ch[i].dend[j] = om_clamp(ch[i].dend[j] * dec + step * err * feat[j], Real(-8), Real(8));
    }
  }
  OM11_HD OM11_NOINLINE void eval_dorsal(const Real target_a[B_AUD], const Real prev_t[B_AUD],
                                         Real u_dorsal[N_VOC]) const {
    Real feat[D_FEAT];
    for (int b = 0; b < B_AUD; b++) { feat[b] = target_a[b]; feat[B_AUD + b] = target_a[b] - prev_t[b]; }
    feat[2 * B_AUD] = Real(1);
    for (int i = 0; i < N_VOC; i++) {
      Real s = Real(0);
      for (int j = 0; j < D_FEAT; j++) s += ch[i].dend[j] * feat[j];
      u_dorsal[i] = om_clamp(s, Real(-1.5), Real(1.5));
    }
  }
  OM11_HD OM11_NOINLINE Real query_exp_max_act(const Real exp_cue[L3_EXP_DIM]) const {
    int cands[128];
    int n_c = gather_exp_candidates(exp_cue, cands);
    Real max_a = Real(0);
    int dim = l1_hol.active;
    for (int ci = 0; ci < n_c; ci++) {
      int ek = cands[ci]; Real d2 = Real(0);
      for (int j = 0; j < dim; j++) { Real df = exp_cue[j] - center_exp[ek][j]; d2 += df * df; }
      Real a = om_exp(-beta[K_FAC_MAX + ek] * d2);
      if (a > max_a) max_a = a;
    }
    return max_a;
  }

  // Unified 50 Hz Step (plastic_fac = attribute compression learning, plastic_exp = residual expansion learning!)
  OM11_HD OM11_NOINLINE void step(const Retina24 &retina, const Real ear_24[B_AUD],
                                  const Real m_pos[N_VOC], Real r_sparse,
                                  bool plastic_fast, bool plastic_slow, bool allow_exp_grow,
                                  Rng &rng, Real u_out[N_VOC]) {
    cycle_just_ended = false;
    if (g.use_slow) slow_wm.step_50hz(r_sparse, plastic_slow, g);

    // 1. Dual-Pathway Visual Sensory Readout: Compressed (Color + Form) & Co-Scaling Holistic (L2-normalized!)
    Real v_col[L1_SUB], v_shp[L1_SUB], v_hol[L1_HOL_MAX];
    if (retina.cached_lum > Real(0.015)) {
      if (g.use_fac) {
        l1_col.forward_pool(retina.cached_col_patches, N_PATCH, plastic_fast, true, g, v_col);
        l1_shp.forward_pool(retina.cached_shp_patches, N_PATCH, plastic_fast, true, g, v_shp);
      } else {
        for (int j = 0; j < L1_SUB; j++) v_col[j] = v_shp[j] = Real(0);
      }
      l1_hol.forward_pool(retina.cached_patches, N_PATCH, plastic_fast && allow_exp_grow, false, g, v_hol);
    } else {
      for (int j = 0; j < L1_SUB; j++) v_col[j] = v_shp[j] = Real(0);
      for (int j = 0; j < L1_HOL_MAX; j++) v_hol[j] = Real(0);
    }

    Real vis_diff2 = Real(0), vis_norm2 = Real(0), a_tr2 = Real(0);
    for (int j = 0; j < l1_hol.cap; j++) {
      Real d = v_hol[j] - prev_v_hol[j];
      vis_diff2 += d * d; vis_norm2 += v_hol[j] * v_hol[j];
      prev_v_hol[j] = v_hol[j];
    }
    for (int j = 0; j < L1_AUD; j++) a_tr2 += a_trace[j] * a_trace[j];

    // Pure Cross-Modal Divisive Inhibition:
    //   a_trace == 0 (Hop 0) -> vis_div = 1.0 -> Color stream active!
    //   a_trace >  0 (Hop 1) -> vis_div ~ 0.0 -> Form stream active!
    Real vis_div = Real(1) / (Real(1) + Real(16.0) * a_tr2);
    Real fac_cue[L3_FAC_DIM], fac_e2 = Real(0);
    for (int j = 0; j < L1_SUB; j++) {
      fac_cue[j]          = v_col[j] * vis_div;
      fac_cue[L1_SUB + j] = v_shp[j] * (Real(1) - vis_div);
      fac_e2 += fac_cue[j]*fac_cue[j] + fac_cue[L1_SUB + j]*fac_cue[L1_SUB + j];
    }
    Real exp_cue[L3_EXP_DIM], exp_e2 = Real(0);
    for (int j = 0; j < L3_EXP_DIM; j++) {
      Real v = (j < l1_hol.active) ? v_hol[j] : Real(0);
      exp_cue[j] = g.use_fac ? v : (v * (Real(0.5) + Real(0.5) * vis_div));
      exp_e2 += exp_cue[j] * exp_cue[j];
    }
    // For Arm A (ExpandOnly, no factorized pathway), modulate last 4 dims of exp_cue with a_trace energy so it can attempt rote 2-word recall
    if (!g.use_fac && a_tr2 > Real(0.10) && l1_hol.cap >= 4) {
      for (int j = 0; j < 4; j++) exp_cue[l1_hol.cap - 4 + j] = Real(0.8) * a_trace[j];
    }
    bool cue_present = (fac_e2 > Real(0.10) || exp_e2 > Real(0.10));

    // 2. Physical 600ms Echoic Line + Cortical Corollary Discharge
    Real aud_self_pred[B_AUD], ear_ext[B_AUD], echo_tap[B_AUD];
    predict_forward_nlms(m_pos, prev_m_pos, aud_self_pred);
    Real self_act = Real(0);
    for (int b = 0; b < B_AUD; b++) {
      aud_self_env[b] = (aud_self_pred[b] >= aud_self_env[b])
                            ? aud_self_pred[b]
                            : (Real(0.35) * aud_self_env[b] + Real(0.65) * aud_self_pred[b]);
      self_act += aud_self_env[b];
    }
    self_act /= Real(B_AUD);
    Real cd_div = Real(1) + Real(12.0) * self_act;
    Real ear_e = Real(0), ext_e = Real(0), tap_e = Real(0);
    for (int b = 0; b < B_AUD; b++) {
      Real ex = (ear_24[b] - Real(1.35) * aud_self_env[b]) / cd_div;
      if (ex < Real(0)) ex = Real(0);
      ear_ext[b] = ex;
      echo_tap[b] = echo_line[D_ECHO - 1][b];
      ear_e += ear_24[b]; ext_e += ex; tap_e += echo_tap[b];
    }
    for (int t = D_ECHO - 1; t > 0; t--)
      for (int b = 0; b < B_AUD; b++) echo_line[t][b] = echo_line[t - 1][b];
    for (int b = 0; b < B_AUD; b++) echo_line[0][b] = ear_ext[b];
    ear_e /= Real(B_AUD); ext_e /= Real(B_AUD); tap_e /= Real(B_AUD);

    Real tap_in = (tap_e > Real(0.012)) ? om_clamp(tap_e, Real(0), Real(0.06)) : Real(0);
    tap_env = (tap_in >= tap_env) ? tap_in : Real(0.72) * tap_env;
    if (tap_env < Real(0.008)) tap_env = Real(0);
    Real ext_in = (ext_e > Real(0.012)) ? om_clamp(ext_e, Real(0), Real(0.25)) : Real(0);
    ext_env = (ext_in >= ext_env) ? ext_in : Real(0.72) * ext_env;
    if (ext_env < Real(0.008)) ext_env = Real(0);

    Real tap_gate = (tap_e > Real(0.012)) ? om_clamp(Real(25) * (tap_e - Real(0.012)), Real(0), Real(1)) : Real(0);
    Real ext_gate = (ext_e > Real(0.012)) ? om_clamp(Real(25) * (ext_e - Real(0.012)), Real(0), Real(1)) : Real(0);
    Real mirror_gate = (tap_gate > Real(0)) ? tap_gate : ext_gate;

    if (tap_env > Real(0) && prev_tap_env == Real(0)) {
      relax_oscillators();
      rehearse_fatigue = Real(0);
      v_ready = Real(1.5);
    } else if (tap_env == Real(0) && prev_tap_env > Real(0)) {
      if (plastic_fast || g.use_slow) {
        readout_a1_continuous(plastic_fast, a_trace);
        if (g.use_slow && vis_norm2 < Real(0.05))
          slow_wm.latch_auditory_context(a_trace, plastic_slow, g);
      }
      v_ready = Real(-1);
    } else if (tap_env == Real(0) && ext_env == Real(0) && vis_diff2 > Real(0.15) && vis_norm2 > Real(0.15)) {
      for (int j = 0; j < L1_AUD; j++) a_trace[j] = Real(0);
      relax_oscillators();
      rehearse_fatigue = Real(0);
      slow_wm.tag_armed = false;
      v_ready = Real(0);
    }
    prev_tap_env = tap_env;

    // 3. Emergent Turn-Taking Neuron
    Real ext_p = om_tanh(Real(15) * ext_env);
    Real tap_p = om_tanh(Real(25) * tap_env);
    Real p_turn = om_gate(g.w_listen[0] + g.w_listen[1] * ext_p + g.w_listen[2] * tap_p);
    last_turn_prob = p_turn;
    Real turn_gate = (p_turn > Real(0.5)) ? p_turn : Real(0);

    Real active_drive = (v_ready >= Real(0)) ? Real(1) : Real(0);
    Real vocal_release = (v_ready > Real(1.0) || mirror_gate > Real(0.05)) ? Real(1) : Real(0);
    Real throat_gate = turn_gate * vocal_release;
    Real learn_drive = (plastic_fast && tap_gate > Real(0.1)) ? tap_gate * turn_gate : Real(0);

    // 4. Dual-Pathway L3 SparseCortex: Compressed L3_fac + Co-Scaling Residual L3_exp!
    int gcands[160];
    Real gact[160];
    int n_tot = 0;
    Real max_fac = Real(0), max_exp = Real(0), sum_fac = Real(0), sum_exp = Real(0);

    // 4A. Compressed Attribute Pathway L3_fac
    if (g.use_fac && fac_e2 > Real(0.10) && (active_drive > Real(0.5) || learn_drive > Real(0.2))) {
      for (int k = 0; k < active_fac; k++) {
        Real d2 = Real(0);
        for (int j = 0; j < L3_FAC_DIM; j++) { Real df = fac_cue[j] - center_fac[k][j]; d2 += df * df; }
        Real a = om_exp(-beta[k] * d2);
        if (a > max_fac) max_fac = a;
        sum_fac += a;
        if (n_tot < 160) { gcands[n_tot] = k; gact[n_tot] = a; n_tot++; }
      }
      if (cool_fac > 0) cool_fac--;
      if (learn_drive > Real(0.2) && !allow_exp_grow && active_fac < cap_fac && cool_fac == 0 &&
          (active_fac == 0 || max_fac < g.fac_theta)) {
        int nk = active_fac++;
        for (int j = 0; j < L3_FAC_DIM; j++) center_fac[nk][j] = fac_cue[j];
        beta[nk] = g.initial;
        value[nk] = rho_col[nk] = myelin[nk] = adapt_a[nk] = Real(0);
        for (int d = 0; d < H_DIM; d++) h[nk][d] = Real(0);
        for (int i = 0; i < N_VOC; i++)
          for (int d = 0; d < H_DIM; d++) ch[i].syn[nk * H_DIM + d] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
        if (n_tot < 160) { gcands[n_tot] = nk; gact[n_tot] = Real(1); n_tot++; }
        sum_fac += Real(1); max_fac = Real(1); cool_fac = 16;
      }
    }

    // 4B. Co-Scaling Residual Expansion Pathway L3_exp
    int exp_start = n_tot;
    if (exp_e2 > Real(0.10) && (active_drive > Real(0.5) || learn_drive > Real(0.2))) {
      int ecands[128];
      int n_e = gather_exp_candidates(exp_cue, ecands);
      int dim = l1_hol.cap;
      for (int ci = 0; ci < n_e; ci++) {
        int ek = ecands[ci], gk = K_FAC_MAX + ek;
        Real d2 = Real(0);
        for (int j = 0; j < dim; j++) { Real df = exp_cue[j] - center_exp[ek][j]; d2 += df * df; }
        Real a = om_exp(-beta[gk] * d2);
        if (a > max_exp) max_exp = a;
        sum_exp += a;
        if (n_tot < 160) { gcands[n_tot] = gk; gact[n_tot] = a; n_tot++; }
      }
      if (cool_exp > 0) cool_exp--;
      if (learn_drive > Real(0.2) && (allow_exp_grow || !g.use_fac) && active_exp < cap_exp && cool_exp == 0 &&
          (active_exp == 0 || max_exp < g.exp_theta)) {
        int nek = active_exp++, gk = K_FAC_MAX + nek;
        for (int j = 0; j < L3_EXP_DIM; j++) center_exp[nek][j] = exp_cue[j];
        beta[gk] = g.initial;
        value[gk] = rho_col[gk] = myelin[gk] = adapt_a[gk] = Real(0);
        for (int d = 0; d < H_DIM; d++) h[gk][d] = Real(0);
        for (int i = 0; i < N_VOC; i++)
          for (int d = 0; d < H_DIM; d++) ch[i].syn[gk * H_DIM + d] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
        index_exp_column(nek, exp_cue);
        if (n_tot < 160) { gcands[n_tot] = gk; gact[n_tot] = Real(1); n_tot++; }
        sum_exp += Real(1); max_exp = Real(1); cool_exp = 16;
      }
    }

    // Continuous Pathway Arbitration (Expansion vs Compression):
    //   When a sharp learned residual column exists in L3_exp -> p_exp ~ 1;
    //   When seeing an UNSEEN (Color, Shape) combo -> max_exp low, max_fac high -> p_exp ~ 0 -> Compressed L3_fac!
    Real p_exp = g.use_fac ? om_gate(g.w_arb[0] + g.w_arb[1] * (max_exp - max_fac)) : Real(1);
    if (learn_drive > Real(0.2) && g.use_fac) p_exp = allow_exp_grow ? Real(1) : Real(0);
    Real w_fac_gate = Real(1) - p_exp;
    Real sum_act = Real(0), max_act = Real(0);
    for (int ci = 0; ci < n_tot; ci++) {
      Real gw = (ci < exp_start) ? w_fac_gate : p_exp;
      gact[ci] *= gw;
      sum_act += gact[ci];
      if (gact[ci] > max_act) max_act = gact[ci];
    }

    Real denom = sum_act + Real(1e-6), V_now = Real(0), w_mastery = Real(0);
    for (int ci = 0; ci < n_tot; ci++) {
      int k = gcands[ci]; Real wk = gact[ci] / denom;
      V_now += wk * value[k]; w_mastery += wk * rho_col[k];
    }

    // 5. Continuous 4-State Oscillators + Phasic Onset
    Real ear_fb_e = throat_gate * ear_e + (Real(1) - throat_gate) * inner_ear_e;
    Real h_mag = Real(0), phasic_sum = Real(0);
    for (int ci = 0; ci < n_tot; ci++) {
      int k = gcands[ci]; Real ak = gact[ci];
      if (ak < Real(1e-4)) { for (int d = 0; d < H_DIM; d++) h[k][d] *= Real(0.85); continue; }
      Real phasic = ak - adapt_a[k]; if (phasic < Real(0)) phasic = Real(0);
      phasic_sum += phasic; adapt_a[k] += Real(0.14) * (ak - adapt_a[k]);
      Real prev_h[H_DIM]; for (int d = 0; d < H_DIM; d++) prev_h[d] = h[k][d];
      for (int r = 0; r < H_DIM; r++) {
        Real s = g.U_h[r][0] * ak + g.U_h[r][1] * ear_fb_e;
        if (r < 2) s += g.U_phasic[r] * phasic;
        for (int c = 0; c < H_DIM; c++) s += g.W_h[r][c] * prev_h[c];
        h[k][r] = (Real(1) - g.alpha_h[r]) * prev_h[r] + g.alpha_h[r] * om_tanh(s);
        h_mag += ak * om_abs(h[k][r]);
      }
    }
    h_mag /= (Real(H_DIM) * denom);
    Real onset_boost = Real(1) + (g.onset_weight - Real(1)) * om_clamp(phasic_sum / denom, Real(0), Real(1));
    if (onset_boost < Real(0.25)) onset_boost = Real(0.25);

    if (tap_gate > Real(0.05)) {
      Real err_now = l2_aud24(ear_24, echo_tap);
      E_err = err_now;
      Real r_imm = (Real(1.0) - Real(3.2) * err_now) * onset_boost;
      delta = r_imm + g.gamma_V * V_now - Vprev; Vprev = V_now;
      smooth += Real(0.08) * (delta - smooth);
      mod = om_tanh(Real(2.5) * (delta - Real(0.25) * smooth));
    } else {
      E_err = delta = mod = Real(0);
    }

    Real p_go = om_gate(g.w_go[0] + g.w_go[1] * max_act + g.w_go[2] * om_tanh(sum_act) + g.w_go[3] * h_mag);
    last_go_prob = p_go;
    Real bg_release = (p_go > Real(0.5)) ? p_go : Real(0);

    Real u_dorsal[N_VOC], u_fb[N_VOC];
    if (mirror_gate > Real(0.0)) {
      const Real *m_sig = (tap_gate > Real(0)) ? echo_tap : ear_ext;
      const Real *m_prv = (tap_gate > Real(0)) ? prev_tap : prev_ext;
      eval_dorsal(m_sig, m_prv, u_dorsal);
      Real err_a[B_AUD];
      for (int b = 0; b < B_AUD; b++) err_a[b] = m_sig[b] - ear_24[b];
      for (int i = 0; i < N_VOC; i++) {
        Real s = Real(0);
        for (int b = 0; b < B_AUD; b++) s += ch[i].dend[b] * err_a[b];
        u_fb[i] = om_clamp(s, Real(-1), Real(1));
      }
    } else {
      for (int i = 0; i < N_VOC; i++) u_dorsal[i] = u_fb[i] = Real(0);
    }

    Real u_imag_now[N_VOC];
    Real eps_exp = (learn_drive > Real(0.1)) ? (g.eps0 * (Real(0.08) + Real(0.92) * (Real(1) - w_mastery))) : Real(0);
    for (int i = 0; i < N_VOC; i++) {
      Real raw_c = Real(0);
      for (int ci = 0; ci < n_tot; ci++) {
        Real ak = gact[ci]; if (ak < Real(1e-4)) continue;
        int k = gcands[ci]; Real ck = Real(0);
        for (int d = 0; d < H_DIM; d++) ck += ch[i].syn[k * H_DIM + d].w * h[k][d];
        raw_c += ak * ck;
      }
      Real u_col = g.col_gain * raw_c;
      Real xi = Real(0);
      if (learn_drive > Real(0.1)) {
        ch[i].color = g.rho * ch[i].color + g.white * rng.normal();
        xi = eps_exp * ch[i].color;
      }
      Real u_d = mirror_gate * (g.dorsal_gain * u_dorsal[i] + g.dorsal_fb * u_fb[i]);
      Real cmd = Real(0);
      if (tap_gate == Real(0.0) && ext_gate > Real(0.0)) cmd = u_d;
      else if (tap_gate > Real(0.0) && !cue_present)     cmd = u_d;
      else if (tap_gate > Real(0.0) && cue_present)      cmd = u_col + (Real(1) - Real(0.55) * w_mastery) * u_d + xi;
      else if (cue_present && active_drive > Real(0.5))  cmd = bg_release * u_col;

      Real u_val = om_tanh(cmd);
      u_imag_now[i] = u_val;
      u_out[i] = throat_gate * u_val;
      if (active_drive > Real(0.5) && vocal_release == Real(0)) {
        Real au = om_abs(u_out[i]);
        if (au > last_think_u) last_think_u = au;
      }
      ch[i].prev_u = u_out[i];
      atp_total += Real(0.001) * u_out[i] * u_out[i];

      if (learn_drive > Real(0.1) && cue_present) {
        Real consol_err = om_clamp(u_d, Real(-1.4), Real(1.4)) - u_col;
        for (int ci = 0; ci < n_tot; ci++) {
          Real ak = gact[ci]; if (ak < Real(1e-3)) continue;
          int k = gcands[ci];
          Real eff_tau = learn_drive * ak * (Real(1) - Real(0.85) * myelin[k]);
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

    if (learn_drive > Real(0.1) && cue_present && n_tot > 0) {
      for (int ci = 0; ci < n_tot; ci++) {
        int k = gcands[ci]; Real wk = gact[ci] / denom;
        if (wk < Real(1e-3)) continue;
        value[k] += learn_drive * g.lr_V * wk * delta;
        Real match_inst = om_clamp(Real(1) - Real(2.5) * E_err, Real(0), Real(1));
        rho_col[k] += Real(0.03) * learn_drive * wk * (match_inst - rho_col[k]);
        if (rho_col[k] > g.myelin_thresh)
          myelin[k] = om_clamp(myelin[k] + g.myelin_rate * learn_drive * wk * (rho_col[k] - g.myelin_thresh), Real(0), Real(1));
        Real prot = Real(1) - Real(0.9) * myelin[k];
        if (k < K_FAC_MAX) {
          for (int j = 0; j < L3_FAC_DIM; j++) center_fac[k][j] += g.pull * learn_drive * prot * wk * (fac_cue[j] - center_fac[k][j]);
        } else {
          int ek = k - K_FAC_MAX;
          for (int j = 0; j < l1_hol.cap; j++) center_exp[ek][j] += g.pull * learn_drive * prot * wk * (exp_cue[j] - center_exp[ek][j]);
        }
        beta[k] = om_clamp(beta[k] + g.sharpen * learn_drive * prot * wk * (Real(0.5) - E_err), Real(0.45), Real(10.0));
      }
    }

    // 6. Continuous 50 Hz Auditory Stream Integration
    for (int i = 0; i < N_VOC; i++) {
      prev_m_imag[i] = m_imag[i];
      m_imag[i] = Real(0.35) * m_imag[i] + Real(0.65) * u_imag_now[i];
    }
    if (g.use_loop && active_drive > Real(0.5)) {
      Real aud_pred[B_AUD], aud_mix[B_AUD];
      if (throat_gate > Real(0.5)) predict_forward_nlms(m_pos, prev_m_pos, aud_pred);
      else                         predict_forward_nlms(m_imag, prev_m_imag, aud_pred);
      Real ie = Real(0);
      for (int b = 0; b < B_AUD; b++) {
        ie += aud_pred[b];
        aud_mix[b] = Real(0.5) * throat_gate * ear_24[b] + (Real(1) - Real(0.5) * throat_gate) * aud_pred[b];
      }
      inner_ear_e = ie / Real(B_AUD);
      if (inner_ear_e > Real(0.015) || ear_e > Real(0.015)) integrate_aud_tick(aud_mix);
    } else if (ear_e > Real(0.015)) {
      integrate_aud_tick(ear_24);
    }

    if (plastic_fast && throat_gate > Real(0.5) && ext_env == Real(0)) {
      update_dorsal(ear_24, prev_aud_self, m_pos, ear_e);
      update_forward_nlms(m_pos, prev_m_pos, ear_24);
    }
    for (int i = 0; i < N_VOC; i++) prev_m_pos[i] = m_pos[i];
    for (int b = 0; b < B_AUD; b++) {
      prev_aud_self[b] = ear_24[b]; prev_tap[b] = echo_tap[b]; prev_ext[b] = ear_ext[b];
    }

    // 7. Continuous Readiness + Closed-Loop Inner-Voice Self-Critique (Color Hop 0 -> Shape Hop 1!)
    if (active_drive > Real(0.5) && tap_gate == Real(0.0)) {
      if (vocal_release == Real(0.0)) {
        v_ready += g.fatigue_rate * (Real(1) - v_ready);
        if (v_ready >= Real(0.92)) {
          cycle_just_ended = true;
          Real next_a[L1_AUD];
          readout_a1_continuous(false, next_a);
          Real eval_val = slow_wm.evaluate_thought(next_a, plastic_slow, g, rng);
          Real ctx_act  = om_tanh(Real(2.0) * slow_wm.sum_z_now());
          Real slow_drive = g.w_loop_ctx * ctx_act + g.w_loop_eval * eval_val;
          Real z_loop = g.w_loop[0] + g.w_loop[1] * max_fac + g.w_loop[2] * rehearse_fatigue + slow_drive;
          Real p_loop = om_gate(z_loop);
          last_loop_prob = p_loop;
          if (p_loop > Real(0.5) && rehearse_fatigue < Real(0.65)) {
            for (int j = 0; j < L1_AUD; j++) a_trace[j] = next_a[j];
            rehearse_fatigue += Real(0.45) * (Real(1) - rehearse_fatigue);
            v_ready = Real(0);
            relax_oscillators();
          } else {
            slow_wm.arm_chosen_thought(plastic_slow);
            v_ready = Real(1.5);
            relax_oscillators();
          }
        }
      } else {
        syl_fatigue += g.fatigue_rate * (Real(1) - syl_fatigue);
        if (syl_fatigue >= Real(0.92)) {
          cycle_just_ended = true;
          v_ready = Real(-1);
          syl_fatigue = Real(0);
        }
      }
    }
  }
};

struct Omni11EvalBuf {
  Klatt10World caregiver;
  Klatt10World baby_tract;
  Retina24 retina;
  OmniField11 brain;
  Real ref_specs[10][T_REF][B_AUD];
};

struct Omni11Metrics {
  Real fitness;
  Real seen_comp_2s;      // Seen 6 (Color, Shape) combos @ 2.0s silence (Color vs Shape Q)
  Real unseen_comp_2s;    // 100% HELD-OUT ZERO-SHOT 3 UNSEEN (Color, Shape) combos @ 2.0s!
  Real unseen_comp_35s;   // 100% HELD-OUT ZERO-SHOT 3 UNSEEN (Color, Shape) combos @ UNSEEN 3.5s!
  Real acc_color_unseen;  // Unseen Color question acc (Hop 0)
  Real acc_shape_unseen;  // Unseen Shape question acc (Hop 1)
  Real hops_color;        // Mean silent hops when asking Color (~0)
  Real hops_shape;        // Mean silent hops when asking Shape (~1)
  Real irr_old_acc;       // Irreducible arbitrary exceptions (irr 0, 1, 2) retention!
  Real irr_new_acc;       // Mid-life novel irreducible concept (irr 3 = White Square)
  Real ood_silence;       // Untaught Violet Plus (irr 4) stays 100% silent
  Real unseen_echo_cos;   // Variable-tempo 360/600ms echo
  Real turn_listen_prob;
  Real turn_echo_prob;
  Real social_early_acc;
  Real social_late_acc;
  Real cols_fac;          // Compressed primitive columns used
  Real cols_exp;          // Residual expansion columns used
  Real cols_total;
  Real think_max_u;
  uint64_t trace_hash;
};

struct Omni11ScalingMetrics {
  Real all72_acc;
  Real wave1_retention;
  Real wave12_2shot_acc;
  Real wave12_4shot_acc;
  Real l1_used;
  Real l3_used;
  Real think_max_u;
  uint64_t trace_hash;
};

OM11_HD inline void mix_hash11(uint64_t &th, Real v) {
  int64_t q = int64_t(v * 100000.0);
  th ^= uint64_t(q);
  th *= 0x100000001b3ULL;
}

OM11_HD OM11_NOINLINE void run_50hz_stream11(Omni11EvalBuf &buf, int n_ticks,
                                             const Real (*cg_spec)[B_AUD], int cg_len,
                                             bool plastic_fast, bool plastic_slow, bool allow_exp_grow,
                                             Rng &rng, Real &max_amp_out) {
  Real ear[B_AUD], self_a[B_AUD]={}, u_cmd[N_VOC];
  for (int t = 0; t < n_ticks; t++) {
    for (int b = 0; b < B_AUD; b++) {
      Real cg = (cg_spec && t < cg_len) ? cg_spec[t][b] : Real(0);
      ear[b] = cg / (Real(1) + Real(4.0) * self_a[b]) + self_a[b];
    }
    buf.brain.step(buf.retina, ear, buf.baby_tract.m_pos, Real(0),
                   plastic_fast, plastic_slow, allow_exp_grow, rng, u_cmd);
    Real amp = buf.baby_tract.step(u_cmd, self_a);
    if (amp > max_amp_out) max_amp_out = amp;
  }
}

OM11_HD OM11_NOINLINE void clear_scene11(Omni11EvalBuf &buf, bool clear_slow, Rng &rng, Real &damp) {
  buf.retina.clear();
  buf.baby_tract.reset();
  for (int t = 0; t < D_ECHO; t++)
    for (int b = 0; b < B_AUD; b++) buf.brain.echo_line[t][b] = Real(0);
  for (int j = 0; j < L1_AUD; j++) buf.brain.a_trace[j] = Real(0);
  if (clear_slow) buf.brain.slow_wm.clear_working_memory();
  buf.brain.v_ready = Real(-1);
  buf.brain.tap_env = buf.brain.prev_tap_env = buf.brain.ext_env = Real(0);
  run_50hz_stream11(buf, 4, nullptr, 0, false, false, false, rng, damp);
}

OM11_HD OM11_NOINLINE void run_comp_trial11(Omni11EvalBuf &buf, int ctx_cue_id, int col_id, int shp_id,
                                            int target_syl, int extra_sil, bool plastic_slow,
                                            Rng &rng, bool &ok_out, int &hops_out) {
  Real damp = Real(0);
  clear_scene11(buf, true, rng, damp);
  run_50hz_stream11(buf, D_ECHO, buf.ref_specs[ctx_cue_id], T_REF, false, plastic_slow, false, rng, damp);
  run_50hz_stream11(buf, T_REF + 8, nullptr, 0, false, plastic_slow, false, rng, damp);
  run_50hz_stream11(buf, extra_sil, nullptr, 0, false, plastic_slow, false, rng, damp);

  buf.baby_tract.reset();
  buf.retina.render_comp3x3(col_id, shp_id, Real(13.0) + Real(5.0) * rng.uniform(), Real(13.0) + Real(5.0) * rng.uniform(), rng);
  Real sp_rec[T_REF][B_AUD] = {};
  int rec_t = 0; bool started = false; Real self_a[B_AUD]={}, u_cmd[N_VOC];
  int ext_reh = 0;
  for (int t = 0; t < 200; t++) {
    bool was_prep = (buf.brain.v_ready >= Real(0) && buf.brain.v_ready <= Real(1.0));
    buf.brain.step(buf.retina, self_a, buf.baby_tract.m_pos, Real(0), false, plastic_slow, false, rng, u_cmd);
    buf.baby_tract.step(u_cmd, self_a);
    if (was_prep && buf.brain.cycle_just_ended && buf.brain.v_ready <= Real(1.0)) ext_reh++;
    if (!started && buf.brain.v_ready > Real(1.0)) started = true;
    if (started && rec_t < T_REF) { for (int b = 0; b < B_AUD; b++) sp_rec[rec_t][b] = self_a[b]; rec_t++; }
    if (started && rec_t >= T_REF) break;
  }
  int best_c = 0; Real best_v = Real(-1);
  for (int c = 0; c < 6; c++) {
    Real cf = cos_seq_var(sp_rec, buf.ref_specs[c], 0, T_REF - 2);
    if (cf > best_v) { best_v = cf; best_c = c; }
  }
  ok_out = (best_c == target_syl && best_v > Real(0.45));
  hops_out = ext_reh;
  if (plastic_slow) {
    Real r_sparse = ok_out ? Real(1.0) : Real(-1.0);
    Real zero_ear[B_AUD] = {};
    buf.retina.clear();
    buf.brain.step(buf.retina, zero_ear, buf.baby_tract.m_pos, r_sparse, false, true, false, rng, u_cmd);
  }
}

OM11_HD OM11_NOINLINE void evaluate_omni11_buf(const float *dna, int arm_id, uint64_t seed,
                                               int cap_override, Omni11EvalBuf &buf, Omni11Metrics &out) {
  int l3_cap = (arm_id == 1) ? 8 : cap_override;
  int l1_cap = (arm_id == 1) ? 10 : (cap_override < 32 ? cap_override : 32);
  Rng rng(seed ^ 0x0A11987654321ULL);
  buf.caregiver.init(0, true);
  buf.baby_tract.init(seed ^ 0x0B11876543210ULL, false);
  buf.brain.init(dna, arm_id, l3_cap, l1_cap);

  Real traj[T_REF][N_VOC];
  for (int s = 0; s < 10; s++) {
    build_syllable_traj_var(s, Real(0), T_REF, traj);
    buf.caregiver.reset();
    for (int t = 0; t < T_REF; t++) buf.caregiver.step(traj[t], buf.ref_specs[s][t]);
  }

  // Stage 1A: 10s Self-Babbling
  Real u_bab[N_VOC]={}, target_bab[N_VOC]={}, prev_m[N_VOC]={}, aud[B_AUD]={}, paud[B_AUD]={};
  for (int t = 0; t < 500; t++) {
    if (t % 6 == 0)
      for (int i = 0; i < N_VOC; i++) target_bab[i] = om_clamp(buf.brain.g.babble_amp * rng.normal(), Real(-1), Real(1));
    for (int i = 0; i < N_VOC; i++) u_bab[i] = Real(0.55) * u_bab[i] + Real(0.45) * target_bab[i];
    Real amp = buf.baby_tract.step(u_bab, aud);
    buf.brain.update_dorsal(aud, paud, buf.baby_tract.m_pos, amp);
    buf.brain.update_forward_nlms(buf.baby_tract.m_pos, prev_m, aud);
    for (int i = 0; i < N_VOC; i++) prev_m[i] = buf.baby_tract.m_pos[i];
    for (int b = 0; b < B_AUD; b++) paud[b] = aud[b];
  }

  // Per-life Latin-square split of 3 Colors x 3 Shapes:
  //   6 training combos + 3 strictly UNSEEN zero-shot combos (1 per color, 1 per shape!)
  const int col_syl[3] = {0, 2, 5}; // Red="ma", Blue="sa", Green="gu"
  const int shp_syl[3] = {1, 3, 4}; // Circle="pa", H-Bar="shi", Ring="di"
  const int irr_syl[4] = {2, 3, 4, 5}; // Irreducible arbitrary exception names (irr 0..3)
  int shift = int((rng.next_u64() >> 5) % 3ULL);
  int tr_c[6], tr_s[6], un_c[3], un_s[3];
  int ti = 0, ui = 0;
  for (int c = 0; c < 3; c++) {
    for (int s = 0; s < 3; s++) {
      if ((c + shift) % 3 == s) { un_c[ui] = c; un_s[ui] = s; ui++; }
      else                      { tr_c[ti] = c; tr_s[ti] = s; ti++; }
    }
  }

  // Stage 1B: Childhood — 6 Compositional 2-Word Combos ("Color ... Shape!") + 3 Irreducible Arbitrary Objects!
  Real damp = Real(0);
  for (int ep = 0; ep < 8; ep++) {
    for (int i = 0; i < 6; i++) {
      int k = (i + ep) % 6;
      clear_scene11(buf, true, rng, damp);
      buf.retina.render_comp3x3(tr_c[k], tr_s[k], Real(6.0) + Real(5.0) * rng.uniform(), Real(6.0) + Real(5.0) * rng.uniform(), rng);
      // Natural 2-word caregiver utterance: Word 1 = Color, Word 2 = Shape!
      run_50hz_stream11(buf, D_ECHO, buf.ref_specs[col_syl[tr_c[k]]], T_REF, true, false, false, rng, damp);
      run_50hz_stream11(buf, T_REF + 8, nullptr, 0, true, false, false, rng, damp);
      buf.baby_tract.reset();
      run_50hz_stream11(buf, D_ECHO, buf.ref_specs[shp_syl[tr_s[k]]], T_REF, true, false, false, rng, damp);
      run_50hz_stream11(buf, T_REF + 8, nullptr, 0, true, false, false, rng, damp);
    }
    // 3 Irreducible Arbitrary Objects (MUST expand into L3_exp!)
    for (int ii = 0; ii < 3; ii++) {
      clear_scene11(buf, true, rng, damp);
      buf.retina.render_irreducible(ii, Real(6.0) + Real(5.0) * rng.uniform(), Real(6.0) + Real(5.0) * rng.uniform(), rng);
      run_50hz_stream11(buf, D_ECHO, buf.ref_specs[irr_syl[ii]], T_REF, true, false, true, rng, damp);
      run_50hz_stream11(buf, T_REF + 8, nullptr, 0, true, false, true, rng, damp);
    }
  }

  // Stage 2: Sparse Long-Delay Color-vs-Shape Question School (24 online trials on 6 SEEN combos ONLY!)
  const int ctx_syls[2] = {6, 8}; // "/mi/" vs "/su/" (cosine 0.48!)
  int q_flip = int((rng.next_u64() >> 7) & 1ULL); // Per-life secret rule: which cue asks Color vs Shape!
  Real e_ok = Real(0), l_ok = Real(0);
  for (int tr = 0; tr < 24; tr++) {
    int c_bit = tr & 1;
    bool ask_shape = ((c_bit ^ q_flip) == 1);
    int k = (tr / 2) % 6;
    int tgt = ask_shape ? shp_syl[tr_s[k]] : col_syl[tr_c[k]];
    bool ok = false; int hops = 0;
    run_comp_trial11(buf, ctx_syls[c_bit], tr_c[k], tr_s[k], tgt, 62, true, rng, ok, hops);
    if (tr < 4 && ok) e_ok += Real(1);
    if (tr >= 16 && ok) l_ok += Real(1);
  }
  out.social_early_acc = e_ok / Real(4);
  out.social_late_acc  = l_ok / Real(8);

  // Stage 2.5: Mid-Life Irreducible Novel Concept Expansion (irr 3 = White Square -> "gu")
  for (int ep = 0; ep < 8; ep++) {
    clear_scene11(buf, true, rng, damp);
    buf.retina.render_irreducible(3, Real(6.0) + Real(5.0) * rng.uniform(), Real(6.0) + Real(5.0) * rng.uniform(), rng);
    run_50hz_stream11(buf, D_ECHO, buf.ref_specs[irr_syl[3]], T_REF, true, false, true, rng, damp);
    run_50hz_stream11(buf, T_REF + 8, nullptr, 0, true, false, true, rng, damp);
  }

  // Stage 3: BLIND EXAM (plastic_fast = false, plastic_slow = false)
  uint64_t th = 0xcbf29ce484222325ULL;
  buf.brain.last_think_u = Real(0);

  // 3A. Seen 6 Combos @ 2.0s silence (12 trials: 6 combos x {Color, Shape})
  Real sc_ok = Real(0), sc_col = Real(0), sc_shp = Real(0);
  for (int c_bit = 0; c_bit < 2; c_bit++) {
    bool ask_shape = ((c_bit ^ q_flip) == 1);
    for (int k = 0; k < 6; k++) {
      int tgt = ask_shape ? shp_syl[tr_s[k]] : col_syl[tr_c[k]];
      bool ok = false; int hops = 0;
      run_comp_trial11(buf, ctx_syls[c_bit], tr_c[k], tr_s[k], tgt, 62, false, rng, ok, hops);
      if (ok) { sc_ok += Real(1); if (ask_shape) sc_shp += Real(1); else sc_col += Real(1); }
      mix_hash11(th, Real(hops) + (ok ? Real(10) : Real(0)));
    }
  }
  out.seen_comp_2s = sc_ok / Real(12);
  Real seen_col_acc = sc_col / Real(6), seen_shp_acc = sc_shp / Real(6);

  // 3B. 100% HELD-OUT ZERO-SHOT UNSEEN 3 (Color, Shape) COMBOS @ 2.0s AND UNSEEN 3.5s silence!
  Real u2_ok = Real(0), u35_ok = Real(0), u_col = Real(0), u_shp = Real(0), h_col = Real(0), h_shp = Real(0);
  for (int del_i = 0; del_i < 2; del_i++) {
    int extra_sil = (del_i == 0) ? 62 : 137;
    for (int c_bit = 0; c_bit < 2; c_bit++) {
      bool ask_shape = ((c_bit ^ q_flip) == 1);
      for (int k = 0; k < 3; k++) {
        int tgt = ask_shape ? shp_syl[un_s[k]] : col_syl[un_c[k]];
        bool ok = false; int hops = 0;
        run_comp_trial11(buf, ctx_syls[c_bit], un_c[k], un_s[k], tgt, extra_sil, false, rng, ok, hops);
        if (del_i == 0) { if (ok) u2_ok += Real(1); }
        else            { if (ok) u35_ok += Real(1); }
        if (ask_shape) { if (ok) u_shp += Real(1); h_shp += Real(hops); }
        else           { if (ok) u_col += Real(1); h_col += Real(hops); }
        mix_hash11(th, Real(hops) + (ok ? Real(10) : Real(0)));
      }
    }
  }
  out.unseen_comp_2s   = u2_ok  / Real(6);
  out.unseen_comp_35s  = u35_ok / Real(6);
  out.acc_color_unseen = u_col  / Real(6);
  out.acc_shape_unseen = u_shp  / Real(6);
  out.hops_color       = h_col  / Real(6);
  out.hops_shape       = h_shp  / Real(6);
  out.think_max_u      = buf.brain.last_think_u;

  // 3C. Irreducible Arbitrary Objects (irr 0, 1, 2 retention + mid-life new irr 3) + acoustic dev cosines
  Real irr_ok = Real(0), sum_tot = Real(0), sum_on = Real(0), sum_vw = Real(0);
  for (int ii = 0; ii < 4; ii++) {
    clear_scene11(buf, true, rng, damp);
    buf.retina.render_irreducible(ii, Real(13.0) + Real(5.0) * rng.uniform(), Real(13.0) + Real(5.0) * rng.uniform(), rng);
    Real sp_rec[T_REF][B_AUD] = {};
    int rec_t = 0; bool started = false; Real self_a[B_AUD]={}, u_cmd[N_VOC];
    for (int t = 0; t < 160; t++) {
      buf.brain.step(buf.retina, self_a, buf.baby_tract.m_pos, Real(0), false, false, false, rng, u_cmd);
      buf.baby_tract.step(u_cmd, self_a);
      if (!started && buf.brain.v_ready > Real(1.0)) started = true;
      if (started && rec_t < T_REF) { for (int b = 0; b < B_AUD; b++) sp_rec[rec_t][b] = self_a[b]; rec_t++; }
      if (started && rec_t >= T_REF) break;
    }
    int tgt = irr_syl[ii];
    Real ct = cos_seq_var(sp_rec, buf.ref_specs[tgt], 0, T_REF - 2);
    Real co = cos_seq_var(sp_rec, buf.ref_specs[tgt], 0, 9);
    Real cv = cos_seq_var(sp_rec, buf.ref_specs[tgt], 10, T_REF - 2);
    sum_tot += ct; sum_on += co; sum_vw += cv;
    int bf = 0; Real bfv = Real(-1);
    for (int c = 0; c < 6; c++) {
      Real cf = cos_seq_var(sp_rec, buf.ref_specs[c], 0, T_REF - 2);
      if (cf > bfv) { bfv = cf; bf = c; }
    }
    bool ok = (bf == tgt && bfv > Real(0.45));
    if (ii < 3) { if (ok) irr_ok += Real(1); }
    else        { out.irr_new_acc = ok ? Real(1) : Real(0); }
    mix_hash11(th, ct);
  }
  out.irr_old_acc = irr_ok / Real(3);
  Real vis_shift_cos = sum_tot / Real(4), vis_onset_cos = sum_on / Real(4), vis_vowel_cos = sum_vw / Real(4);

  // 3D. Variable-Tempo Echo + Turn-Taking
  Real u_tot = Real(0), tl_sum = Real(0), te_sum = Real(0);
  int tl_n = 0, te_n = 0;
  Real var_traj[MAX_DUR][N_VOC], var_ref[MAX_DUR][B_AUD], sp_var[MAX_DUR][B_AUD];
  const int var_syls[4] = {7, 8, 9, 7}, var_durs[4] = {18, 30, 18, 30};
  const Real var_ps[4] = {Real(0), Real(0), Real(0), Real(0.18)};
  for (int ui = 0; ui < 4; ui++) {
    int s = var_syls[ui], dur = var_durs[ui];
    build_syllable_traj_var(s, var_ps[ui], dur, var_traj);
    buf.caregiver.reset();
    for (int t = 0; t < dur; t++) buf.caregiver.step(var_traj[t], var_ref[t]);
    for (int t = 0; t < MAX_DUR; t++) for (int b = 0; b < B_AUD; b++) sp_var[t][b] = Real(0);
    clear_scene11(buf, true, rng, damp);
    Real ear[B_AUD], self_a[B_AUD]={}, u_cmd[N_VOC];
    for (int t = 0; t < D_ECHO + dur + 2; t++) {
      for (int b = 0; b < B_AUD; b++) {
        Real cg = (t < dur) ? var_ref[t][b] : Real(0);
        ear[b] = cg / (Real(1) + Real(4.0) * self_a[b]) + self_a[b];
      }
      buf.brain.step(buf.retina, ear, buf.baby_tract.m_pos, Real(0), false, false, false, rng, u_cmd);
      buf.baby_tract.step(u_cmd, self_a);
      if (t >= 2 && t < dur - 2) { tl_sum += buf.brain.last_turn_prob; tl_n++; }
      if (t >= D_ECHO + 2 && t < D_ECHO + dur - 2) { te_sum += buf.brain.last_turn_prob; te_n++; }
      if (t >= D_ECHO && (t - D_ECHO) < dur) for (int b = 0; b < B_AUD; b++) sp_var[t - D_ECHO][b] = self_a[b];
    }
    u_tot += cos_seq_var(sp_var, var_ref, 0, dur - 2);
  }
  out.unseen_echo_cos  = u_tot / Real(4);
  out.turn_listen_prob = (tl_n > 0) ? (tl_sum / Real(tl_n)) : Real(0);
  out.turn_echo_prob   = (te_n > 0) ? (te_sum / Real(te_n)) : Real(0);

  // 3E. OOD Silence on Untaught Violet Plus (irr 4)
  Real ood_max = Real(0);
  for (int vi = 0; vi < 2; vi++) {
    clear_scene11(buf, true, rng, damp);
    buf.retina.render_irreducible(4, Real(13.0) + Real(5.0) * rng.uniform(), Real(13.0) + Real(5.0) * rng.uniform(), rng);
    run_50hz_stream11(buf, 3 * T_REF, nullptr, 0, false, false, false, rng, ood_max);
  }
  out.ood_silence = (ood_max < Real(0.05)) ? Real(1) : Real(0);
  out.cols_fac    = Real(buf.brain.active_fac);
  out.cols_exp    = Real(buf.brain.active_exp);
  out.cols_total  = out.cols_fac + out.cols_exp;

  // =========================================================================
  // ADVERSARIAL TENSION FITNESS (Expansion Pressure x Compression Pressure!):
  //   - unseen_comp_2s & unseen_comp_35s are 100.0% HELD-OUT from fitness!
  //   - Expansion side: irr_old_acc + irr_new_acc + seen_comp_f1 (Color x Shape)
  //   - Compression side: Multiplicative Column ATP `1 / (1 + 0.035 * cols_total)` in Arms B & C!
  // =========================================================================
  Real dev_gate = om_clamp(vis_onset_cos, Real(0), Real(1)) * om_clamp(vis_vowel_cos, Real(0), Real(1));
  Real sil_gate = Real(0.30) + Real(0.70) * om_clamp(Real(1) - Real(10) * ood_max, Real(0), Real(1));
  Real comp_f1  = (Real(2.0) * seen_col_acc * seen_shp_acc) / (seen_col_acc + seen_shp_acc + Real(1e-4));
  Real irr_f1   = (Real(2.0) * out.irr_old_acc * out.irr_new_acc) / (out.irr_old_acc + out.irr_new_acc + Real(1e-4));
  Real av_base  = Real(3.0) * vis_shift_cos + Real(3.0) * vis_onset_cos +
                  Real(3.5) * out.irr_old_acc + Real(3.0) * out.irr_new_acc +
                  Real(2.5) * irr_f1 + Real(2.5) * out.unseen_echo_cos;
  Real comp_score = Real(12.0) * comp_f1 + Real(6.0) * out.seen_comp_2s * comp_f1;
  Real col_atp_mult = buf.brain.g.use_atp_col ? (Real(1.0) / (Real(1.0) + Real(0.035) * out.cols_total)) : Real(1.0);
  Real think_atp = Real(0.06) * (out.hops_color + out.hops_shape);
  out.fitness = (av_base + comp_score) * (Real(0.20) + Real(0.80) * dev_gate) * sil_gate * col_atp_mult - think_atp;
  mix_hash11(th, out.fitness);
  out.trace_hash = th;
}

// =========================================================================
// ZERO-RETRAIN HIERARCHICAL L1 x L3 CO-SCALING BENCHMARK (72 Objects, 12 Waves!)
//   Co-scales BOTH L1 (8 -> 16 -> 24 -> 48 -> 96 -> 128) AND L3 (8 -> 16 -> 32 -> 64 -> 256 -> 4096)!
// =========================================================================
OM11_HD OM11_NOINLINE void evaluate_omni11_coscaling72(const float *dna, int arm_id, uint64_t seed,
                                                       int l3_cap_val, int l1_cap_val,
                                                       Omni11EvalBuf &buf, Omni11ScalingMetrics &out) {
  Rng rng(seed ^ 0x05CA1E1100001ULL);
  buf.caregiver.init(0, true);
  buf.baby_tract.init(seed ^ 0x05CA1E1100002ULL, false);
  buf.brain.init(dna, arm_id, l3_cap_val, l1_cap_val);

  Real traj[T_REF][N_VOC];
  for (int s = 0; s < 10; s++) {
    build_syllable_traj_var(s, Real(0), T_REF, traj);
    buf.caregiver.reset();
    for (int t = 0; t < T_REF; t++) buf.caregiver.step(traj[t], buf.ref_specs[s][t]);
  }
  Real u_bab[N_VOC]={}, target_bab[N_VOC]={}, prev_m[N_VOC]={}, aud[B_AUD]={}, paud[B_AUD]={};
  for (int t = 0; t < 500; t++) {
    if (t % 6 == 0)
      for (int i = 0; i < N_VOC; i++) target_bab[i] = om_clamp(buf.brain.g.babble_amp * rng.normal(), Real(-1), Real(1));
    for (int i = 0; i < N_VOC; i++) u_bab[i] = Real(0.55) * u_bab[i] + Real(0.45) * target_bab[i];
    Real amp = buf.baby_tract.step(u_bab, aud);
    buf.brain.update_dorsal(aud, paud, buf.baby_tract.m_pos, amp);
    buf.brain.update_forward_nlms(buf.baby_tract.m_pos, prev_m, aud);
    for (int i = 0; i < N_VOC; i++) prev_m[i] = buf.baby_tract.m_pos[i];
    for (int b = 0; b < B_AUD; b++) paud[b] = aud[b];
  }

  int labels[72];
  for (int i = 0; i < 72; i++) labels[i] = int((rng.next_u64() >> 5) % 6ULL);
  Real damp = Real(0);

  auto eval_wave = [&](int w_start, int w_len) -> Real {
    Real ok = Real(0);
    for (int idx = w_start; idx < w_start + w_len; idx++) {
      clear_scene11(buf, true, rng, damp);
      buf.retina.render_catalog72(idx, Real(13.0) + Real(5.0) * rng.uniform(), Real(13.0) + Real(5.0) * rng.uniform(), rng);
      Real sp_rec[T_REF][B_AUD] = {};
      int rec_t = 0; bool started = false; Real self_a[B_AUD]={}, u_cmd[N_VOC];
      for (int t = 0; t < 160; t++) {
        buf.brain.step(buf.retina, self_a, buf.baby_tract.m_pos, Real(0), false, false, true, rng, u_cmd);
        buf.baby_tract.step(u_cmd, self_a);
        if (!started && buf.brain.v_ready > Real(1.0)) started = true;
        if (started && rec_t < T_REF) { for (int b = 0; b < B_AUD; b++) sp_rec[rec_t][b] = self_a[b]; rec_t++; }
        if (started && rec_t >= T_REF) break;
      }
      int bf = 0; Real bfv = Real(-1);
      for (int c = 0; c < 6; c++) {
        Real cf = cos_seq_var(sp_rec, buf.ref_specs[c], 0, T_REF - 2);
        if (cf > bfv) { bfv = cf; bf = c; }
      }
      if (bf == labels[idx] && bfv > Real(0.45)) ok += Real(1);
    }
    return ok / Real(w_len);
  };

  for (int w = 0; w < 11; w++) {
    for (int ep = 0; ep < 4; ep++) {
      for (int j = 0; j < 6; j++) {
        int cid = w * 6 + j;
        clear_scene11(buf, true, rng, damp);
        buf.retina.render_catalog72(cid, Real(6.0) + Real(5.0) * rng.uniform(), Real(6.0) + Real(5.0) * rng.uniform(), rng);
        run_50hz_stream11(buf, D_ECHO, buf.ref_specs[labels[cid]], T_REF, true, false, true, rng, damp);
        run_50hz_stream11(buf, T_REF + 8, nullptr, 0, true, false, true, rng, damp);
      }
    }
  }
  for (int ep = 0; ep < 2; ep++) {
    for (int j = 0; j < 6; j++) {
      int cid = 66 + j;
      clear_scene11(buf, true, rng, damp);
      buf.retina.render_catalog72(cid, Real(6.0) + Real(5.0) * rng.uniform(), Real(6.0) + Real(5.0) * rng.uniform(), rng);
      run_50hz_stream11(buf, D_ECHO, buf.ref_specs[labels[cid]], T_REF, true, false, true, rng, damp);
      run_50hz_stream11(buf, T_REF + 8, nullptr, 0, true, false, true, rng, damp);
    }
  }
  out.wave12_2shot_acc = eval_wave(66, 6);
  for (int ep = 2; ep < 4; ep++) {
    for (int j = 0; j < 6; j++) {
      int cid = 66 + j;
      clear_scene11(buf, true, rng, damp);
      buf.retina.render_catalog72(cid, Real(6.0) + Real(5.0) * rng.uniform(), Real(6.0) + Real(5.0) * rng.uniform(), rng);
      run_50hz_stream11(buf, D_ECHO, buf.ref_specs[labels[cid]], T_REF, true, false, true, rng, damp);
      run_50hz_stream11(buf, T_REF + 8, nullptr, 0, true, false, true, rng, damp);
    }
  }
  out.wave12_4shot_acc = eval_wave(66, 6);
  out.wave1_retention  = eval_wave(0, 6);
  out.all72_acc        = eval_wave(0, 72);
  out.l1_used          = Real(buf.brain.l1_hol.active);
  out.l3_used          = Real(buf.brain.active_exp);
  out.think_max_u      = buf.brain.last_think_u;
  uint64_t th = 0xcbf29ce484222325ULL;
  mix_hash11(th, out.all72_acc); mix_hash11(th, out.wave1_retention);
  mix_hash11(th, out.wave12_2shot_acc); mix_hash11(th, out.l3_used);
  out.trace_hash = th;
}

} // namespace omni11
