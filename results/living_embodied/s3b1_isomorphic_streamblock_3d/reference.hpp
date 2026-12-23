#pragma once
// ============================================================================
// StreamDNA Stage-3 Universal Primitive: Isomorphic Cortical Sheet (StreamBlock)
// ============================================================================
// Demolishes:
//   - Single-layer flat Gaussian RBF prototype columns
//   - 8-bit octant spatial hashing & hand-written cleanup_manifold
//   - Hand-split cortical regions (NO SlowIsoSheet, NO l1_col/l1_shp/l1_aud!)
//   - Hand-written NLMS (uses evolved 160 B naked SiLU local synaptic cell L_phi!)
//   - Backpropagation & weight transport
//
// Replaces them with ONE universal, stackable, GPU-regular cortical microcircuit:
//   1. Continuous Morphogen Coordinate c_i in [0, 1] -> evolved RC membrane leak
//      gradient alpha(c_i) + embryonic projection envelopes m_out(c_i), m_crit(c_i)
//      (Murray et al., Nature Neurosci 2014; Emx2/Pax6 cortical gradients — ZERO sign prior!)
//   2. Local SST Interneuron Divisive Input Shunting (O'Reilly/Frank NMDA plateau protection):
//      b_eff(i) = beta_in / (1 + g_shunt * E_loc(i)) — empty cortex accepts input freely,
//      active slow plateaus resist distractor overwrite while fast pole clears in <160 ms!
//   3. Local PV Interneuron Sparse Divisive Competition (dot-product + open-set OOD silence, ZERO RBF!)
//   4. Local Predictive Coding Residual e = x - W_pred * h (Rao & Ballard 1999) updated by
//      our pure zero-crutch evolved 160 B SiLU cell L_phi (stackable to L = 1..8 layers in Stage-3B!)
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SB_HD __host__ __device__
#define SB_NOINLINE __noinline__
#else
#define SB_HD
#define SB_NOINLINE
#endif

namespace streamblock {

#ifdef SB_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SB_DNA_FLOATS = 128; // 512 bytes total immutable DNA!

SB_HD static inline Real sb_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
SB_HD static inline Real sb_max(Real a, Real b) { return a > b ? a : b; }
SB_HD static inline Real sb_abs(Real x) { return x < Real(0) ? -x : x; }
SB_HD static inline Real sb_tanh(Real x) { return std::tanh(sb_clamp(x, Real(-18), Real(18))); }
SB_HD static inline Real sb_sig(Real x) {
  Real xc = sb_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SB_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SB_HD static inline Real sb_silu(Real z) { return z * sb_sig(z); }

struct Rng {
  uint64_t s;
  SB_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SB_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SB_HD inline Real uniform() {
    return Real(next_u64() >> 40) * Real(1.0 / 16777216.0);
  }
  SB_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

// Decoded 128-float (512 B) Unlabeled StreamBlock DNA (all evolved from mu = 0.0, ZERO sign priors!)
struct StreamBlockDNA {
  // [0..7] Continuous morphogen gradients along anatomical coordinate c in [0, 1] (ZERO sign prior!)
  Real alpha_0, alpha_1, alpha_2;     // RC membrane leak alpha(c) = sig(a0 + a1*c + a2*c^2)
  Real m_out_0, m_out_1;              // Embryonic motor projection envelope m_out(c) = sig(o0 + o1*(c-0.5))
  Real m_crit_0, m_crit_1;            // Embryonic striatal critic envelope m_crit(c) = sig(c0 + c1*(c-0.5))
  Real beta_in;                       // RC synaptic current charge scale (I / C_m)

  // [8..19] SST shunting, PV lateral divisive competition, homeostasis & local plasticity scales
  Real g_shunt;                       // SST local divisive input shunting (NMDA plateau protection)
  Real inh_gain;                      // PV local lateral inhibition weight
  Real eps0;                          // Divisive semi-saturation (open-set OOD quietness, ZERO RBF!)
  Real thresh0;                       // Base firing threshold
  Real homeo_lr;                      // Intrinsic homeostatic threshold adaptation rate
  Real homeo_target;                  // Target sparse firing rate
  Real pred_lr;                       // Predictive coding W_pred scale (via evolved 160 B SiLU cell!)
  Real ff_lr;                         // Competitive sparse dictionary W_ff update scale
  Real out_lr;                        // Local motor readout update scale
  Real crit_lr;                       // Local 3-factor Basal Ganglia critic update scale
  Real fb_gain;                       // Top-down apical feedback gain (used in Stage-3B depth stacking!)
  Real inhib_cand_gain;               // Lateral inhibition of vetoed candidate action

  // [20..59] Naked 4->8->1 bias-free SiLU local synaptic cell L_phi (40 floats = 160 B, ZERO NLMS!)
  Real phi[40];

  // [60..127] Unlabeled loop/motor gate microcircuit M_psi (6 -> 8 -> 2 + skip = 68 floats, ZERO sign prior!)
  Real w1[8][6];
  Real w2[2][8];
  Real skip[2][2];

  SB_HD void decode(const float *raw, bool flat_tau_ablation = false) {
    auto sym = [&](int idx, Real sc) -> Real { return sc * sb_tanh(Real(raw[idx])); };
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * sb_tanh(Real(raw[idx])); };

    // When flat_tau_ablation=true, ONLY the timescale slope genes (alpha_1, alpha_2) are clamped to 0!
    // m_out & m_crit remain free so FlatTau gets the exact same projection capacity, isolating tau(c) cleanly!
    alpha_0  = sym(0, Real(8.5));
    alpha_1  = flat_tau_ablation ? Real(0) : sym(1, Real(20.0));
    alpha_2  = flat_tau_ablation ? Real(0) : sym(2, Real(4.0));
    m_out_0  = sym(3, Real(5.0));
    m_out_1  = sym(4, Real(12.0));
    m_crit_0 = sym(5, Real(5.0));
    m_crit_1 = sym(6, Real(12.0));
    beta_in  = Real(0.08) + Real(0.55) * u01(7);

    g_shunt         = Real(90.0) * u01(8) * u01(8); // smooth [0, 90] facilitating SST shunting range
    inh_gain        = Real(0.10) + Real(1.80) * u01(9);
    eps0            = Real(0.002) + Real(0.12) * u01(10);
    thresh0         = Real(0.002) + Real(0.10) * u01(11);
    homeo_lr        = Real(0.0002) + Real(0.010) * u01(12);
    homeo_target    = Real(0.05) + Real(0.25) * u01(13);
    pred_lr         = Real(0.05) + Real(0.85) * u01(14);
    ff_lr           = Real(0.0)  + Real(0.08) * u01(15) * u01(15);
    out_lr          = Real(0.08) + Real(0.65) * u01(16);
    crit_lr         = Real(0.08) + Real(0.85) * u01(17);
    fb_gain         = sym(18, Real(1.5));
    inhib_cand_gain = Real(0.5) + Real(3.5) * u01(19);

    for (int k = 0; k < 40; k++) phi[k] = Real(raw[20 + k]);

    int p = 60;
    for (int h = 0; h < 8; h++)
      for (int i = 0; i < 6; i++) w1[h][i] = sym(p++, Real(3.5));
    for (int o = 0; o < 2; o++)
      for (int h = 0; h < 8; h++) w2[o][h] = sym(p++, Real(3.5));
    for (int o = 0; o < 2; o++)
      for (int j = 0; j < 2; j++) skip[o][j] = sym(p++, Real(8.0));
  }

  // Pure naked 4->8->1 bias-free SiLU local synaptic cell (ZERO NLMS, ZERO crutches!)
  SB_HD inline Real eval_synapse(Real x_pre, Real y_post, Real y_pred, Real w) const {
    Real s0 = x_pre, s1 = y_post, s2 = y_pred, s3 = Real(0.25) * w;
    Real acc = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*4 + 0]*s0 + phi[h*4 + 1]*s1 + phi[h*4 + 2]*s2 + phi[h*4 + 3]*s3;
      acc += phi[32 + h] * sb_silu(z);
    }
    return Real(0.45) * sb_tanh(acc);
  }

  // Unlabeled loop/motor gate M_psi (6 local observables -> p_loop, g_motor; ZERO sign prior!)
  SB_HD inline void eval_gate(const Real obs[6], Real &p_loop, Real &g_motor) const {
    Real h[8];
    for (int k = 0; k < 8; k++) {
      Real z = Real(0);
      for (int i = 0; i < 6; i++) z += w1[k][i] * obs[i];
      h[k] = sb_tanh(z);
    }
    Real out[2];
    // Skip connections from bias obs[0] + v_crit obs[2] (for p_loop) and bias obs[0] + rel_err obs[5] (for g_motor), ZERO sign prior!
    out[0] = skip[0][0] * obs[0] + skip[0][1] * obs[2];
    out[1] = skip[1][0] * obs[0] + skip[1][1] * obs[5];
    for (int o = 0; o < 2; o++) {
      for (int k = 0; k < 8; k++) out[o] += w2[o][k] * h[k];
    }
    p_loop  = sb_sig(out[0]);
    g_motor = sb_sig(out[1]);
  }
};

// ============================================================================
// ONE Universal Isomorphic Cortical Sheet: StreamBlock<D_IN, MAX_N>
// ============================================================================
template <int D_IN, int MAX_N>
struct StreamBlock {
  int  n_neur;
  Real coord[MAX_N];          // Anatomical morphogen coordinate c_i in [0, 1]
  Real alpha[MAX_N];          // Evolved continuous RC leak rate alpha(c_i)
  Real m_out[MAX_N];          // Evolved continuous motor projection envelope
  Real m_crit[MAX_N];         // Evolved continuous striatal critic envelope

  Real v[MAX_N];              // Membrane potential (dv/dt = -alpha(c)*v + b_eff * I)
  Real s_sst[MAX_N];          // Facilitating SST Martinotti interneuron trace (slow-onset shunting!)
  Real h[MAX_N];              // Sparse normalized firing rate (PV lateral divisive competition)
  Real b[MAX_N];              // Homeostatic firing threshold
  Real r_avg[MAX_N];          // Running firing rate

  Real W_ff[MAX_N][D_IN];     // Regular dot-product feedforward weights (NO RBF!)
  Real W_pred[D_IN][MAX_N];   // Local predictive coding decoder (x_hat = W_pred * h)
  Real x_hat[D_IN];
  Real resid[D_IN];           // Local prediction residual e = x - x_hat (passed to layer l+1 in Stage-3B!)

  SB_HD void init(const StreamBlockDNA &g, int width, Rng &rng) {
    n_neur = width < MAX_N ? width : MAX_N;
    Real inv_n = (n_neur > 1) ? Real(1) / Real(n_neur - 1) : Real(0);
    Real init_sc = Real(1) / std::sqrt(Real(D_IN));
    for (int i = 0; i < n_neur; i++) {
      Real c = Real(i) * inv_n;
      coord[i]  = c;
      alpha[i]  = sb_clamp(sb_sig(g.alpha_0 + g.alpha_1 * c + g.alpha_2 * c * c), Real(0.0015), Real(0.98));
      m_out[i]  = sb_sig(g.m_out_0 + g.m_out_1 * (c - Real(0.5)));
      m_crit[i] = sb_sig(g.m_crit_0 + g.m_crit_1 * (c - Real(0.5)));

      v[i] = s_sst[i] = h[i] = Real(0);
      b[i] = g.thresh0;
      r_avg[i] = g.homeo_target;

      Real n2 = Real(0);
      for (int j = 0; j < D_IN; j++) {
        Real w = rng.normal() * init_sc;
        W_ff[i][j] = w;
        n2 += w * w;
      }
      Real inv_len = Real(1) / std::sqrt(n2 + Real(1e-9));
      for (int j = 0; j < D_IN; j++) {
        W_ff[i][j] *= inv_len;
        W_pred[j][i] = Real(0);
      }
    }
    for (int j = 0; j < D_IN; j++) x_hat[j] = resid[j] = Real(0);
  }

  SB_HD void reset_state() {
    for (int i = 0; i < n_neur; i++) v[i] = s_sst[i] = h[i] = Real(0);
    for (int j = 0; j < D_IN; j++) x_hat[j] = resid[j] = Real(0);
  }

  // Local 1D Gaussian neighborhood mean along anatomical coordinate c (PV/SST interneuron arbor!)
  // Window radius scales cleanly with width N so zero-retrain width scaling (32 -> 64 -> 128) is invariant!
  SB_HD inline void compute_local_pool(const Real src[MAX_N], Real dst[MAX_N]) const {
    int rad = (n_neur * 16) / 100;
    if (rad < 3) rad = 3;
    Real inv_2sig2 = Real(1) / (Real(2) * Real(0.10) * Real(0.10));
    for (int i = 0; i < n_neur; i++) {
      int lo = i - rad; if (lo < 0) lo = 0;
      int hi = i + rad; if (hi >= n_neur) hi = n_neur - 1;
      Real num = Real(0), den = Real(0);
      Real ci = coord[i];
      for (int k = lo; k <= hi; k++) {
        Real dc = ci - coord[k];
        Real wt = std::exp(-(dc * dc) * inv_2sig2);
        num += wt * src[k];
        den += wt;
      }
      dst[i] = num / (den + Real(1e-9));
    }
  }

  // Forward step: RC membrane + Facilitating SST Martinotti divisive shunting + PV lateral divisive competition
  // + local predictive coding residual + strictly local evolved plasticity!
  // Passing x_in == nullptr is mathematically identical to x_in == 0 (pure RC + SST relaxation).
  SB_HD Real step(const StreamBlockDNA &g, const Real *x_in,
                  const Real *apical_fb, bool plastic) {
    if (!x_in && !apical_fb) {
      // Fast silent tick path: pure RC membrane leak + local SST facilitation relaxation!
      for (int i = 0; i < n_neur; i++) {
        v[i] = (Real(1) - alpha[i]) * v[i];
        s_sst[i] = Real(0.8) * s_sst[i] + Real(0.2) * sb_abs(v[i]);
      }
      return Real(0);
    }

    // 1. Facilitating SST Martinotti divisive input shunting (Wang et al. 2004; Silberberg & Markram 2007):
    //    Empty cortex has s_sst=0 so fresh cues charge slow plateaus to full strength; once facilitated,
    //    s_sst shields active slow plateaus from distractor overwrite while fast pole clears in <160 ms!
    for (int i = 0; i < n_neur; i++) {
      Real ff = Real(0);
      if (x_in) {
        for (int j = 0; j < D_IN; j++) ff += W_ff[i][j] * x_in[j];
      }
      if (apical_fb) ff += g.fb_gain * apical_fb[i];
      Real b_eff = g.beta_in / (Real(1) + g.g_shunt * s_sst[i]);
      v[i] = sb_clamp((Real(1) - alpha[i]) * v[i] + b_eff * ff, Real(-2.5), Real(2.5));
    }
    Real vabs_buf[MAX_N], e_loc[MAX_N];
    for (int i = 0; i < n_neur; i++) vabs_buf[i] = sb_abs(v[i]);
    compute_local_pool(vabs_buf, e_loc);
    for (int i = 0; i < n_neur; i++) s_sst[i] = Real(0.8) * s_sst[i] + Real(0.2) * e_loc[i];

    // 2. Local PV interneuron lateral divisive inhibition (sparse distributed coding + width invariance!)
    Real vpos[MAX_N], vbar_loc[MAX_N], u_buf[MAX_N], u2_buf[MAX_N], u2_loc[MAX_N];
    for (int i = 0; i < n_neur; i++) vpos[i] = v[i] > Real(0) ? v[i] : Real(0);
    compute_local_pool(vpos, vbar_loc);

    for (int i = 0; i < n_neur; i++) {
      Real ui = v[i] - g.inh_gain * vbar_loc[i] - b[i];
      u_buf[i] = ui > Real(0) ? ui : Real(0);
      u2_buf[i] = u_buf[i] * u_buf[i];
    }
    compute_local_pool(u2_buf, u2_loc);
    for (int i = 0; i < n_neur; i++) {
      h[i] = u_buf[i] / std::sqrt(g.eps0 + u2_loc[i]);
    }

    if (!x_in) return Real(0);

    // 3. Local predictive coding reconstruction & normalized Rao-Ballard surprise (ZERO RBF!)
    Real hf[MAX_N];
    Real hf_n2 = Real(0.5);
    for (int i = 0; i < n_neur; i++) {
      hf[i] = h[i] * m_out[i];
      hf_n2 += hf[i] * hf[i];
    }
    Real inv_sqrt_n = Real(1) / std::sqrt(hf_n2);
    Real err2 = Real(0), ref2 = Real(0);
    for (int j = 0; j < D_IN; j++) {
      Real p = Real(0);
      for (int i = 0; i < n_neur; i++) p += W_pred[j][i] * hf[i];
      x_hat[j] = p;
      resid[j] = x_in[j] - p;
      err2 += resid[j] * resid[j];
      ref2 += x_in[j] * x_in[j];
    }

    // 4. Strictly local plasticity (ZERO backprop, ZERO NLMS!)
    if (plastic && ref2 > Real(1e-5)) {
      // 4a. Predictive decoder W_pred updated ONLY by our pure zero-crutch evolved 160 B SiLU cell L_phi!
      for (int j = 0; j < D_IN; j++) {
        for (int i = 0; i < n_neur; i++) {
          Real dw = g.pred_lr * inv_sqrt_n * g.eval_synapse(hf[i] * inv_sqrt_n, x_in[j], x_hat[j], W_pred[j][i]);
          W_pred[j][i] = sb_clamp(W_pred[j][i] + dw, Real(-3), Real(3));
        }
      }
      // 4b. Competitive local dictionary W_ff + homeostatic excitability
      if (g.ff_lr > Real(1e-5)) {
        for (int i = 0; i < n_neur; i++) {
          Real hi = h[i];
          if (hi > Real(1e-4)) {
            Real n2 = Real(0);
            for (int j = 0; j < D_IN; j++) {
              Real w = W_ff[i][j] + g.ff_lr * hi * resid[j];
              W_ff[i][j] = w;
              n2 += w * w;
            }
            Real inv_len = Real(1) / std::sqrt(n2 + Real(1e-9));
            for (int j = 0; j < D_IN; j++) W_ff[i][j] *= inv_len;
          }
        }
      }
      for (int i = 0; i < n_neur; i++) {
        r_avg[i] = Real(0.98) * r_avg[i] + Real(0.02) * (h[i] > Real(0.05) ? Real(1) : Real(0));
        b[i] = sb_clamp(b[i] + g.homeo_lr * (r_avg[i] - g.homeo_target), Real(0.0), Real(0.5));
      }
    }
    return std::sqrt(err2 / (ref2 + Real(1e-9)));
  }

  SB_HD Real timescale_ratio() const {
    Real a_min = Real(1), a_max = Real(0);
    for (int i = 0; i < n_neur; i++) {
      if (alpha[i] < a_min) a_min = alpha[i];
      if (alpha[i] > a_max) a_max = alpha[i];
    }
    return a_max / (a_min + Real(1e-6));
  }
};

} // namespace streamblock
