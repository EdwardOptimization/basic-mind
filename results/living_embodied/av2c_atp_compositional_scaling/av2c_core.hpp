#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define AV2C_HD __host__ __device__
#else
#define AV2C_HD
#endif

namespace av2c {

#ifdef AV_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD = 80;
constexpr int N_VOC = 4;
constexpr int B_AUD = 8;
constexpr int B_VIS = 8;
constexpr int K_MAX = 64;             // True scaling up: cap = 8 -> 16 -> 32 -> 64!
constexpr int J_MAX = 2 * K_MAX + 1;  // 129
constexpr int MAX_LIFE_CONCEPTS = 40; // For 36-concept lifelong & 6x6 compositional blind scaling

AV2C_HD inline Real av_sqrt(Real x) { return std::sqrt(x); }
AV2C_HD inline Real av_exp(Real x) { return std::exp(x); }
AV2C_HD inline Real av_tanh(Real x) { return std::tanh(x); }
AV2C_HD inline Real av_abs(Real x) { return std::fabs(x); }
AV2C_HD inline Real av_log1p(Real x) { return std::log1p(x); }
AV2C_HD inline Real av_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
AV2C_HD inline Real av_soft(Real x) { return x / av_sqrt(Real(1) + x * x); }
AV2C_HD inline Real av_gate(Real x) { return Real(0.5) + Real(0.5) * av_tanh(x); }
AV2C_HD inline Real av_symlog(Real x) {
  Real ax = av_abs(x);
  Real l = av_log1p(ax);
  return x < Real(0) ? -l : l;
}

struct Rng {
  uint64_t s;
  AV2C_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  AV2C_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  AV2C_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  AV2C_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return av_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

struct Gene {
  bool use_atp;      // (arm & 1) != 0
  bool use_subspace; // arm >= 2: Selective per-dimension beta_kj + soft co-activation c_lat!
  Real b[60];
  Real W[2][2];
  Real U[2][3];
  Real alpha[2];
  Real lr_V, gamma_V;
  Real eps0, theta_grow, myelin_rate, myelin_thresh;
  Real c_lat;    // Lateral competition weight in [0.05, 1.0] (allows factor superposition!)
  Real ard_rate; // Per-dimension variance relaxation rate for subspace discovery!
  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  AV2C_HD void load(const float *g, int arm) {
    use_atp = (arm & 1) != 0;
    use_subspace = (arm >= 2);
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
    theta_grow = Real(0.10) + Real(1.30) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[71])));
    myelin_rate = Real(0.002) + Real(0.098) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[72])));
    myelin_thresh = Real(0.18) + Real(0.72) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[73])));
    c_lat = use_subspace ? (Real(0.05) + Real(0.95) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[74])))) : Real(1);
    ard_rate = use_subspace ? (Real(0.005) + Real(0.195) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[75])))) : Real(0);

    leak = Real(0.00001) + Real(0.00044) * av_gate(b[28] - Real(0.6));
    fast = Real(0.01) + Real(0.28) * av_gate(b[29]);
    slow = Real(0.0004) + Real(0.022) * av_gate(b[30]);
    bal = Real(0.015) + Real(1.8) * av_gate(b[31] - Real(0.85));
    trace = Real(0.48) + Real(0.51) * av_gate(Real(0.64) + b[34]);
    rate = Real(0.01) + Real(0.17) * av_gate(b[44] - Real(0.45));
    rho = Real(0.96) * av_gate(Real(0.72) + b[45]);
    white = av_sqrt(Real(1) - rho * rho);
    initial = Real(0.30) + Real(2.70) * av_gate(b[46] - Real(0.45));
    pull = Real(0.014) * av_gate(b[47] - Real(0.55));
    sharpen = Real(0.005) + Real(0.095) * av_gate(b[48]);
    base = Real(0.004) + Real(0.09) * av_gate(b[58] - Real(0.45));
  }

  AV2C_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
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
  AV2C_HD void reset() { mu = Real(0); var = Real(0.01); }
  AV2C_HD Real scale() const { return av_sqrt(var) + Real(0.05); }
  AV2C_HD Real read(Real s, bool first, bool adapt) {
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
  Syn syn[J_MAX];
  Real m_pos, prev_u, power, cross, r, color;
};

struct AV2CBrain {
  Gene g;
  int cap, active, cooldown;
  bool first_step;
  Real nov;
  Sensor vis_s[B_VIS], aud_s[B_AUD];
  Real echo[B_AUD], prev_aud[B_AUD];
  Real center[K_MAX][B_VIS];
  Real beta_d[K_MAX][B_VIS]; // Per-dimension sharpness (tied equal in Isotropic, selective in Subspace!)
  Real value[K_MAX], rho_col[K_MAX], myelin[K_MAX], p_col[K_MAX];
  Real h[K_MAX][2];
  Real feat[J_MAX];
  Real baseline, smooth, Vprev, delta, E_err, mod;
  Real total_act, weighted_mastery;
  // Runtime biological ATP telemetry per tick
  Real atp_col, atp_remodel, atp_dither, atp_total;
  Channel ch[N_VOC];

  AV2C_HD void init(const float *dna, int arm, int capacity = 16) {
    g.load(dna, arm);
    cap = capacity > K_MAX ? K_MAX : capacity;
    active = 0; // Born with 0 active columns!
    cooldown = 0;
    first_step = true;
    nov = baseline = smooth = Vprev = delta = E_err = mod = Real(0);
    total_act = weighted_mastery = Real(0);
    atp_col = atp_remodel = atp_dither = atp_total = Real(0);
    for (int j = 0; j < B_VIS; j++) vis_s[j].reset();
    for (int j = 0; j < B_AUD; j++) { aud_s[j].reset(); echo[j] = prev_aud[j] = Real(0); }
    for (int k = 0; k < K_MAX; k++) {
      for (int j = 0; j < B_VIS; j++) { center[k][j] = Real(0); beta_d[k][j] = g.initial; }
      value[k] = rho_col[k] = myelin[k] = p_col[k] = h[k][0] = h[k][1] = Real(0);
    }
    for (int i = 0; i < N_VOC; i++) {
      ch[i].vel.reset();
      ch[i].dq = ch[i].m_pos = ch[i].prev_u = ch[i].r = ch[i].color = Real(0);
      ch[i].power = ch[i].cross = Real(0.0004);
      for (int j = 0; j < J_MAX; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
    }
  }

  AV2C_HD void tick(const Real vis_raw[B_VIS], const Real aud_raw[B_AUD],
                    const Real m_pos[N_VOC], const Real m_vel[N_VOC],
                    const Real noise[N_VOC], bool adapt, bool plastic, bool listen_mode,
                    Real out_u[N_VOC]) {
    Real f_vis[B_VIS];
    for (int j = 0; j < B_VIS; j++) f_vis[j] = vis_s[j].read(vis_raw[j], first_step, adapt);

    Real aud_rel[B_AUD];
    Real aud_low = Real(0), aud_high = Real(0), da_norm2 = Real(0);
    for (int j = 0; j < B_AUD; j++) {
      aud_rel[j] = aud_s[j].read(aud_raw[j], first_step, adapt);
      if (j < 4) aud_low += aud_rel[j]; else aud_high += aud_rel[j];
      Real da = aud_raw[j] - prev_aud[j];
      da_norm2 += da * da;
      prev_aud[j] = aud_raw[j];
    }
    aud_low *= Real(0.25); aud_high *= Real(0.25);
    Real da_mag = av_sqrt(da_norm2);

    if (listen_mode) {
      for (int j = 0; j < B_AUD; j++) echo[j] = Real(0.82) * echo[j] + Real(0.18) * aud_raw[j];
    } else if (!adapt) {
      for (int j = 0; j < B_AUD; j++) echo[j] = Real(0);
    }

    Real echo_e2 = Real(0);
    for (int j = 0; j < B_AUD; j++) echo_e2 += echo[j] * echo[j];
    bool has_echo = (!listen_mode) && adapt && (echo_e2 > Real(0.01));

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
      if (adapt) {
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

    // Weighted distance d2_w[k] = sum_j beta_d[k][j] * (f_j - center[k][j])^2
    // Raw Euclidean d2_raw[k] for novelty recruitment
    Real d2_raw[K_MAX], d2_w[K_MAX];
    Real d_min = Real(1e9);
    for (int k = 0; k < active; k++) {
      Real sr = Real(0), sw = Real(0);
      for (int j = 0; j < B_VIS; j++) {
        Real e = f_vis[j] - center[k][j];
        Real e2 = e * e;
        sr += e2;
        sw += beta_d[k][j] * e2;
      }
      d2_raw[k] = sr;
      d2_w[k] = sw;
      if (sr < d_min) d_min = sr;
    }

    if (adapt) {
      if (cooldown > 0) cooldown--;
      Real vis_e2 = Real(0);
      for (int j = 0; j < B_VIS; j++) vis_e2 += f_vis[j] * f_vis[j];
      if (active == 0) {
        if (vis_e2 > Real(0.04)) {
          int k = active++;
          for (int j = 0; j < B_VIS; j++) { center[k][j] = f_vis[j]; beta_d[k][j] = g.initial; }
          d2_raw[k] = d2_w[k] = d_min = nov = Real(0);
          cooldown = 30;
        }
      } else {
        Real cd = d_min > Real(16) ? Real(16) : d_min;
        nov = Real(0.88) * nov + Real(0.12) * cd;
        if (active < cap && cooldown == 0 && nov > g.theta_grow && vis_e2 > Real(0.04)) {
          int k = active++;
          for (int j = 0; j < B_VIS; j++) { center[k][j] = f_vis[j]; beta_d[k][j] = g.initial; }
          value[k] = rho_col[k] = myelin[k] = h[k][0] = h[k][1] = Real(0);
          d2_raw[k] = d2_w[k] = d_min = nov = Real(0);
          cooldown = 30;
        }
      }
    }

    // Zero-Softmax Divisive Lateral Inhibition with evolved co-activation weight c_lat!
    // p_k = a_k / (eps0 + a_k + c_lat * sum_{m != k} a_m)
    total_act = Real(0);
    weighted_mastery = Real(0);
    Real vt = Real(0);
    if (active > 0) {
      Real a_raw[K_MAX];
      Real sum_a = Real(0);
      for (int k = 0; k < active; k++) {
        Real ak = av_exp(-d2_w[k]);
        a_raw[k] = ak;
        sum_a += ak;
      }
      for (int k = 0; k < active; k++) {
        Real ak = a_raw[k];
        Real den = g.eps0 + ak + g.c_lat * (sum_a - ak);
        p_col[k] = ak / den;
        total_act += p_col[k];
        weighted_mastery += p_col[k] * rho_col[k];
        vt += p_col[k] * value[k];
      }
    }
    for (int k = active; k < cap; k++) p_col[k] = Real(0);

    if (has_echo) {
      delta = (r_int - baseline) + g.gamma_V * (vt - Vprev);
      Vprev = vt;
      mod = av_tanh(g.b[56] * delta);
      if (adapt && plastic) {
        for (int k = 0; k < active; k++) {
          Real plast_k = Real(1) - Real(0.96) * myelin[k];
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
    Real target_beta_base = Real(0.30) + Real(4.50) * av_gate(g.b[49] + g.b[50] * speed);
    Real jitter_col = (adapt && !listen_mode)
                          ? Real(0.04) * av_gate(g.b[39]) * av_soft(randomSum / av_sqrt(Real(N_VOC)))
                          : Real(0);

    int dyn = 2 * cap;
    Real fire_atp = Real(0);
    for (int k = 0; k < active; k++) {
      Real pk = p_col[k];
      Real e0 = h[k][0], i0 = h[k][1];
      Real r0 = g.W[0][0]*e0 + g.W[0][1]*i0 + g.U[0][0]*pk + g.U[0][1]*aud_low + g.U[0][2]*aud_high + jitter_col;
      Real r1 = g.W[1][0]*e0 + g.W[1][1]*i0 + g.U[1][0]*pk + g.U[1][1]*aud_low + g.U[1][2]*aud_high - jitter_col;
      h[k][0] = (Real(1) - g.alpha[0])*e0 + g.alpha[0]*av_tanh(r0);
      h[k][1] = (Real(1) - g.alpha[1])*i0 + g.alpha[1]*av_tanh(r1);
      fire_atp += av_sqrt(pk * (h[k][0]*h[k][0] + h[k][1]*h[k][1]) + Real(1e-8));

      if (has_echo && plastic) {
        rho_col[k] += Real(0.05) * pk * (match_t - rho_col[k]);
        Real m_tgt = av_gate(Real(7) * (rho_col[k] - g.myelin_thresh));
        Real mr = (m_tgt < myelin[k]) ? (Real(2.5) * g.myelin_rate) : g.myelin_rate;
        myelin[k] += mr * pk * (m_tgt - myelin[k]);
      }

      if (adapt && !listen_mode) {
        Real plast_k = Real(1) - Real(0.96) * myelin[k];
        Real col_tgt_beta = target_beta_base * (Real(0.35) + Real(1.15) * rho_col[k]);
        if (g.use_subspace) {
          // Per-dimension unsupervised Automatic Relevance Determination (ARD):
          // consistent dims sharpen (beta ↑), varying dims relax (beta ↓) -> factorized subspaces!
          for (int j = 0; j < B_VIS; j++) {
            Real ej = f_vis[j] - center[k][j];
            Real ej2 = ej * ej;
            Real db = g.sharpen * pk * plast_k * (col_tgt_beta - beta_d[k][j])
                      - g.ard_rate * pk * plast_k * ej2 * beta_d[k][j];
            beta_d[k][j] = av_clamp(beta_d[k][j] + db, Real(0.02), Real(8.0));
            center[k][j] += g.pull * pk * plast_k * ej;
          }
        } else {
          // Isotropic scalar beta (all 8 dims tied equal)
          Real b_new = av_clamp(beta_d[k][0] + g.sharpen * pk * plast_k * (col_tgt_beta - beta_d[k][0]),
                                Real(0.15), Real(8.0));
          for (int j = 0; j < B_VIS; j++) {
            beta_d[k][j] = b_new;
            center[k][j] += g.pull * pk * plast_k * (f_vis[j] - center[k][j]);
          }
        }
      }
      feat[2 * k] = pk * h[k][0];
      feat[2 * k + 1] = pk * h[k][1];
    }
    for (int k = active; k < cap; k++) { feat[2*k] = Real(0); feat[2*k+1] = Real(0); }

    Real remod_sum = Real(0), dither_sum = Real(0);
    int n_feat = dyn + 1;
    for (int i = 0; i < N_VOC; i++) {
      Channel &c = ch[i];
      auto ch_g = [&](int j) -> Real { return av_gate(g.b[j] + g.b[j+1]*c.r + g.b[j+2]*mean_r); };
      Real m_gain = Real(0.12) + Real(2.48) * ch_g(35);
      Real mastery_quiet = Real(1) - av_gate(g.b[57]) * av_clamp(weighted_mastery, Real(0), Real(1));
      Real sigma = (adapt && !listen_mode) ? (Real(0.010) + Real(0.24) * ch_g(38) * mastery_quiet) : Real(0);
      Real p_lr = Real(0.02) + Real(1.98) * ch_g(41);
      Real xi = (adapt && !listen_mode) ? (sigma * c.color) : Real(0);
      c.dq = c.vel.read(m_vel[i], first_step, adapt);

      Real u = Real(0);
      // Only loop over active columns + proprio slot for both O(active) speed & zero silent-column rewrite!
      int active_dyn = 2 * active;
      for (int j = 0; j <= active_dyn; j++) {
        int slot = (j == active_dyn) ? dyn : j;
        Real pre = (slot == dyn) ? (av_clamp(total_act, Real(0), Real(1)) * c.dq) : feat[slot];
        Syn &s = c.syn[slot];
        u += s.w * pre;
        if (plastic && has_echo) {
          Real plast_k = Real(1);
          if (slot < dyn) {
            int col_idx = slot >> 1;
            // Myelination lock + silence-skip prevents BOTH overwrite AND wasted remodeling ATP!
            if (p_col[col_idx] < Real(0.02)) continue;
            plast_k = Real(1) - Real(0.96) * myelin[col_idx];
          }
          Real tau = (slot == dyn ? g.bal : Real(1)) * plast_k;
          Real ue = mod * p_lr * s.e;
          Real dw, ds1, ds2;
          g.change(s.w, s.s1, s.s2, ue, ctx, tau, dw, ds1, ds2);
          Real w_new = av_clamp(s.w + dw, Real(-8), Real(8));
          remod_sum += av_abs(w_new - s.w);
          s.w = w_new;
          s.s1 = av_clamp(s.s1 + ds1, Real(-4), Real(4));
          s.s2 = av_clamp(s.s2 + ds2, Real(-4), Real(4));
          Real post = xi;
          Real e_new = g.trace * s.e + s.lag;
          s.lag = pre * post;
          s.e = av_clamp(e_new, Real(-4), Real(4));
        } else if (listen_mode) {
          s.e *= Real(0.5); s.lag = Real(0);
        }
      }
      Real act_u = listen_mode ? Real(0) : av_tanh(m_gain * u + xi);
      out_u[i] = act_u;
      c.prev_u = act_u;
      dither_sum += sigma * sigma + Real(0.08) * act_u * act_u;
    }

    // Biological runtime ATP bill (column upkeep + neural firing + synaptic remodeling + vocal effort)
    atp_col = Real(0.15) * (Real(active) / Real(16)) + Real(0.50) * (fire_atp / Real(8));
    atp_remodel = Real(120) * (remod_sum / Real(N_VOC * 33));
    atp_dither = Real(1.5) * (dither_sum / Real(N_VOC));
    atp_total = atp_col + atp_remodel + atp_dither;
    first_step = false;
  }
};

struct CompWorld {
  Real Q_throat[N_VOC][N_VOC];
  Real ch_gain[N_VOC];
  Real m_pos[N_VOC], m_vel[N_VOC], prev_u[N_VOC];
  Real room[B_AUD];
  // Factorized compositional continuous world: G x G grid!
  // Factor A (vis[0..3]) -> low vocal dims y[0..1] (Formant 1 / tilt)
  // Factor B (vis[4..7]) -> high vocal dims y[2..3] (Formant 2 / brightness)
  int grid_G;
  Real facA_vis[6][4], facB_vis[6][4];
  Real facA_voc[6][2], facB_voc[6][2];
  // Truly OOD (> 1) concepts
  Real ood_vis[2][B_VIS];
  // Arbitrary lifelong concepts (up to 36 distinct concepts for S1 lifelong scaling!)
  Real life_vis[MAX_LIFE_CONCEPTS][B_VIS];
  Real life_voc[MAX_LIFE_CONCEPTS][N_VOC];

  AV2C_HD void init(uint64_t seed, int G_dim = 4) {
    grid_G = G_dim;
    Rng rng(seed);
    // Random 4x4 orthogonal throat matrix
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

    // Draw well-separated Factor A (4D) & Factor B (4D) visual prototypes + vocal targets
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
        Real ang = Real(6.2831853) * (Real(m) / Real(grid_G)) + Real(0.2) * rng.normal();
        voc_arr[m][0] = Real(0.75) * std::cos(ang);
        voc_arr[m][1] = Real(0.75) * std::sin(ang);
      }
    };
    draw_factors(facA_vis, facA_voc);
    draw_factors(facB_vis, facB_voc);

    // Draw 2 OOD (>1) vectors far from all combinations
    for (int o = 0; o < 2; o++) {
      for (int tr = 0; tr < 64; tr++) {
        Real n2 = Real(0);
        for (int j = 0; j < B_VIS; j++) { ood_vis[o][j] = rng.normal(); n2 += ood_vis[o][j]*ood_vis[o][j]; }
        Real inv = Real(1.35) / av_sqrt(n2 + Real(1e-8)); // Slightly outside unit manifold
        for (int j = 0; j < B_VIS; j++) ood_vis[o][j] *= inv;
        bool ok = true;
        for (int s = 0; s < grid_G && ok; s++) {
          for (int c = 0; c < grid_G; c++) {
            Real d2 = Real(0);
            for (int j = 0; j < 4; j++) {
              Real ea = ood_vis[o][j] - Real(0.70710678) * facA_vis[s][j];
              Real eb = ood_vis[o][4+j] - Real(0.70710678) * facB_vis[c][j];
              d2 += ea*ea + eb*eb;
            }
            if (d2 < Real(1.6)) { ok = false; break; }
          }
        }
        if (ok) break;
      }
    }

    // Draw 36 arbitrary lifelong sequential concepts for S1 scaling test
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
          if (dot > Real(0.62)) { ok = false; break; }
        }
        if (ok) break;
      }
      Real nv = Real(0);
      for (int i = 0; i < N_VOC; i++) { life_voc[m][i] = rng.normal(); nv += life_voc[m][i]*life_voc[m][i]; }
      Real iv = Real(0.85) / av_sqrt(nv + Real(1e-8));
      for (int i = 0; i < N_VOC; i++) life_voc[m][i] *= iv;
    }
  }

  AV2C_HD void synthesize_cochlea(const Real y_vec[N_VOC], Real spec[B_AUD], Real &amp_out) const {
    Real mag = av_sqrt(y_vec[0]*y_vec[0] + y_vec[1]*y_vec[1] + y_vec[2]*y_vec[2] + y_vec[3]*y_vec[3]);
    if (mag <= Real(0.06)) {
      amp_out = Real(0);
      for (int b = 0; b < B_AUD; b++) spec[b] = Real(0);
      return;
    }
    Real amp = av_tanh(Real(1.4) * (mag - Real(0.06)));
    amp_out = amp;
    // Factorized dual-formant acoustic physics:
    // y[0..1] drives Low Formant 1 (bands 0..3); y[2..3] drives High Formant 2 (bands 4..7)!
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

  AV2C_HD void combo_vis(int s, int c, Rng &rng, Real out[B_VIS]) const {
    for (int j = 0; j < 4; j++) {
      out[j]     = Real(0.70710678) * facA_vis[s][j] + Real(0.025) * rng.normal();
      out[4 + j] = Real(0.70710678) * facB_vis[c][j] + Real(0.025) * rng.normal();
    }
  }
  AV2C_HD void combo_sound(int s, int c, Real spec[B_AUD]) const {
    Real y[N_VOC] = {facA_voc[s][0], facA_voc[s][1], facB_voc[c][0], facB_voc[c][1]};
    Real a = Real(0);
    synthesize_cochlea(y, spec, a);
  }
  AV2C_HD void step_physics(const Real u_cmd[N_VOC], const Real teach[B_AUD], Rng &rng,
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

AV2C_HD inline Real spec_match_c(const Real a[B_AUD], const Real b[B_AUD]) {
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

struct AV2CResult {
  Real fitness;
  Real skill_raw;
  Real seen_b1_retain;    // Block 1 (6 combos) retained AFTER Block 2 (anti-overwrite!)
  Real seen_b2_match;     // Block 2 (6 combos)
  Real unseen_combo_match;// 4 HELD-OUT ZERO-SHOT COMPOSITIONAL COMBINATIONS (intelligence vs rote!)
  Real ood_amp;           // >1 truly unknown vocal amp
  Real ood_silence;       // >1 truly unknown silence rate
  Real mean_atp;          // Lifetime mean ATP cost
  Real mean_atp_remodel;  // Synaptic remodeling ATP (anti-overwrite signature!)
  Real active_cols;       // Columns recruited (compressed below 12 combos?)
  Real beta_anisotropy;   // Mean std(beta_d[k]) / mean(beta_d[k]) proving subspace factorization!
  // Blind scaling metrics (populated on CPU blind exam across cap=8,16,32,64!)
  Real life36_mean_match;
  Real life36_early12_retain;
  Real life36_mastered_cnt; // out of 36
  Real life36_active_cols;
  Real grid6x6_seen_match;
  Real grid6x6_unseen_match;// 12 HELD-OUT ZERO-SHOT COMBINATIONS on 6x6=36 grid!
  uint64_t trace_hash;
};

AV2C_HD inline void readout_vec_c(const AV2CBrain &src_b, const CompWorld &src_w,
                                  AV2CBrain &br, CompWorld &w,
                                  const Real target_vis[B_VIS], const Real target_aud[B_AUD],
                                  uint64_t seed, Real &match_out, Real &amp_out, uint64_t &hash_io) {
  br = src_b; w = src_w;
  Rng rng(seed);
  for (int i = 0; i < N_VOC; i++) { w.m_pos[i] = w.m_vel[i] = w.prev_u[i] = Real(0); }
  for (int b = 0; b < B_AUD; b++) w.room[b] = Real(0);
  for (int k = 0; k < br.cap; k++) { br.h[k][0] = br.h[k][1] = Real(0); }
  Real zero_s[B_AUD]{}, nz[N_VOC]{}, u[N_VOC]{}, vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{};
  Real sm = Real(0), sa = Real(0);
  int cnt = 0;
  for (int t = 0; t < 80; t++) {
    for (int j = 0; j < B_VIS; j++) vis[j] = target_vis[j] + Real(0.025) * rng.normal();
    Real s_amp = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, s_amp);
    br.tick(vis, aud, w.m_pos, w.m_vel, nz, false, false, false, u);
    if (t >= 30) {
      sm += spec_match_c(self_s, target_aud);
      sa += s_amp; cnt++;
      int q = int(u[0] * Real(10000));
      hash_io = (hash_io ^ uint64_t(q + 32768)) * 1099511628211ULL;
    }
  }
  match_out = sm / Real(cnt);
  amp_out = sa / Real(cnt);
}

AV2C_HD inline AV2CResult evaluate_av2c_buf(AV2CBrain &br, AV2CBrain &br_c, CompWorld &w, CompWorld &w_c,
                                            const float *dna, int arm, uint64_t seed,
                                            int cap_override = 12, bool run_scaling_suite = false) {
  w.init(seed, 4);
  br.init(dna, arm, cap_override);
  Rng rng(seed ^ 0x517cc1b727220a95ULL);

  Real vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{}, teach_s[B_AUD]{}, zero_s[B_AUD]{}, u[N_VOC]{}, nz[N_VOC]{};
  uint64_t th = 1469598103934665603ULL;
  Real atp_sum = Real(0), rem_sum = Real(0);
  int atp_cnt = 0;

  // Phase 1: Vocal Babbling (10 s = 500 ticks)
  for (int t = 0; t < 500; t++) {
    for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
    for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng.normal();
    Real sa = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, sa);
    br.tick(vis, aud, w.m_pos, w.m_vel, nz, true, true, false, u);
    atp_sum += br.atp_total; rem_sum += br.atp_remodel; atp_cnt++;
  }

  // Phase 2: Sequential 2-Block Compositional Teaching (4x4 grid, holding out 4 diagonals (0,0),(1,1),(2,2),(3,3)!)
  // Block 1 (first 6 off-diagonal combos) -> Block 2 (next 6 off-diagonal combos)
  // Directly pressures BOTH Anti-Overwrite Retention (Block 1 after Block 2) AND Compositional Factorization!
  constexpr int B1[6][2] = {{0,1},{0,2},{1,0},{1,3},{2,0},{3,1}};
  constexpr int B2[6][2] = {{0,3},{1,2},{2,1},{2,3},{3,0},{3,2}};
  auto teach_block = [&](const int blk[6][2], int n_rounds) {
    for (int r = 0; r < n_rounds; r++) {
      int ord[6] = {0,1,2,3,4,5};
      for (int k = 5; k > 0; k--) {
        int sw = int(rng.next_u64() % uint64_t(k + 1));
        int tmp = ord[k]; ord[k] = ord[sw]; ord[sw] = tmp;
      }
      for (int idx = 0; idx < 6; idx++) {
        int s = blk[ord[idx]][0], c = blk[ord[idx]][1];
        w.combo_sound(s, c, teach_s);
        for (int tt = 0; tt < 95; tt++) {
          bool listen = (tt < 30);
          for (int i = 0; i < N_VOC; i++) nz[i] = rng.normal();
          w.combo_vis(s, c, rng, vis);
          Real sa = Real(0);
          w.step_physics(u, listen ? teach_s : zero_s, rng, aud, self_s, sa);
          br.tick(vis, aud, w.m_pos, w.m_vel, nz, true, true, listen, u);
          atp_sum += br.atp_total; rem_sum += br.atp_remodel; atp_cnt++;
        }
      }
    }
  };
  teach_block(B1, 3);
  teach_block(B2, 3);

  AV2CResult res{};
  res.mean_atp = atp_sum / Real(atp_cnt);
  res.mean_atp_remodel = rem_sum / Real(atp_cnt);
  res.active_cols = Real(br.active);

  // Measure per-dimension beta anisotropy (proves subspace discovery vs isotropic rote balls!)
  Real aniso = Real(0);
  for (int k = 0; k < br.active; k++) {
    Real mn = Real(0);
    for (int j = 0; j < B_VIS; j++) mn += br.beta_d[k][j];
    mn /= Real(B_VIS);
    Real v = Real(0);
    for (int j = 0; j < B_VIS; j++) { Real d = br.beta_d[k][j] - mn; v += d*d; }
    aniso += av_sqrt(v / Real(B_VIS)) / (mn + Real(1e-6));
  }
  res.beta_anisotropy = br.active > 0 ? (aniso / Real(br.active)) : Real(0);

  // Pure-Readout Exam: Block 1 Retention, Block 2 Acquisition, 4 Held-Out Unseen Combos, 2 OOD Silence!
  Real b1_m = Real(0), b2_m = Real(0), uc_m = Real(0), ood_a = Real(0), ood_s = Real(0);
  Real tv[B_VIS], ta[B_AUD];
  for (int idx = 0; idx < 6; idx++) {
    int s = B1[idx][0], c = B1[idx][1];
    for (int j = 0; j < 4; j++) { tv[j] = Real(0.70710678)*w.facA_vis[s][j]; tv[4+j] = Real(0.70710678)*w.facB_vis[c][j]; }
    w.combo_sound(s, c, ta);
    Real mt, ap; readout_vec_c(br, w, br_c, w_c, tv, ta, seed ^ uint64_t(100 + idx), mt, ap, th);
    b1_m += mt;
  }
  for (int idx = 0; idx < 6; idx++) {
    int s = B2[idx][0], c = B2[idx][1];
    for (int j = 0; j < 4; j++) { tv[j] = Real(0.70710678)*w.facA_vis[s][j]; tv[4+j] = Real(0.70710678)*w.facB_vis[c][j]; }
    w.combo_sound(s, c, ta);
    Real mt, ap; readout_vec_c(br, w, br_c, w_c, tv, ta, seed ^ uint64_t(200 + idx), mt, ap, th);
    b2_m += mt;
  }
  // 4 ZERO-SHOT UNSEEN COMPOSITIONAL COMBINATIONS (0,0), (1,1), (2,2), (3,3)!
  for (int idx = 0; idx < 4; idx++) {
    for (int j = 0; j < 4; j++) { tv[j] = Real(0.70710678)*w.facA_vis[idx][j]; tv[4+j] = Real(0.70710678)*w.facB_vis[idx][j]; }
    w.combo_sound(idx, idx, ta);
    Real mt, ap; readout_vec_c(br, w, br_c, w_c, tv, ta, seed ^ uint64_t(300 + idx), mt, ap, th);
    uc_m += mt;
  }
  // 2 Truly OOD (>1) unknown stimuli -> must stay silent!
  for (int o = 0; o < 2; o++) {
    Real mt, ap; readout_vec_c(br, w, br_c, w_c, w.ood_vis[o], zero_s, seed ^ uint64_t(400 + o), mt, ap, th);
    ood_a += ap;
    if (ap < Real(0.10)) ood_s += Real(1);
  }

  res.seen_b1_retain = b1_m / Real(6);
  res.seen_b2_match = b2_m / Real(6);
  res.unseen_combo_match = uc_m / Real(4);
  res.ood_amp = ood_a * Real(0.5);
  res.ood_silence = ood_s * Real(0.5);

  Real seen_mean = Real(0.5) * (res.seen_b1_retain + res.seen_b2_match);
  Real S_quiet = av_clamp(Real(1) - res.ood_amp, Real(0), Real(1));
  // Skill rewards BOTH Anti-Overwrite (Block 1 retention), Compositional Intelligence (Unseen combos!), & OOD Silence!
  res.skill_raw = Real(1.5) * res.seen_b1_retain + Real(1.0) * res.seen_b2_match +
                  Real(2.0) * res.unseen_combo_match +
                  Real(1.2) * seen_mean * S_quiet;
  // Stone-proof Multiplicative Metabolic ATP Efficiency (Arm B & D)!
  // A silent stone has skill_raw == 0 -> fitness == 0.0 regardless of ATP!
  res.fitness = br.g.use_atp ? (res.skill_raw / (Real(1) + Real(0.35) * res.mean_atp)) : res.skill_raw;

#ifndef __CUDA_ARCH__
  // ===== BLIND CONTINUOUS SCALING-UP SUITE (cap = 8 -> 16 -> 32 -> 64, SAME < 320 B DNA!) =====
  if (run_scaling_suite) {
    // S1: 36-Concept Sequential Lifelong Stream (Anti-Overwrite & Scaling Law!)
    AV2CBrain br36;
    CompWorld w36;
    w36.init(seed ^ 0x12345678ULL, 6);
    br36.init(dna, arm, cap_override);
    Rng rng36(seed ^ 0x87654321ULL);
    for (int t = 0; t < 400; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rng36.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng36.normal();
      Real sa = Real(0); w36.step_physics(u, zero_s, rng36, aud, self_s, sa);
      br36.tick(vis, aud, w36.m_pos, w36.m_vel, nz, true, true, false, u);
    }
    for (int m = 0; m < 36; m++) {
      Real ta36[B_AUD]; Real dummy_a = Real(0);
      w36.synthesize_cochlea(w36.life_voc[m], ta36, dummy_a);
      for (int r = 0; r < 3; r++) {
        for (int tt = 0; tt < 95; tt++) {
          bool listen = (tt < 30);
          for (int i = 0; i < N_VOC; i++) nz[i] = rng36.normal();
          for (int j = 0; j < B_VIS; j++) vis[j] = w36.life_vis[m][j] + Real(0.025) * rng36.normal();
          Real sa = Real(0);
          w36.step_physics(u, listen ? ta36 : zero_s, rng36, aud, self_s, sa);
          br36.tick(vis, aud, w36.m_pos, w36.m_vel, nz, true, true, listen, u);
        }
      }
    }
    Real m36 = Real(0), e12 = Real(0), cnt36 = Real(0);
    for (int m = 0; m < 36; m++) {
      Real ta36[B_AUD]; Real dummy_a = Real(0);
      w36.synthesize_cochlea(w36.life_voc[m], ta36, dummy_a);
      Real mt, ap;
      readout_vec_c(br36, w36, br_c, w_c, w36.life_vis[m], ta36, seed ^ uint64_t(600 + m), mt, ap, th);
      m36 += mt;
      if (m < 12) e12 += mt;
      if (mt >= Real(0.65)) cnt36 += Real(1);
    }
    res.life36_mean_match = m36 / Real(36);
    res.life36_early12_retain = e12 / Real(12);
    res.life36_mastered_cnt = cnt36;
    res.life36_active_cols = Real(br36.active);

    // S2: Scaled 6x6 = 36 Compositional Grid (teach 24 combos, hold out 12 UNSEEN combos!)
    AV2CBrain br6;
    br6.init(dna, arm, cap_override);
    Rng rng6(seed ^ 0x44556677ULL);
    for (int t = 0; t < 400; t++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = rng6.normal();
      for (int j = 0; j < B_VIS; j++) vis[j] = Real(0.025) * rng6.normal();
      Real sa = Real(0); w36.step_physics(u, zero_s, rng6, aud, self_s, sa);
      br6.tick(vis, aud, w36.m_pos, w36.m_vel, nz, true, true, false, u);
    }
    // Hold out 12 unseen combos where (s + c) % 3 == 0; teach the other 24 combos!
    for (int r = 0; r < 2; r++) {
      for (int s = 0; s < 6; s++) {
        for (int c = 0; c < 6; c++) {
          if ((s + c) % 3 == 0) continue; // Held out!
          w36.combo_sound(s, c, teach_s);
          for (int tt = 0; tt < 90; tt++) {
            bool listen = (tt < 30);
            for (int i = 0; i < N_VOC; i++) nz[i] = rng6.normal();
            w36.combo_vis(s, c, rng6, vis);
            Real sa = Real(0);
            w36.step_physics(u, listen ? teach_s : zero_s, rng6, aud, self_s, sa);
            br6.tick(vis, aud, w36.m_pos, w36.m_vel, nz, true, true, listen, u);
          }
        }
      }
    }
    Real g6_s = Real(0), g6_u = Real(0);
    for (int s = 0; s < 6; s++) {
      for (int c = 0; c < 6; c++) {
        for (int j = 0; j < 4; j++) { tv[j] = Real(0.70710678)*w36.facA_vis[s][j]; tv[4+j] = Real(0.70710678)*w36.facB_vis[c][j]; }
        w36.combo_sound(s, c, ta);
        Real mt, ap;
        readout_vec_c(br6, w36, br_c, w_c, tv, ta, seed ^ uint64_t(800 + s*6 + c), mt, ap, th);
        if ((s + c) % 3 == 0) g6_u += mt;
        else g6_s += mt;
      }
    }
    res.grid6x6_seen_match = g6_s / Real(24);
    res.grid6x6_unseen_match = g6_u / Real(12);
  }
#endif

  res.trace_hash = th;
  return res;
}

inline AV2CResult evaluate_av2c(const float *dna, int arm, uint64_t seed,
                                int cap_override = 12, bool run_scaling_suite = false) {
  AV2CBrain br, br_c;
  CompWorld w, w_c;
  return evaluate_av2c_buf(br, br_c, w, w_c, dna, arm, seed, cap_override, run_scaling_suite);
}

} // namespace av2c
