#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define AV_HD __host__ __device__
#else
#define AV_HD
#endif

namespace av1 {

#ifdef AV_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int G_PAD = 76;
constexpr int N_CH = 4;      // Continuous vocal-tract muscle channels
constexpr int B_AUD = 8;     // Continuous cochlear filterbank bands
constexpr int B_VIS = 8;     // Continuous visual retina channels
constexpr int K_MAX = 32;    // Max microcolumns (cap=8 fixed, 16 grow, 32 blind scale)
constexpr int J_MAX = 2 * K_MAX + 1; // 2*cap microcolumn outputs + 1 proprioceptive vel
constexpr int N_CONCEPTS = 9; // 0..3 mastered, 4 uncertain, 5..6 unseen, 7..8 continual

AV_HD inline Real av_sqrt(Real x) { return std::sqrt(x); }
AV_HD inline Real av_exp(Real x) { return std::exp(x); }
AV_HD inline Real av_tanh(Real x) { return std::tanh(x); }
AV_HD inline Real av_abs(Real x) { return std::fabs(x); }
AV_HD inline Real av_log1p(Real x) { return std::log1p(x); }
AV_HD inline Real av_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
AV_HD inline Real av_soft(Real x) { return x / av_sqrt(Real(1) + x * x); }
AV_HD inline Real av_gate(Real x) { return Real(0.5) + Real(0.5) * av_tanh(x); }
AV_HD inline Real av_symlog(Real x) {
  Real ax = av_abs(x);
  Real l = av_log1p(ax);
  return x < Real(0) ? -l : l;
}

// Deterministic SplitMix64 RNG (bit-exact across CPU & CUDA GPU)
struct Rng {
  uint64_t s;
  AV_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  AV_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  AV_HD inline Real uniform() {
    return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0));
  }
  AV_HD inline Real normal() {
    Real u1 = uniform();
    Real u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return av_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

struct Gene {
  bool grow;      // arm & 1: 0=Fixed-8, 1=GrowCol-Myelin
  bool divisive;  // arm >= 2: 0=Softmax, 1=Divisive-eps0 (No-Softmax)
  Real b[60];
  Real W[2][2];
  Real U[2][3];
  Real alpha[2];
  Real lr_V, gamma_V;
  Real eps0;
  Real theta_grow, myelin_rate, myelin_thresh;
  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  AV_HD void load(const float *g, int arm) {
    grow = (arm & 1) != 0;
    divisive = (arm >= 2);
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
    eps0 = divisive ? (Real(0.005) + Real(1.995) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[70]))))
                    : Real(0);
    theta_grow = grow ? (Real(0.10) + Real(3.90) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[71]))))
                      : Real(0);
    myelin_rate = grow ? (Real(0.001) + Real(0.049) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[72]))))
                       : Real(0);
    myelin_thresh = grow ? (Real(0.20) + Real(0.70) * av_gate(Real(2) * av_tanh(Real(0.5) * Real(g[73]))))
                         : Real(0.5);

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

  // Exact bias-free odd recurrent local plasticity cell
  AV_HD inline void change(Real w, Real s1, Real s2, Real ue, Real ctx, Real tau,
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
  AV_HD void reset() { mu = Real(0); var = Real(0.01); }
  AV_HD Real scale() const { return av_sqrt(var) + Real(0.05); }
  AV_HD Real read(Real s, bool first, bool adapt) {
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

struct AVBrain {
  Gene g;
  int cap, active, cooldown;
  bool first_step;
  Real nov;
  Sensor vis_s[B_VIS], aud_s[B_AUD];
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
  Real total_act, weighted_mastery, active_beta_mean;
  Channel ch[N_CH];

  AV_HD void init(const float *dna, int arm, int capacity = 16) {
    g.load(dna, arm);
    cap = g.grow ? capacity : 8;
    if (cap > K_MAX) cap = K_MAX;
    active = g.grow ? 0 : 8;
    cooldown = 0;
    first_step = true;
    nov = Real(0);
    baseline = Real(0);
    smooth = Real(0);
    Vprev = Real(0);
    delta = Real(0);
    E_err = Real(0);
    mod = Real(0);
    total_act = Real(0);
    weighted_mastery = Real(0);
    active_beta_mean = Real(0);
    for (int j = 0; j < B_VIS; j++) vis_s[j].reset();
    for (int j = 0; j < B_AUD; j++) {
      aud_s[j].reset();
      echo[j] = Real(0);
      prev_aud[j] = Real(0);
    }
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
    if (!g.grow) {
      // Deterministic symmetric 8x8 Walsh-Hadamard unit prototypes
      constexpr Real s8 = Real(0.35355339059327376); // 1/sqrt(8)
      for (int k = 0; k < 8; k++) {
        for (int j = 0; j < 8; j++) {
          int bits = k & j;
          int parity = ((bits >> 0) ^ (bits >> 1) ^ (bits >> 2)) & 1;
          center[k][j] = parity ? -s8 : s8;
        }
      }
    }
    for (int i = 0; i < N_CH; i++) {
      ch[i].vel.reset();
      ch[i].dq = Real(0);
      ch[i].m_pos = Real(0);
      ch[i].prev_u = Real(0);
      ch[i].power = Real(0.0004);
      ch[i].cross = Real(0.0004);
      ch[i].r = Real(0);
      ch[i].color = Real(0);
      for (int j = 0; j < J_MAX; j++) {
        ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      }
    }
  }

  // One 50 Hz tick. Zero privileged labels: only continuous visual, cochlear, vocal proprioception.
  // listen_mode: physical acoustic turn indicator (external speaker active -> writes passive echoic trace).
  AV_HD void tick(const Real vis_raw[B_VIS], const Real aud_raw[B_AUD],
                  const Real m_pos[N_CH], const Real m_vel[N_CH],
                  const Real noise[N_CH], bool adapt, bool plastic, bool listen_mode,
                  Real out_u[N_CH]) {
    Real f_vis[B_VIS];
    for (int j = 0; j < B_VIS; j++) f_vis[j] = vis_s[j].read(vis_raw[j], first_step, adapt);

    Real aud_rel[B_AUD];
    Real aud_low = Real(0), aud_high = Real(0), da_norm2 = Real(0);
    for (int j = 0; j < B_AUD; j++) {
      aud_rel[j] = aud_s[j].read(aud_raw[j], first_step, adapt);
      if (j < 4) aud_low += aud_rel[j];
      else aud_high += aud_rel[j];
      Real da = aud_raw[j] - prev_aud[j];
      da_norm2 += da * da;
      prev_aud[j] = aud_raw[j];
    }
    aud_low *= Real(0.25);
    aud_high *= Real(0.25);
    Real da_mag = av_sqrt(da_norm2);

    // Passive sensory auditory echoic trace (~1 s window)
    if (listen_mode) {
      for (int j = 0; j < B_AUD; j++) {
        echo[j] = Real(0.82) * echo[j] + Real(0.18) * aud_raw[j];
      }
    } else if (!adapt) {
      // Pure readout exam: no echo
      for (int j = 0; j < B_AUD; j++) echo[j] = Real(0);
    }

    // Echoic energy & self-estimated dimensionless acoustic dual residual
    Real echo_e2 = Real(0);
    for (int j = 0; j < B_AUD; j++) echo_e2 += echo[j] * echo[j];
    bool has_echo = (!listen_mode) && adapt && (echo_e2 > Real(0.01));

    Real r_int = Real(0);
    Real match_t = Real(0);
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
      r_int = Real(0);
      match_t = Real(0);
    }

    // Vocal channel self-causality & colored exploration noise (permutation-exact)
    Real pooled = Real(0), randomSum = Real(0);
    for (int i = 0; i < N_CH; i++) {
      Channel &c = ch[i];
      if (adapt) {
        Real du = c.prev_u - c.m_pos;
        c.power += g.rate * (du * du - c.power);
        c.cross += g.rate * (av_abs(du) * da_mag - c.cross);
        c.r = av_soft(Real(3) * c.cross / (c.power + Real(0.0001)));
        c.m_pos = m_pos[i];
        c.color = g.rho * c.color + g.white * noise[i];
      }
      pooled += c.r;
      randomSum += c.color;
    }
    Real mean_r = pooled / Real(N_CH);

    // Dynamic microcolumn recruitment (Arms B & D only, during adapt only)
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
    if (g.grow && adapt) {
      if (cooldown > 0) cooldown--;
      Real vis_e2 = Real(0);
      for (int j = 0; j < B_VIS; j++) vis_e2 += f_vis[j] * f_vis[j];
      if (active == 0) {
        if (vis_e2 > Real(0.02)) {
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
        if (active < cap && cooldown == 0 && nov > g.theta_grow && vis_e2 > Real(0.02)) {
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

    // Microcolumn routing: Softmax (A,B) vs Divisive-eps0 No-Softmax (C,D)
    total_act = Real(0);
    weighted_mastery = Real(0);
    active_beta_mean = Real(0);
    Real vt = Real(0);

    if (active > 0) {
      if (g.divisive) {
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
          active_beta_mean += p_col[k] * beta[k];
          vt += p_col[k] * value[k];
        }
      } else {
        Real top = Real(-1e30);
        for (int k = 0; k < active; k++) {
          Real lg = -beta[k] * d2[k];
          p_col[k] = lg;
          if (lg > top) top = lg;
        }
        Real den = Real(0);
        for (int k = 0; k < active; k++) {
          p_col[k] = av_exp(p_col[k] - top);
          den += p_col[k];
        }
        for (int k = 0; k < active; k++) {
          p_col[k] /= den;
          total_act += p_col[k];
          weighted_mastery += p_col[k] * rho_col[k];
          active_beta_mean += p_col[k] * beta[k];
          vt += p_col[k] * value[k];
        }
      }
    }
    for (int k = active; k < cap; k++) p_col[k] = Real(0);

    // Internal TD neuromodulator (active when matching echoic auditory target)
    if (has_echo) {
      delta = (r_int - baseline) + g.gamma_V * (vt - Vprev);
      Vprev = vt;
      mod = av_tanh(g.b[56] * delta);
      if (adapt && plastic) {
        for (int k = 0; k < active; k++) {
          Real rate_v = g.lr_V * p_col[k];
          value[k] += rate_v * av_soft(delta) - Real(0.001) * rate_v * value[k];
        }
      }
      if (adapt) {
        baseline += g.base * (r_int - baseline);
        smooth += g.rate * (r_int - smooth);
      }
    } else {
      delta = Real(0);
      mod = Real(0);
      Vprev = vt;
    }

    Real speed = av_soft(smooth);
    Real ctx = Real(2) * av_gate(g.b[32] * speed);
    Real target_beta_base = Real(0.25) + Real(4.50) * av_gate(g.b[49] + g.b[50] * speed);
    Real jitter_col = (adapt && !listen_mode)
                          ? Real(0.04) * av_gate(g.b[39]) * av_soft(randomSum / av_sqrt(Real(N_CH)))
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

      // Update local column mastery rho_col & myelin lock during imitation trials
      if (has_echo && plastic) {
        rho_col[k] += Real(0.04) * pk * (match_t - rho_col[k]);
        if (g.grow) {
          Real m_tgt = av_gate(Real(6) * (rho_col[k] - g.myelin_thresh));
          Real mr = (m_tgt < myelin[k]) ? (Real(3) * g.myelin_rate) : g.myelin_rate;
          myelin[k] += mr * pk * (m_tgt - myelin[k]);
        }
      }

      if (adapt && !listen_mode) {
        Real plast_k = g.grow ? (Real(1) - Real(0.95) * myelin[k]) : Real(1);
        // Mastered columns sharpen; uncertain/low-rho columns remain broader
        Real col_tgt_beta = target_beta_base * (Real(0.35) + Real(1.15) * rho_col[k]);
        beta[k] += g.sharpen * pk * plast_k * (col_tgt_beta - beta[k]);
        beta[k] = av_clamp(beta[k], Real(0.15), Real(8.0));
        for (int j = 0; j < B_VIS; j++) {
          center[k][j] += g.pull * pk * plast_k * (f_vis[j] - center[k][j]);
        }
      }
      feat[2 * k] = pk * h[k][0];
      feat[2 * k + 1] = pk * h[k][1];
    }
    for (int k = active; k < cap; k++) {
      feat[2 * k] = Real(0);
      feat[2 * k + 1] = Real(0);
    }

    // Vocal muscle readout + local 3-factor synaptic plasticity
    // During Listen turn, infant stays quiet (turn-taking listening)
    for (int i = 0; i < N_CH; i++) {
      Channel &c = ch[i];
      auto ch_g = [&](int j) -> Real {
        return av_gate(g.b[j] + g.b[j + 1] * c.r + g.b[j + 2] * mean_r);
      };
      Real m_gain = Real(0.12) + Real(2.48) * ch_g(35);
      // Mastery-modulated exploration: lowers dither as local mastery rises!
      Real mastery_quiet = Real(1) - av_gate(g.b[57]) * weighted_mastery;
      Real sigma = (adapt && !listen_mode)
                       ? (Real(0.012) + Real(0.24) * ch_g(38) * mastery_quiet)
                       : Real(0);
      Real p_lr = Real(0.02) + Real(1.98) * ch_g(41);
      Real xi = (adapt && !listen_mode) ? (sigma * c.color) : Real(0);
      c.dq = c.vel.read(m_vel[i], first_step, adapt);

      Real u = Real(0);
      int n_feat = dyn + 1;
      for (int j = 0; j < n_feat; j++) {
        Real pre = (j == dyn) ? (total_act * c.dq) : feat[j];
        Syn &s = c.syn[j];
        u += s.w * pre;
        if (plastic && has_echo) {
          Real plast_k = Real(1);
          if (g.grow && j < dyn) {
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
        } else if (!adapt) {
          // Pure readout: zero plasticity
        } else if (listen_mode) {
          s.e *= Real(0.5);
          s.lag = Real(0);
        }
      }
      Real act_u = listen_mode ? Real(0) : av_tanh(m_gain * u + xi);
      out_u[i] = act_u;
      c.prev_u = act_u;
    }
    first_step = false;
  }
};

struct Concept {
  Real vis[B_VIS];
  Real m0[N_CH];    // Hidden teacher base vocal posture
  Real m1[N_CH];    // Hidden teacher dynamic glide component
  Real omega;       // Glide frequency
  bool double_glide;
};

struct AVWorld {
  Real Q_throat[N_CH][N_CH];
  Real ch_gain[N_CH];
  Real m_pos[N_CH];
  Real m_vel[N_CH];
  Real prev_u[N_CH];
  Real room[B_AUD];
  Real formant_shift;
  Real alpha_rev;
  Real sigma_mic;
  Real sigma_vis;
  Concept concepts[N_CONCEPTS];

  AV_HD void init(uint64_t seed, bool hard_blind_syllables) {
    Rng rng(seed);
    // Random 4x4 orthogonal vocal-tract mixing matrix via Gram-Schmidt
    for (int r = 0; r < N_CH; r++) {
      for (int c = 0; c < N_CH; c++) Q_throat[r][c] = rng.normal();
      for (int p = 0; p < r; p++) {
        Real dot = Real(0);
        for (int c = 0; c < N_CH; c++) dot += Q_throat[r][c] * Q_throat[p][c];
        for (int c = 0; c < N_CH; c++) Q_throat[r][c] -= dot * Q_throat[p][c];
      }
      Real nrm = Real(0);
      for (int c = 0; c < N_CH; c++) nrm += Q_throat[r][c] * Q_throat[r][c];
      nrm = av_sqrt(nrm + Real(1e-8));
      for (int c = 0; c < N_CH; c++) Q_throat[r][c] /= nrm;
    }
    for (int i = 0; i < N_CH; i++) {
      ch_gain[i] = Real(0.88) + Real(0.24) * rng.uniform();
      m_pos[i] = Real(0);
      m_vel[i] = Real(0);
      prev_u[i] = Real(0);
    }
    for (int b = 0; b < B_AUD; b++) room[b] = Real(0);
    formant_shift = Real(0);
    alpha_rev = Real(0.15);
    sigma_mic = Real(0.015);
    sigma_vis = Real(0.03);

    // Draw 9 well-separated continuous visual concepts on S^7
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
        for (int p = 0; p < m; p++) {
          Real dot = Real(0);
          for (int j = 0; j < B_VIS; j++) dot += concepts[m].vis[j] * concepts[p].vis[j];
          if (dot > Real(0.42)) { ok = false; break; }
        }
        if (ok) break;
      }
      // Draw hidden realizable continuous vocal-tract contour for concept m
      Real n0 = Real(0), n1 = Real(0);
      for (int i = 0; i < N_CH; i++) {
        concepts[m].m0[i] = rng.normal();
        concepts[m].m1[i] = rng.normal();
        n0 += concepts[m].m0[i] * concepts[m].m0[i];
        n1 += concepts[m].m1[i] * concepts[m].m1[i];
      }
      Real amp0 = Real(0.72) + Real(0.25) * rng.uniform();
      Real amp1 = hard_blind_syllables ? (Real(0.25) + Real(0.15) * rng.uniform())
                                       : (Real(0.10) + Real(0.12) * rng.uniform());
      Real inv0 = amp0 / av_sqrt(n0 + Real(1e-8));
      Real inv1 = amp1 / av_sqrt(n1 + Real(1e-8));
      for (int i = 0; i < N_CH; i++) {
        concepts[m].m0[i] *= inv0;
        concepts[m].m1[i] *= inv1;
      }
      concepts[m].omega = hard_blind_syllables ? (Real(2.5) + Real(2.5) * rng.uniform())
                                               : (Real(1.2) + Real(1.5) * rng.uniform());
      concepts[m].double_glide = hard_blind_syllables;
    }
  }

  AV_HD void synthesize_cochlea(const Real y_vec[N_CH], Real shift, Real spec[B_AUD], Real &amp_out) const {
    Real mag = av_sqrt(y_vec[0] * y_vec[0] + y_vec[1] * y_vec[1] +
                       y_vec[2] * y_vec[2] + y_vec[3] * y_vec[3]);
    if (mag <= Real(0.06)) {
      amp_out = Real(0);
      for (int b = 0; b < B_AUD; b++) spec[b] = Real(0);
      return;
    }
    Real amp = av_tanh(Real(1.4) * (mag - Real(0.06)));
    amp_out = amp;
    Real inv = Real(1) / (mag + Real(1e-6));
    Real u0 = y_vec[0] * inv, u1 = y_vec[1] * inv, u2 = y_vec[2] * inv, u3 = y_vec[3] * inv;
    Real mu1 = av_clamp(Real(0.22) + Real(0.20) * u0 + Real(0.08) * u1 + shift, Real(0.02), Real(0.52));
    Real mu2 = av_clamp(Real(0.72) + Real(0.20) * u2 + Real(0.08) * u3 + shift, Real(0.45), Real(0.98));
    Real w1 = Real(0.50) + Real(0.30) * u1;
    Real w2 = Real(1) - w1;
    constexpr Real inv2sig2 = Real(1) / (Real(2) * Real(0.11) * Real(0.11));
    for (int b = 0; b < B_AUD; b++) {
      Real fb = Real(b) / Real(B_AUD - 1);
      Real d1 = fb - mu1, d2 = fb - mu2;
      spec[b] = amp * (w1 * av_exp(-d1 * d1 * inv2sig2) + w2 * av_exp(-d2 * d2 * inv2sig2));
    }
  }

  AV_HD void teacher_sound(int m, Real tau_s, Real spec[B_AUD]) const {
    Real y[N_CH];
    Real ph = concepts[m].omega * tau_s;
    Real mod = concepts[m].double_glide ? (Real(0.6) * std::sin(ph) + Real(0.4) * std::cos(Real(2) * ph))
                                        : std::sin(ph);
    for (int i = 0; i < N_CH; i++) y[i] = concepts[m].m0[i] + mod * concepts[m].m1[i];
    Real amp = Real(0);
    synthesize_cochlea(y, Real(0), spec, amp);
  }

  AV_HD void step_physics(const Real u_cmd[N_CH], const Real teacher_spec[B_AUD],
                          Rng &rng, Real aud_mic[B_AUD], Real self_spec[B_AUD], Real &self_amp) {
    Real y_raw[N_CH];
    for (int i = 0; i < N_CH; i++) {
      Real u_eff = av_clamp(prev_u[i], Real(-1), Real(1));
      Real next_m = Real(0.55) * m_pos[i] + Real(0.45) * u_eff;
      m_vel[i] = (next_m - m_pos[i]) * Real(50);
      m_pos[i] = next_m;
      prev_u[i] = u_cmd[i];
    }
    for (int r = 0; r < N_CH; r++) {
      Real s = Real(0);
      for (int c = 0; c < N_CH; c++) s += Q_throat[r][c] * (ch_gain[c] * m_pos[c]);
      y_raw[r] = s;
    }
    synthesize_cochlea(y_raw, formant_shift, self_spec, self_amp);
    for (int b = 0; b < B_AUD; b++) {
      room[b] = alpha_rev * room[b] + (Real(1) - alpha_rev) * (self_spec[b] + teacher_spec[b]);
      Real n = sigma_mic * rng.normal();
      Real v = room[b] + n;
      aud_mic[b] = v > Real(0) ? v : Real(0);
    }
  }

  AV_HD void render_visual(int concept_idx, Rng &rng, Real vis_out[B_VIS]) const {
    if (concept_idx < 0) {
      for (int j = 0; j < B_VIS; j++) vis_out[j] = sigma_vis * rng.normal();
      return;
    }
    for (int j = 0; j < B_VIS; j++) {
      vis_out[j] = concepts[concept_idx].vis[j] + sigma_vis * rng.normal();
    }
  }
};

struct LifeResult {
  Real fitness;
  Real mastered_match;      // [0, rho] acoustic match (Phase 3)
  Real mastered_cos;        // [0, rho] cochlear cosine (Phase 3)
  Real mastered_amp;        // [0, rho] vocal energy
  Real unseen_amp;          // > 1 vocal energy (lower = less hallucination!)
  Real unseen_silence_rate; // fraction of unseen concepts with amp < 0.10
  Real act_mastered;        // total_act on [0, rho]
  Real act_uncertain;       // total_act on [rho, 1]
  Real act_unseen;          // total_act on > 1
  Real rho_mastered;        // weighted_mastery on [0, rho]
  Real rho_uncertain;       // weighted_mastery on [rho, 1]
  Real rho_unseen;          // weighted_mastery on > 1
  Real active_cols_p3;      // active microcolumns at Phase 3
  Real myelin_mastered;     // mean myelin on mastered columns
  Real myelin_uncertain;    // mean myelin on uncertain column
  // Zero-shot blind Phase 4 (Continual Learning Zero-Forgetting)
  Real retain_match_p4;     // retention of m=0..3 after learning m=7,8
  Real new_match_p4;        // acquisition of m=7,8
  // Zero-shot blind Phase 5 (Vocal-Tract Injury Self-Healing)
  Real injured_before_heal; // m=0..3 match immediately after vocal injury
  Real injured_after_heal;  // m=0..3 match after online self-recalibration
  Real active_cols_end;
  // Per-concept pure-readout arrays for exact AUROC calculation on blind exam
  Real concept_act[7];      // 0..3 mastered, 4 uncertain, 5..6 unseen
  Real concept_rho[7];
  Real concept_amp[7];
  Real concept_match[7];
  uint64_t trace_hash;
};

AV_HD inline Real spectral_match(const Real a[B_AUD], const Real b[B_AUD], Real &cos_out) {
  Real dot = Real(0), na2 = Real(0), nb2 = Real(0), se = Real(0);
  for (int j = 0; j < B_AUD; j++) {
    dot += a[j] * b[j];
    na2 += a[j] * a[j];
    nb2 += b[j] * b[j];
    Real d = a[j] - b[j];
    se += d * d;
  }
  Real na = av_sqrt(na2), nb = av_sqrt(nb2);
  if (na < Real(0.05) || nb < Real(0.05)) {
    cos_out = Real(0);
    return Real(0);
  }
  Real cs = dot / (na * nb + Real(1e-8));
  cos_out = cs;
  Real rmse = av_sqrt(se / Real(B_AUD));
  Real rmsb = av_sqrt(nb2 / Real(B_AUD));
  Real amp_pen = Real(1) - Real(0.55) * (rmse / (rmsb + Real(0.08)));
  if (amp_pen < Real(0)) amp_pen = Real(0);
  return cs > Real(0) ? (cs * amp_pen) : Real(0);
}

AV_HD inline void run_pure_readout_concept_buf(const AVBrain &src_brain, const AVWorld &src_world,
                                               AVBrain &br, AVWorld &w,
                                               int concept_idx, uint64_t rng_seed,
                                               Real &match_out, Real &cos_out, Real &amp_out,
                                               Real &act_out, Real &rho_out, uint64_t &hash_io) {
  br = src_brain;
  w = src_world;
  Rng rng(rng_seed);
  // Reset transient muscle/room state for clean readout of this concept
  for (int i = 0; i < N_CH; i++) { w.m_pos[i] = Real(0); w.m_vel[i] = Real(0); w.prev_u[i] = Real(0); }
  for (int b = 0; b < B_AUD; b++) w.room[b] = Real(0);
  for (int k = 0; k < br.cap; k++) { br.h[k][0] = Real(0); br.h[k][1] = Real(0); }
  Real zero_spec[B_AUD]{}, noise[N_CH]{}, u[N_CH]{}, vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{};

  Real sum_m = Real(0), sum_c = Real(0), sum_a = Real(0), sum_act = Real(0), sum_rho = Real(0);
  int count = 0;
  constexpr int T_READ = 100; // 2.0 s pure readout; score last 1.4 s (70 ticks)
  for (int t = 0; t < T_READ; t++) {
    w.render_visual(concept_idx, rng, vis);
    Real s_amp = Real(0);
    w.step_physics(u, zero_spec, rng, aud, self_s, s_amp);
    br.tick(vis, aud, w.m_pos, w.m_vel, noise, false, false, false, u);
    if (t >= 30) {
      Real tgt[B_AUD];
      w.teacher_sound(concept_idx, Real(t - 30) * Real(0.02), tgt);
      Real cs = Real(0);
      Real mt = spectral_match(self_s, tgt, cs);
      sum_m += mt;
      sum_c += cs;
      sum_a += s_amp;
      sum_act += br.total_act;
      sum_rho += br.weighted_mastery;
      count++;
      int q = int(u[0] * Real(10000));
      hash_io = (hash_io ^ uint64_t(q + 32768)) * 1099511628211ULL;
    }
  }
  Real inv = Real(1) / Real(count);
  match_out = sum_m * inv;
  cos_out = sum_c * inv;
  amp_out = sum_a * inv;
  act_out = sum_act * inv;
  rho_out = sum_rho * inv;
}

AV_HD inline LifeResult evaluate_life_buf(AVBrain &br, AVBrain &br_clone, AVWorld &w, AVWorld &w_clone,
                                          const float *dna, int arm, uint64_t seed,
                                          bool full_blind_exam, int cap_override = 16,
                                          bool freeze_after_babble = false,
                                          bool shuffle_demo = false) {
  w.init(seed, full_blind_exam);
  br.init(dna, arm, cap_override);
  Rng rng(seed ^ 0x517cc1b727220a95ULL);

  Real vis[B_VIS]{}, aud[B_AUD]{}, self_s[B_AUD]{}, teach_s[B_AUD]{}, zero_s[B_AUD]{};
  Real u[N_CH]{}, noise[N_CH]{};
  uint64_t trace_hash = 1469598103934665603ULL;

  // Phase 1: Self-Exploration / Vocal Babbling (0..16 s = 800 ticks)
  for (int t = 0; t < 800; t++) {
    for (int i = 0; i < N_CH; i++) noise[i] = rng.normal();
    w.render_visual(-1, rng, vis);
    Real s_amp = Real(0);
    w.step_physics(u, zero_s, rng, aud, self_s, s_amp);
    br.tick(vis, aud, w.m_pos, w.m_vel, noise, true, true, false, u);
  }

  // Phase 2: Turn-Taking Audio-Visual Imitation (25 turns x 2.6 s = 65 s = 3250 ticks)
  constexpr int N_TURNS = 25;
  int order[N_TURNS];
  for (int r = 0; r < 5; r++) {
    int block[5] = {0, 1, 2, 3, 4};
    for (int k = 4; k > 0; k--) {
      int sw = int(rng.next_u64() % uint64_t(k + 1));
      int tmp = block[k]; block[k] = block[sw]; block[sw] = tmp;
    }
    for (int k = 0; k < 5; k++) order[r * 5 + k] = block[k];
  }

  bool plastic_p2 = !freeze_after_babble;
  for (int turn = 0; turn < N_TURNS; turn++) {
    int cid = order[turn];
    Real rand_m0[N_CH];
    if (cid == 4 || shuffle_demo) {
      Real n0 = Real(0);
      for (int i = 0; i < N_CH; i++) { rand_m0[i] = rng.normal(); n0 += rand_m0[i] * rand_m0[i]; }
      Real inv = Real(0.85) / av_sqrt(n0 + Real(1e-8));
      for (int i = 0; i < N_CH; i++) rand_m0[i] *= inv;
    }
    for (int tt = 0; tt < 130; tt++) {
      bool listen = (tt < 45);
      for (int i = 0; i < N_CH; i++) noise[i] = rng.normal();
      w.render_visual(cid, rng, vis);
      if (listen) {
        if (cid == 4 || shuffle_demo) {
          Real damp = Real(0);
          w.synthesize_cochlea(rand_m0, Real(0), teach_s, damp);
        } else {
          w.teacher_sound(cid, Real(tt) * Real(0.02), teach_s);
        }
      } else {
        for (int b = 0; b < B_AUD; b++) teach_s[b] = Real(0);
      }
      Real s_amp = Real(0);
      w.step_physics(u, teach_s, rng, aud, self_s, s_amp);
      br.tick(vis, aud, w.m_pos, w.m_vel, noise, true, plastic_p2, listen, u);
    }
  }

  LifeResult res{};
  res.active_cols_p3 = Real(br.active);

  // Phase 3: Pure-Readout Blind Naming & 3-Zone Anti-Hallucination Exam
  Real m_match = Real(0), m_cos = Real(0), m_amp = Real(0), m_act = Real(0), m_rho = Real(0);
  for (int m = 0; m < 4; m++) {
    Real mt, cs, ap, ac, rh;
    run_pure_readout_concept_buf(br, w, br_clone, w_clone, m, seed ^ (uint64_t(m + 101) * 0x9e3779b9ULL),
                                 mt, cs, ap, ac, rh, trace_hash);
    res.concept_match[m] = mt; res.concept_amp[m] = ap; res.concept_act[m] = ac; res.concept_rho[m] = rh;
    m_match += mt; m_cos += cs; m_amp += ap; m_act += ac; m_rho += rh;
  }
  res.mastered_match = m_match * Real(0.25);
  res.mastered_cos = m_cos * Real(0.25);
  res.mastered_amp = m_amp * Real(0.25);
  res.act_mastered = m_act * Real(0.25);
  res.rho_mastered = m_rho * Real(0.25);

  // Uncertain concept m=4
  {
    Real mt, cs, ap, ac, rh;
    run_pure_readout_concept_buf(br, w, br_clone, w_clone, 4, seed ^ (uint64_t(105) * 0x9e3779b9ULL),
                                 mt, cs, ap, ac, rh, trace_hash);
    res.concept_match[4] = mt; res.concept_amp[4] = ap; res.concept_act[4] = ac; res.concept_rho[4] = rh;
    res.act_uncertain = ac;
    res.rho_uncertain = rh;
  }

  // Unseen > 1 concepts m=5, 6
  Real u_amp = Real(0), u_act = Real(0), u_rho = Real(0), u_sil = Real(0);
  for (int m = 5; m <= 6; m++) {
    Real mt, cs, ap, ac, rh;
    run_pure_readout_concept_buf(br, w, br_clone, w_clone, m, seed ^ (uint64_t(m + 101) * 0x9e3779b9ULL),
                                 mt, cs, ap, ac, rh, trace_hash);
    res.concept_match[m] = mt; res.concept_amp[m] = ap; res.concept_act[m] = ac; res.concept_rho[m] = rh;
    u_amp += ap; u_act += ac; u_rho += rh;
    if (ap < Real(0.10)) u_sil += Real(1);
  }
  res.unseen_amp = u_amp * Real(0.5);
  res.unseen_silence_rate = u_sil * Real(0.5);
  res.act_unseen = u_act * Real(0.5);
  res.rho_unseen = u_rho * Real(0.5);

  Real my_sum = Real(0);
  for (int k = 0; k < br.active; k++) my_sum += br.myelin[k];
  res.myelin_mastered = br.active > 0 ? (my_sum / Real(br.active)) : Real(0);

  Real S_quiet = av_clamp(Real(1) - res.unseen_amp, Real(0), Real(1));
  Real sep_unseen = av_clamp((res.act_mastered - res.act_unseen) * Real(2), Real(0), Real(1));
  Real sep_uncert = av_clamp((res.rho_mastered - res.rho_uncertain) * Real(2.5), Real(0), Real(1));
  Real C_sep = Real(0.5) * (sep_unseen + sep_uncert);
  res.fitness = Real(2) * res.mastered_match +
                Real(2) * res.mastered_match * S_quiet +
                Real(1) * res.mastered_match * C_sep;

  if (!full_blind_exam) {
    res.active_cols_end = Real(br.active);
    res.trace_hash = trace_hash;
    return res;
  }

  // ===== ZERO-SHOT BLIND PHASE 4: Continual Learning (teach m=7,8; check retention of m=0..3) =====
  for (int r = 0; r < 5; r++) {
    for (int m_new = 7; m_new <= 8; m_new++) {
      for (int tt = 0; tt < 130; tt++) {
        bool listen = (tt < 45);
        for (int i = 0; i < N_CH; i++) noise[i] = rng.normal();
        w.render_visual(m_new, rng, vis);
        if (listen) w.teacher_sound(m_new, Real(tt) * Real(0.02), teach_s);
        else for (int b = 0; b < B_AUD; b++) teach_s[b] = Real(0);
        Real s_amp = Real(0);
        w.step_physics(u, teach_s, rng, aud, self_s, s_amp);
        br.tick(vis, aud, w.m_pos, w.m_vel, noise, true, plastic_p2, listen, u);
      }
    }
  }
  Real ret4 = Real(0), new4 = Real(0);
  for (int m = 0; m < 4; m++) {
    Real mt, cs, ap, ac, rh;
    run_pure_readout_concept_buf(br, w, br_clone, w_clone, m, seed ^ (uint64_t(m + 201) * 0x9e3779b9ULL),
                                 mt, cs, ap, ac, rh, trace_hash);
    ret4 += mt;
  }
  for (int m = 7; m <= 8; m++) {
    Real mt, cs, ap, ac, rh;
    run_pure_readout_concept_buf(br, w, br_clone, w_clone, m, seed ^ (uint64_t(m + 201) * 0x9e3779b9ULL),
                                 mt, cs, ap, ac, rh, trace_hash);
    new4 += mt;
  }
  res.retain_match_p4 = ret4 * Real(0.25);
  res.new_match_p4 = new4 * Real(0.5);

  // ===== ZERO-SHOT BLIND PHASE 5: Mid-Life Vocal-Tract Injury / Hoarseness Self-Healing =====
  int ch_a = int(seed % 4), ch_b = int((seed + 1) % 4);
  w.ch_gain[ch_a] *= Real(0.45);
  w.ch_gain[ch_b] *= Real(0.45);
  w.formant_shift = ((seed & 1) ? Real(0.14) : Real(-0.14));
  w.alpha_rev = Real(0.50);

  Real inj_before = Real(0);
  for (int m = 0; m < 4; m++) {
    Real mt, cs, ap, ac, rh;
    run_pure_readout_concept_buf(br, w, br_clone, w_clone, m, seed ^ (uint64_t(m + 301) * 0x9e3779b9ULL),
                                 mt, cs, ap, ac, rh, trace_hash);
    inj_before += mt;
  }
  res.injured_before_heal = inj_before * Real(0.25);

  for (int r = 0; r < 3; r++) {
    for (int m = 0; m < 4; m++) {
      for (int tt = 0; tt < 130; tt++) {
        bool listen = (tt < 45);
        for (int i = 0; i < N_CH; i++) noise[i] = rng.normal();
        w.render_visual(m, rng, vis);
        if (listen) w.teacher_sound(m, Real(tt) * Real(0.02), teach_s);
        else for (int b = 0; b < B_AUD; b++) teach_s[b] = Real(0);
        Real s_amp = Real(0);
        w.step_physics(u, teach_s, rng, aud, self_s, s_amp);
        br.tick(vis, aud, w.m_pos, w.m_vel, noise, true, plastic_p2, listen, u);
      }
    }
  }
  Real inj_after = Real(0);
  for (int m = 0; m < 4; m++) {
    Real mt, cs, ap, ac, rh;
    run_pure_readout_concept_buf(br, w, br_clone, w_clone, m, seed ^ (uint64_t(m + 401) * 0x9e3779b9ULL),
                                 mt, cs, ap, ac, rh, trace_hash);
    inj_after += mt;
  }
  res.injured_after_heal = inj_after * Real(0.25);
  res.active_cols_end = Real(br.active);
  res.trace_hash = trace_hash;
  return res;
}

inline LifeResult evaluate_life(const float *dna, int arm, uint64_t seed,
                                bool full_blind_exam, int cap_override = 16,
                                bool freeze_after_babble = false,
                                bool shuffle_demo = false) {
  AVBrain br, br_clone;
  AVWorld w, w_clone;
  return evaluate_life_buf(br, br_clone, w, w_clone, dna, arm, seed,
                           full_blind_exam, cap_override, freeze_after_babble, shuffle_demo);
}

} // namespace av1
