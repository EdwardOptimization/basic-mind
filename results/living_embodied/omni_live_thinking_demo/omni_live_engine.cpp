#define OM9_USE_DOUBLE
#include "../omni9_inner_critic_growth/omni9_core.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// =========================================================================
// Omni-Live Native C++17 FP64 Engine
//   Directly wraps the EXACT sealed Omni-9 `536 B` `OmniField9` brain!
//   Adds:
//     1. Live cortical column + myelin + Slow WM + Inner-Critic telemetry
//     2. Step-by-step silent thinking trace recorder (verifying u_throat == 0.0!)
//     3. Real 16 kHz Klatt vocal-tract waveform synthesizer (for WAV export)
// =========================================================================

namespace omnilive {

constexpr int SR_HZ = 16000;
constexpr int HOP_SMP = 320; // 20 ms = 50 Hz

struct ThoughtEvent {
  int hop_idx;
  int imagined_syl;
  double imagined_cos;
  double critic_eval;
  double p_loop;
  int accepted;       // 1 = accepted & spoke, 0 = rejected & hopped silently!
  double max_u_throat; // MUST be 0.0 during silent thinking!
};

struct LiveSession {
  omni9::Omni9EvalBuf buf;
  omni9::Rng rng;
  float dna[omni9::G_PAD];
  int arm_id;
  uint64_t seed;

  int secret_t[2];      // Per-life secret target syllables for "/ma/" (0) and "/su/" (8)
  int cols_pre_growth;
  bool stage_babbled;
  bool stage_childhood;
  bool stage_social;
  bool stage_midlife;

  // Live telemetry for UI microscope
  int current_obj_id;     // -1 = blank, 0..7 = object
  double current_cx, current_cy;
  int last_spoken_syl;
  double last_spoken_cos;
  double last_max_amp;
  double last_max_l3_act;
  double last_think_max_u;
  double last_step_ms;
  double last_ear_24[omni9::B_AUD];
  double last_m_pos[omni9::N_VOC];
  double last_spec[omni9::T_REF][omni9::B_AUD];
  int col_birth_stage[omni9::K_MAX]; // 1=childhood, 2=midlife!
  double col_last_act[omni9::K_MAX];
  std::vector<ThoughtEvent> last_thoughts;
  std::vector<int16_t> last_wav;

  // Klatt 16 kHz phase state for real waveform synthesis
  double glot_phase;
  double r1_y1, r1_y2, r2_y1, r2_y2, r3_y1, r3_y2, rf_y1, rf_y2, rn_y1, rn_y2;

  void reset_wav_synth() {
    glot_phase = 0.0;
    r1_y1 = r1_y2 = r2_y1 = r2_y2 = r3_y1 = r3_y2 = rf_y1 = rf_y2 = rn_y1 = rn_y2 = 0.0;
    last_wav.clear();
  }

  // Synthesize 20 ms (320 samples @ 16 kHz) of real Klatt speech from current 10D baby_tract.m_pos!
  void synth_20ms_from_tract(const omni9::Klatt10World &tract, std::vector<int16_t> &out) {
    double m_sq = 0.0;
    for (int i = 0; i < omni9::N_VOC; i++) m_sq += tract.m_pos[i] * tract.m_pos[i];
    double m_rms = std::sqrt(m_sq / double(omni9::N_VOC));
    double effort = omni9::om_sig2(6.0 * (m_rms - 0.14));
    double y[omni9::N_VOC];
    for (int r = 0; r < omni9::N_VOC; r++) {
      double s = 0.0;
      for (int c = 0; c < omni9::N_VOC; c++) s += tract.Q[r][c] * tract.m_pos[c];
      y[r] = s;
    }
    double voicing = omni9::om_sig2(y[0] - 0.05);
    double f0      = 130.0 + 130.0 * omni9::om_sig2(y[1]);
    double f1      = 260.0 + 640.0 * omni9::om_sig2(y[2]);
    double f2      = 800.0 + 1850.0 * omni9::om_sig2(y[3]);
    double f3      = 2100.0 + 1100.0 * omni9::om_sig2(y[4]);
    double closure = omni9::om_sig2(y[5] - 0.10);
    double nasal   = omni9::om_sig2(y[6] - 0.10);
    double asp     = omni9::om_sig2(y[7] - 0.15);
    double fric    = omni9::om_sig2(y[8] - 0.15);
    double f_fric  = 2200.0 + 4200.0 * omni9::om_sig2(y[9]);

    double oral_open = std::max(0.0, 1.0 - 0.95 * closure);
    double total_drive = effort * (voicing * (oral_open + 0.8 * nasal + 0.15) + asp + fric);
    if (total_drive < 0.04 || m_rms < 0.08) {
      for (int n = 0; n < HOP_SMP; n++) out.push_back(0);
      return;
    }
    double a1, b1, c1, a2, b2, c2, a3, b3, c3, af, bf, cf, an, bn, cn;
    tract.res_coeffs(f1, 80.0, a1, b1, c1);
    tract.res_coeffs(f2, 115.0, a2, b2, c2);
    tract.res_coeffs(f3, 180.0, a3, b3, c3);
    tract.res_coeffs(f_fric, 700.0, af, bf, cf);
    tract.res_coeffs(275.0, 90.0, an, bn, cn);

    for (int n = 0; n < HOP_SMP; n++) {
      glot_phase += f0 / double(SR_HZ);
      if (glot_phase >= 1.0) glot_phase -= 1.0;
      // Rosenberg glottal derivative pulse
      double g_src = 0.0;
      if (glot_phase < 0.40) g_src = std::sin(3.14159265358979 * glot_phase / 0.40);
      else if (glot_phase < 0.56) g_src = -0.7 * std::sin(3.14159265358979 * (glot_phase - 0.40) / 0.16);
      double nz = 0.45 * (rng.uniform() * 2.0 - 1.0);
      double v_in = voicing * g_src + 0.35 * asp * nz;

      double o1 = a1 * v_in + b1 * r1_y1 + c1 * r1_y2; r1_y2 = r1_y1; r1_y1 = o1;
      double o2 = a2 * o1   + b2 * r2_y1 + c2 * r2_y2; r2_y2 = r2_y1; r2_y1 = o2;
      double o3 = a3 * o2   + b3 * r3_y1 + c3 * r3_y2; r3_y2 = r3_y1; r3_y1 = o3;
      double on = an * v_in + bn * rn_y1 + cn * rn_y2; rn_y2 = rn_y1; rn_y1 = on;
      double of = af * nz   + bf * rf_y1 + cf * rf_y2; rf_y2 = rf_y1; rf_y1 = of;

      double smp = effort * (0.45 * oral_open * o3 + 0.35 * nasal * on + 0.45 * fric * of);
      smp = std::tanh(smp * 1.4);
      int iv = int(smp * 26000.0);
      if (iv > 32767) iv = 32767;
      if (iv < -32768) iv = -32768;
      out.push_back(int16_t(iv));
    }
  }

  int classify_spec(const double sp[omni9::T_REF][omni9::B_AUD], int n_cls, double &best_cos) const {
    int best_c = -1; best_cos = -1.0;
    for (int c = 0; c < n_cls; c++) {
      double cf = omni9::cos_seq_var(sp, buf.ref_specs[c], 0, omni9::T_REF - 2);
      if (cf > best_cos) { best_cos = cf; best_c = c; }
    }
    return best_c;
  }

  void refresh_col_activations() {
    double v_now[omni9::L1_CAP];
    if (buf.retina.cached_lum > 0.015)
      buf.brain.sheet_v1.forward_pool(buf.retina.cached_patches, omni9::N_PATCH, false, buf.brain.g, v_now);
    else
      for (int j = 0; j < omni9::L1_CAP; j++) v_now[j] = 0.0;
    double a_tr2 = 0.0;
    for (int j = 0; j < omni9::L1_CAP; j++) a_tr2 += buf.brain.a_trace[j] * buf.brain.a_trace[j];
    double vis_div = 1.0 / (1.0 + 16.0 * a_tr2);
    double l3_cue[omni9::L3_DIM];
    for (int j = 0; j < omni9::L1_CAP; j++) {
      l3_cue[j] = v_now[j] * vis_div;
      l3_cue[omni9::L1_CAP + j] = buf.brain.a_trace[j];
    }
    for (int k = 0; k < buf.brain.active; k++) {
      double d2 = 0.0;
      for (int j = 0; j < omni9::L3_DIM; j++) {
        double df = l3_cue[j] - buf.brain.center[k][j];
        d2 += df * df;
      }
      col_last_act[k] = std::exp(-buf.brain.beta[k] * d2);
    }
    last_max_l3_act = 0.0;
    for (int k = 0; k < buf.brain.active; k++)
      if (col_last_act[k] > last_max_l3_act) last_max_l3_act = col_last_act[k];
  }

  void tag_new_cols(int stage_code) {
    for (int k = 0; k < buf.brain.active; k++)
      if (col_birth_stage[k] == 0) col_birth_stage[k] = stage_code;
  }

  void init_birth(const float *dna_in, uint64_t sd) {
    seed = sd;
    arm_id = 2; // C_Omni9_InnerCritic_Growth
    for (int i = 0; i < omni9::G_PAD; i++) dna[i] = dna_in[i];
    rng = omni9::Rng(seed ^ 0x0A99876543211ULL);
    buf.caregiver.init(0, true);
    buf.baby_tract.init(seed ^ 0x0B88765432109ULL, false);
    buf.brain.init(dna, arm_id, 64);
    buf.retina.clear();

    double traj[omni9::T_REF][omni9::N_VOC];
    for (int s = 0; s < 10; s++) {
      omni9::build_syllable_traj_var(s, 0.0, omni9::T_REF, traj);
      buf.caregiver.reset();
      for (int t = 0; t < omni9::T_REF; t++) buf.caregiver.step(traj[t], buf.ref_specs[s][t]);
    }
    const int ring_nodes[3] = {1, 3, 4}; // "pa", "shi", "di"
    const int pair_tbl[6][2] = {{0, 1}, {1, 0}, {0, 2}, {2, 0}, {1, 2}, {2, 1}};
    int pid = int((rng.next_u64() >> 7) % 6ULL);
    secret_t[0] = ring_nodes[pair_tbl[pid][0]];
    secret_t[1] = ring_nodes[pair_tbl[pid][1]];

    cols_pre_growth = 0;
    stage_babbled = stage_childhood = stage_social = stage_midlife = false;
    current_obj_id = -1; current_cx = 12.0; current_cy = 12.0;
    last_spoken_syl = -1; last_spoken_cos = 0.0; last_max_amp = 0.0; last_max_l3_act = 0.0;
    last_think_max_u = 0.0; last_step_ms = 0.0;
    for (int b = 0; b < omni9::B_AUD; b++) last_ear_24[b] = 0.0;
    for (int i = 0; i < omni9::N_VOC; i++) last_m_pos[i] = 0.0;
    for (int t = 0; t < omni9::T_REF; t++)
      for (int b = 0; b < omni9::B_AUD; b++) last_spec[t][b] = 0.0;
    for (int k = 0; k < omni9::K_MAX; k++) { col_birth_stage[k] = 0; col_last_act[k] = 0.0; }
    last_thoughts.clear();
    reset_wav_synth();
  }

  void run_babble() {
    double u_bab[omni9::N_VOC]={}, target_bab[omni9::N_VOC]={}, prev_m[omni9::N_VOC]={};
    double aud[omni9::B_AUD]={}, paud[omni9::B_AUD]={};
    buf.baby_tract.reset();
    for (int t = 0; t < 500; t++) {
      if (t % 6 == 0)
        for (int i = 0; i < omni9::N_VOC; i++)
          target_bab[i] = omni9::om_clamp(buf.brain.g.babble_amp * rng.normal(), -1.0, 1.0);
      for (int i = 0; i < omni9::N_VOC; i++) u_bab[i] = 0.55 * u_bab[i] + 0.45 * target_bab[i];
      double amp = buf.baby_tract.step(u_bab, aud);
      buf.brain.update_dorsal(aud, paud, buf.baby_tract.m_pos, amp);
      buf.brain.update_forward_nlms(buf.baby_tract.m_pos, prev_m, aud);
      for (int i = 0; i < omni9::N_VOC; i++) prev_m[i] = buf.baby_tract.m_pos[i];
      for (int b = 0; b < omni9::B_AUD; b++) paud[b] = aud[b];
    }
    stage_babbled = true;
  }

  void run_childhood(int n_epochs = 10) {
    if (!stage_babbled) run_babble();
    double damp = 0.0;
    const int c_src[3] = {1, 3, 4}, c_dst[3] = {3, 4, 1};
    for (int ep = 0; ep < n_epochs; ep++) {
      for (int s = 0; s < 6; s++) {
        int idx = (s + ep) % 6;
        omni9::clear_scene9(buf, true, rng, damp);
        buf.retina.render_object(idx, 6.0 + 5.0 * rng.uniform(), 6.0 + 5.0 * rng.uniform(), rng);
        omni9::run_50hz_stream9(buf, omni9::D_ECHO, buf.ref_specs[idx], omni9::T_REF, true, false, rng, damp);
        omni9::run_50hz_stream9(buf, omni9::T_REF + 8, nullptr, 0, true, false, rng, damp);
      }
      for (int ci = 0; ci < 3; ci++) {
        omni9::clear_scene9(buf, true, rng, damp);
        omni9::run_50hz_stream9(buf, omni9::D_ECHO, buf.ref_specs[c_src[ci]], omni9::T_REF, true, false, rng, damp);
        omni9::run_50hz_stream9(buf, omni9::T_REF + 8, nullptr, 0, true, false, rng, damp);
        buf.baby_tract.reset();
        omni9::run_50hz_stream9(buf, omni9::D_ECHO, buf.ref_specs[c_dst[ci]], omni9::T_REF, true, false, rng, damp);
        omni9::run_50hz_stream9(buf, omni9::T_REF + 8, nullptr, 0, true, false, rng, damp);
      }
    }
    tag_new_cols(1);
    cols_pre_growth = buf.brain.active;
    stage_childhood = true;
  }

  void run_social_school(int n_trials = 30, int rule_t0 = -1, int rule_t1 = -1) {
    if (!stage_childhood) run_childhood(10);
    if (rule_t0 >= 0 && rule_t1 >= 0 && rule_t0 != rule_t1) {
      secret_t[0] = rule_t0;
      secret_t[1] = rule_t1;
    }
    const int ctx_syls[2] = {0, 8}; // "/ma/" vs "/su/"
    const int ring_nodes[3] = {1, 3, 4};
    for (int tr = 0; tr < n_trials; tr++) {
      int c_bit = tr & 1;
      int obj_id = ring_nodes[(tr / 2) % 3];
      bool ok = false; int hops = 0;
      omni9::run_counterfactual_trial9(buf, ctx_syls[c_bit], obj_id, secret_t[c_bit], 62, true, 6, rng, ok, hops);
    }
    stage_social = true;
  }

  void teach_midlife_obj6(int n_exposures = 8) {
    if (!stage_childhood) run_childhood(10);
    double damp = 0.0;
    for (int ep = 0; ep < n_exposures; ep++) {
      omni9::clear_scene9(buf, true, rng, damp);
      buf.retina.render_object(6, 6.0 + 5.0 * rng.uniform(), 6.0 + 5.0 * rng.uniform(), rng);
      omni9::run_50hz_stream9(buf, omni9::D_ECHO, buf.ref_specs[6], omni9::T_REF, true, false, rng, damp);
      omni9::run_50hz_stream9(buf, omni9::T_REF + 8, nullptr, 0, true, false, rng, damp);

      omni9::clear_scene9(buf, true, rng, damp);
      omni9::run_50hz_stream9(buf, omni9::D_ECHO, buf.ref_specs[6], omni9::T_REF, true, false, rng, damp);
      omni9::run_50hz_stream9(buf, omni9::T_REF + 8, nullptr, 0, true, false, rng, damp);
      buf.baby_tract.reset();
      omni9::run_50hz_stream9(buf, omni9::D_ECHO, buf.ref_specs[1], omni9::T_REF, true, false, rng, damp);
      omni9::run_50hz_stream9(buf, omni9::T_REF + 8, nullptr, 0, true, false, rng, damp);
    }
    tag_new_cols(2);
    stage_midlife = true;
  }

  // Interactive test: optional Context Cue (0="/ma/", 8="/su/", -1=none), delay_ms (0, 2000, 3500),
  // shifted-2D visual object (obj_id 0..7 at (cx, cy)), optional manual smile/head-shake (+1/-1/0)!
  void interact_trial(int ctx_cue_syl, int silence_ticks, int obj_id, double cx, double cy, int plastic_slow_flag) {
    double damp = 0.0;
    last_thoughts.clear();
    reset_wav_synth();
    buf.brain.last_think_u = 0.0;
    omni9::clear_scene9(buf, true, rng, damp);

    // 1. Optional Caregiver Context Cue + Silence Delay!
    if (ctx_cue_syl >= 0 && ctx_cue_syl < 10) {
      omni9::run_50hz_stream9(buf, omni9::D_ECHO, buf.ref_specs[ctx_cue_syl], omni9::T_REF, false, plastic_slow_flag != 0, rng, damp);
      omni9::run_50hz_stream9(buf, omni9::T_REF + 8, nullptr, 0, false, plastic_slow_flag != 0, rng, damp);
      if (silence_ticks > 0)
        omni9::run_50hz_stream9(buf, silence_ticks, nullptr, 0, false, plastic_slow_flag != 0, rng, damp);
    }

    // 2. Render visual object at user-chosen 2D position (cx, cy)!
    buf.baby_tract.reset();
    current_obj_id = obj_id; current_cx = cx; current_cy = cy;
    if (obj_id >= 0 && obj_id < 8) buf.retina.render_object(obj_id, cx, cy, rng);
    else buf.retina.clear();

    // 3. Run 50 Hz brain step-by-step, recording EVERY silent thought & Critic evaluation!
    for (int t = 0; t < omni9::T_REF; t++)
      for (int b = 0; b < omni9::B_AUD; b++) last_spec[t][b] = 0.0;
    int rec_t = 0; bool started = false;
    double self_a[omni9::B_AUD] = {}, u_cmd[omni9::N_VOC] = {};
    double imag_spec[omni9::T_REF][omni9::B_AUD] = {};
    int imag_t = 0;
    int hop_num = 0;
    double hop_max_u = 0.0;
    last_max_amp = 0.0;

    auto t0 = std::chrono::steady_clock::now();
    int n_steps = 0;
    for (int t = 0; t < 240; t++) {
      bool was_prep = (buf.brain.v_ready >= 0.0 && buf.brain.v_ready <= 1.0);
      buf.brain.step(buf.retina, self_a, buf.baby_tract.m_pos, 0.0, false, plastic_slow_flag != 0, rng, u_cmd);
      double amp = buf.baby_tract.step(u_cmd, self_a);
      n_steps++;
      if (amp > last_max_amp) last_max_amp = amp;

      if (was_prep) {
        for (int i = 0; i < omni9::N_VOC; i++) hop_max_u = std::max(hop_max_u, std::fabs(u_cmd[i]));
        // Record internal cerebellar inner-ear audio for classifying what the brain silently imagined!
        double pred[omni9::B_AUD];
        buf.brain.predict_forward_nlms(buf.brain.m_imag, buf.brain.prev_m_imag, pred);
        if (imag_t < omni9::T_REF) {
          for (int b = 0; b < omni9::B_AUD; b++) imag_spec[imag_t][b] = pred[b];
          imag_t++;
        }
        if (buf.brain.cycle_just_ended) {
          double icos = 0.0;
          int isyl = classify_spec(imag_spec, 7, icos);
          bool accepted = (buf.brain.v_ready > 1.0);
          last_thoughts.push_back({
            hop_num, isyl, icos, buf.brain.slow_wm.last_eval,
            buf.brain.last_loop_prob, accepted ? 1 : 0, hop_max_u
          });
          hop_num++;
          imag_t = 0;
          hop_max_u = 0.0;
          for (int tt = 0; tt < omni9::T_REF; tt++)
            for (int b = 0; b < omni9::B_AUD; b++) imag_spec[tt][b] = 0.0;
        }
      }

      if (!started && buf.brain.v_ready > 1.0) started = true;
      if (started && rec_t < omni9::T_REF) {
        for (int b = 0; b < omni9::B_AUD; b++) last_spec[rec_t][b] = self_a[b];
        synth_20ms_from_tract(buf.baby_tract, last_wav);
        rec_t++;
      }
      if (started && rec_t >= omni9::T_REF) break;
    }
    auto t1 = std::chrono::steady_clock::now();
    last_step_ms = (n_steps > 0) ? (std::chrono::duration<double, std::milli>(t1 - t0).count() / n_steps) : 0.0;
    last_think_max_u = buf.brain.last_think_u;

    for (int b = 0; b < omni9::B_AUD; b++) last_ear_24[b] = self_a[b];
    for (int i = 0; i < omni9::N_VOC; i++) last_m_pos[i] = buf.baby_tract.m_pos[i];

    refresh_col_activations();
    if (!started || (last_max_amp < 0.035 && last_max_l3_act < 0.50)) {
      last_spoken_syl = -1; last_spoken_cos = 0.0;
      last_wav.clear();
    } else {
      double c = 0.0;
      int s = classify_spec(last_spec, 7, c);
      if (c < 0.45) { last_spoken_syl = -1; last_spoken_cos = c; last_wav.clear(); }
      else { last_spoken_syl = s; last_spoken_cos = c; }
    }
  }

  void deliver_feedback(double r_sparse) {
    double zero_ear[omni9::B_AUD] = {}, u_cmd[omni9::N_VOC] = {};
    buf.retina.clear();
    buf.brain.step(buf.retina, zero_ear, buf.baby_tract.m_pos, r_sparse, false, true, rng, u_cmd);
  }
};

static std::unique_ptr<LiveSession> g_sess;

} // namespace omnilive

extern "C" {

void ol_init(const float *dna, uint64_t seed) {
  omnilive::g_sess = std::make_unique<omnilive::LiveSession>();
  omnilive::g_sess->init_birth(dna, seed);
}
void ol_babble() { if (omnilive::g_sess) omnilive::g_sess->run_babble(); }
void ol_childhood(int n_ep) { if (omnilive::g_sess) omnilive::g_sess->run_childhood(n_ep); }
void ol_social(int n_tr, int t0, int t1) { if (omnilive::g_sess) omnilive::g_sess->run_social_school(n_tr, t0, t1); }
void ol_midlife_obj6(int n_ep) { if (omnilive::g_sess) omnilive::g_sess->teach_midlife_obj6(n_ep); }
void ol_interact(int ctx_syl, int sil_ticks, int obj_id, double cx, double cy, int plastic_slow) {
  if (omnilive::g_sess) omnilive::g_sess->interact_trial(ctx_syl, sil_ticks, obj_id, cx, cy, plastic_slow);
}
void ol_feedback(double r_sparse) { if (omnilive::g_sess) omnilive::g_sess->deliver_feedback(r_sparse); }

int ol_get_wav(int16_t *dst, int max_len) {
  if (!omnilive::g_sess) return 0;
  int n = int(omnilive::g_sess->last_wav.size());
  if (n > max_len) n = max_len;
  if (n > 0) std::memcpy(dst, omnilive::g_sess->last_wav.data(), size_t(n) * sizeof(int16_t));
  return n;
}

int ol_get_state_json(char *buf_out, int max_bytes) {
  if (!omnilive::g_sess) return 0;
  auto &S = *omnilive::g_sess;
  std::string j;
  j.reserve(32768);
  char tmp[512];
  std::snprintf(tmp, sizeof(tmp),
    "{\"seed\":%llu,\"secret_t\":[%d,%d],\"stages\":{\"babble\":%d,\"childhood\":%d,\"social\":%d,\"midlife\":%d},"
    "\"counts\":{\"v1\":%d,\"a1\":%d,\"l3\":%d,\"l3_pre_midlife\":%d,\"slow\":%d},"
    "\"last\":{\"obj\":%d,\"cx\":%.2f,\"cy\":%.2f,\"spoken\":%d,\"cos\":%.4f,\"max_amp\":%.4f,\"max_l3_act\":%.4f,"
    "\"think_max_u\":%.8f,\"step_ms\":%.5f,\"tag_armed\":%d},",
    (unsigned long long)S.seed, S.secret_t[0], S.secret_t[1],
    S.stage_babbled?1:0, S.stage_childhood?1:0, S.stage_social?1:0, S.stage_midlife?1:0,
    S.buf.brain.sheet_v1.active, S.buf.brain.sheet_a1.active, S.buf.brain.active,
    S.cols_pre_growth, S.buf.brain.slow_wm.active,
    S.current_obj_id, S.current_cx, S.current_cy, S.last_spoken_syl, S.last_spoken_cos, S.last_max_amp, S.last_max_l3_act,
    S.last_think_max_u, S.last_step_ms, S.buf.brain.slow_wm.tag_armed?1:0);
  j += tmp;

  // L3 columns
  j += "\"l3_cols\":[";
  for (int k = 0; k < S.buf.brain.active; k++) {
    if (k > 0) j += ",";
    std::snprintf(tmp, sizeof(tmp), "{\"id\":%d,\"act\":%.4f,\"myelin\":%.4f,\"rho\":%.4f,\"val\":%.3f,\"stage\":%d}",
      k, S.col_last_act[k], S.buf.brain.myelin[k], S.buf.brain.rho_col[k], S.buf.brain.value[k], S.col_birth_stage[k]);
    j += tmp;
  }
  j += "],\"slow_cols\":[";
  for (int k = 0; k < S.buf.brain.slow_wm.active; k++) {
    if (k > 0) j += ",";
    std::snprintf(tmp, sizeof(tmp), "{\"id\":%d,\"z\":%.4f,\"myelin\":%.4f,\"val\":%.3f}",
      k, S.buf.brain.slow_wm.z[k], S.buf.brain.slow_wm.myelin[k], S.buf.brain.slow_wm.value[k]);
    j += tmp;
  }
  j += "],\"thoughts\":[";
  for (size_t i = 0; i < S.last_thoughts.size(); i++) {
    if (i > 0) j += ",";
    const auto &e = S.last_thoughts[i];
    std::snprintf(tmp, sizeof(tmp),
      "{\"hop\":%d,\"syl\":%d,\"cos\":%.3f,\"eval\":%.4f,\"p_loop\":%.4f,\"accepted\":%d,\"max_u\":%.8f}",
      e.hop_idx, e.imagined_syl, e.imagined_cos, e.critic_eval, e.p_loop, e.accepted, e.max_u_throat);
    j += tmp;
  }
  j += "],\"retina_rgb\":[";
  for (int y = 0; y < omni9::IMG_S; y++) {
    for (int x = 0; x < omni9::IMG_S; x++) {
      if (y > 0 || x > 0) j += ",";
      int r = int(S.buf.retina.img[y][x][0] * 255.0);
      int g = int(S.buf.retina.img[y][x][1] * 255.0);
      int b = int(S.buf.retina.img[y][x][2] * 255.0);
      std::snprintf(tmp, sizeof(tmp), "%d,%d,%d", r, g, b);
      j += tmp;
    }
  }
  j += "],\"spec24\":[";
  for (int t = 0; t < omni9::T_REF; t++) {
    if (t > 0) j += ",";
    j += "[";
    for (int b = 0; b < omni9::B_AUD; b++) {
      if (b > 0) j += ",";
      std::snprintf(tmp, sizeof(tmp), "%.3f", S.last_spec[t][b]);
      j += tmp;
    }
    j += "]";
  }
  j += "],\"m_pos\":[";
  for (int i = 0; i < omni9::N_VOC; i++) {
    if (i > 0) j += ",";
    std::snprintf(tmp, sizeof(tmp), "%.3f", S.last_m_pos[i]);
    j += tmp;
  }
  j += "]}";
  int len = int(j.size());
  if (len >= max_bytes) len = max_bytes - 1;
  std::memcpy(buf_out, j.data(), size_t(len));
  buf_out[len] = '\0';
  return len;
}

} // extern "C"
