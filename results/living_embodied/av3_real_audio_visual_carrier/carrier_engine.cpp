#ifndef AV_USE_DOUBLE
#define AV_USE_DOUBLE
#endif
#include "../av2e_grand_unified_scaling/av2e_core.hpp"
#include <cmath>
#include <cstring>

using namespace av2e;

struct CarrierHandle {
  AV2EBrain br;
  Rng rng;
  double m_pos[N_VOC];
  double m_vel[N_VOC];
  double prev_u[N_VOC];
};

struct CarrierTelemetry {
  double out_u[N_VOC];
  double gaze_x;
  double gaze_y;
  double total_act;
  double weighted_mastery;
  double g_fam;
  double err_aud;
  double atp_total;
  double atp_remodel;
  int active_cols;
  int zone_id; // 0: [0,rho] Mastered, 1: [rho,1] Uncertain, 2: >1 Unknown (Honest Silence)
  double p_col[K_MAX];
  double rho_col[K_MAX];
  double myelin_col[K_MAX];
  double beta_col[K_MAX];
};

extern "C" {

int av_carrier_sizeof_telemetry() { return int(sizeof(CarrierTelemetry)); }
int av_carrier_k_max() { return K_MAX; }

void *av_carrier_create(const float *dna, int arm, int capacity, uint64_t seed) {
  auto *h = new CarrierHandle();
  h->br.init(dna, arm, capacity);
  h->rng = Rng(seed ? seed : 20261222ULL);
  for (int i = 0; i < N_VOC; i++) {
    h->m_pos[i] = 0.0;
    h->m_vel[i] = 0.0;
    h->prev_u[i] = 0.0;
  }
  return static_cast<void *>(h);
}

void av_carrier_destroy(void *ptr) {
  delete static_cast<CarrierHandle *>(ptr);
}

void av_carrier_reset_gaze(void *ptr) {
  auto *h = static_cast<CarrierHandle *>(ptr);
  h->br.gx = 0.0;
  h->br.gy = 0.0;
  h->br.gvx = 0.0;
  h->br.gvy = 0.0;
}

void av_carrier_store_hipp(void *ptr, const double *vis_raw, const double *aud_snap, double /*prio*/) {
  auto *h = static_cast<CarrierHandle *>(ptr);
  h->br.record_hipp(vis_raw, aud_snap);
}

void av_carrier_step(void *ptr, const double *vis_raw, const double *periph,
                     const double *aud_raw, double social_raw,
                     int adapt, int plastic, int listen_mode, int dream_mode, int freeze_gaze,
                     CarrierTelemetry *tel) {
  auto *h = static_cast<CarrierHandle *>(ptr);
  double nz[N_VOC];
  for (int i = 0; i < N_VOC; i++) nz[i] = h->rng.normal();

  // Convert 2D peripheral visual salience vector (dx, dy) into 4-quadrant retinal salience
  if (!freeze_gaze && periph) {
    double dx = periph[0], dy = periph[1];
    double sx_l = av_gate(-3.5 * dx), sx_r = 1.0 - sx_l;
    double sy_t = av_gate(-3.5 * dy), sy_b = 1.0 - sy_t;
    double q_sal[4] = {sx_l * sy_t, sx_r * sy_t, sx_l * sy_b, sx_r * sy_b};
    h->br.update_gaze(q_sal, true);
  }

  // Advance internal virtual vocal muscle kinematics (40 ms physical lag)
  for (int i = 0; i < N_VOC; i++) {
    double ue = av_clamp(h->prev_u[i], -1.0, 1.0);
    double nm = 0.55 * h->m_pos[i] + 0.45 * ue;
    h->m_vel[i] = (nm - h->m_pos[i]) * 50.0;
    h->m_pos[i] = nm;
  }

  double out_u[N_VOC]{};
  bool has_social = (social_raw > 0.01);
  h->br.tick(vis_raw, aud_raw, h->m_pos, h->m_vel, nz,
             adapt != 0, plastic != 0, listen_mode != 0,
             social_raw, has_social, dream_mode != 0, out_u);

  for (int i = 0; i < N_VOC; i++) h->prev_u[i] = out_u[i];

  if (tel) {
    for (int i = 0; i < N_VOC; i++) tel->out_u[i] = out_u[i];
    tel->gaze_x = h->br.gx;
    tel->gaze_y = h->br.gy;
    tel->total_act = h->br.total_act;
    tel->weighted_mastery = h->br.weighted_mastery;
    tel->g_fam = h->br.g_fam_last;
    tel->err_aud = h->br.E_err;
    tel->atp_total = h->br.atp_total;
    tel->atp_remodel = h->br.atp_remodel;
    tel->active_cols = h->br.active;
    // Native 3-Zone Cognitive Meter directly from zero-softmax microcolumn geometry!
    if (h->br.total_act < 0.35 && h->br.g_fam_last < 0.35) tel->zone_id = 2; // > 1 Unknown (Honest Silence)
    else if (h->br.weighted_mastery < 0.50) tel->zone_id = 1;                // [rho, 1] Uncertain
    else tel->zone_id = 0;                                                   // [0, rho] Clear Mastery
    for (int k = 0; k < K_MAX; k++) {
      tel->p_col[k] = h->br.p_col[k];
      tel->rho_col[k] = h->br.rho_col[k];
      tel->myelin_col[k] = h->br.myelin[k];
      tel->beta_col[k] = h->br.beta[k];
    }
  }
}

double av_carrier_dream_burst(void *ptr, int n_episodes, int ticks_per_ep) {
  auto *h = static_cast<CarrierHandle *>(ptr);
  int n_valid = 0;
  for (int s = 0; s < HIPP_CAP; s++) if (h->br.hipp[s].valid) n_valid++;
  if (n_valid == 0) return 0.0;
  double max_u = 0.0;
  double nz[N_VOC]{}, u_out[N_VOC]{};
  int ridx = 0;
  for (int ep = 0; ep < n_episodes; ep++) {
    int slot = -1;
    for (int t = 0; t < HIPP_CAP; t++) {
      int c = (ridx++) % HIPP_CAP;
      if (h->br.hipp[c].valid) { slot = c; break; }
    }
    if (slot < 0) break;
    for (int j = 0; j < B_AUD; j++) h->br.echo[j] = h->br.hipp[slot].aud[j];
    for (int tt = 0; tt < ticks_per_ep; tt++) {
      for (int i = 0; i < N_VOC; i++) nz[i] = h->rng.normal();
      double u_prev[N_VOC];
      for (int i = 0; i < N_VOC; i++) u_prev[i] = h->br.ch[i].prev_u;
      double imag_aud[B_AUD];
      h->br.predict_aud_from_u(u_prev, imag_aud);
      h->br.tick(h->br.hipp[slot].vis, imag_aud, h->m_pos, h->m_vel, nz,
                 false, true, false, 0.0, false, true, u_out);
      for (int i = 0; i < N_VOC; i++) {
        double au = std::fabs(u_out[i]);
        if (au > max_u) max_u = au;
      }
    }
  }
  for (int j = 0; j < B_AUD; j++) h->br.echo[j] = 0.0;
  return max_u;
}

} // extern "C"
