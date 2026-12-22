#ifndef AV_USE_DOUBLE
#define AV_USE_DOUBLE
#endif
#include "../av7_core.hpp"
#include <cmath>
#include <cstring>

using namespace av7;

struct AV7CarrierHandle {
  AV7Brain *br;
  Rng rng;
  double m_pos[N_VOC];
  double m_vel[N_VOC];
  double prev_u[N_VOC];
};

struct AV7CarrierTelemetry {
  double out_u[N_VOC];
  double total_act;
  double weighted_mastery;
  double g_fam;
  double err_aud;
  double atp_total;
  int active_cols;
  int has_inhib;
  int zone_id; // 0: [0,rho] Mastered, 1: [rho,1] Uncertain, 2: >1 Unknown (Honest Silence)
};

extern "C" {

int av7_carrier_sizeof_telemetry() { return int(sizeof(AV7CarrierTelemetry)); }

void *av7_carrier_create(const float *dna, int arm, int capacity, uint64_t seed) {
  auto *h = new AV7CarrierHandle();
  h->br = new AV7Brain();
  h->br->init(dna, arm, capacity > 0 ? capacity : 4096);
  h->rng = Rng(seed ? seed : 20261222ULL);
  for (int i = 0; i < N_VOC; i++) {
    h->m_pos[i] = h->m_vel[i] = h->prev_u[i] = 0.0;
  }
  return static_cast<void *>(h);
}

void av7_carrier_destroy(void *ptr) {
  auto *h = static_cast<AV7CarrierHandle *>(ptr);
  if (h) {
    delete h->br;
    delete h;
  }
}

void av7_carrier_reset_transient(void *ptr, int keep_inhib) {
  auto *h = static_cast<AV7CarrierHandle *>(ptr);
  h->br->reset_transient(keep_inhib != 0);
  for (int i = 0; i < N_VOC; i++) h->m_pos[i] = h->m_vel[i] = h->prev_u[i] = 0.0;
}

void av7_carrier_step(void *ptr, const double *cue_raw, const double *aud_raw,
                      const double *self_aud,
                      int adapt, int plastic, int listen_mode, int silent_think, int allow_dend,
                      AV7CarrierTelemetry *tel) {
  auto *h = static_cast<AV7CarrierHandle *>(ptr);
  double nz[N_VOC];
  for (int i = 0; i < N_VOC; i++) nz[i] = h->rng.normal();

  for (int i = 0; i < N_VOC; i++) {
    double ue = av_clamp(h->prev_u[i], -1.0, 1.0);
    double nm = 0.55 * h->m_pos[i] + 0.45 * ue;
    h->m_vel[i] = (nm - h->m_pos[i]) * 50.0;
    h->m_pos[i] = nm;
  }

  double out_u[N_VOC]{};
  h->br->tick(cue_raw, aud_raw, self_aud, h->m_pos, h->m_vel, nz,
              adapt != 0, plastic != 0, listen_mode != 0, silent_think != 0, allow_dend != 0, out_u);
  for (int i = 0; i < N_VOC; i++) h->prev_u[i] = out_u[i];

  if (tel) {
    for (int i = 0; i < N_VOC; i++) tel->out_u[i] = out_u[i];
    tel->total_act = h->br->total_act;
    tel->weighted_mastery = h->br->weighted_mastery;
    tel->g_fam = h->br->g_fam_last;
    tel->err_aud = h->br->E_err;
    tel->atp_total = h->br->atp_total;
    tel->active_cols = h->br->active;
    tel->has_inhib = h->br->has_inhib ? 1 : 0;
    if (h->br->total_act < 0.25 && h->br->g_fam_last < 0.30) tel->zone_id = 2;
    else if (h->br->weighted_mastery < 0.50) tel->zone_id = 1;
    else tel->zone_id = 0;
  }
}

// Strictly Overt-Silent Multi-Hop System-2 Inner-Speech Loop (u_out === 0.0!)
void av7_carrier_multihop_think(void *ptr, const double *start_cue,
                                double *final_cue_out, int *steps_out, double *max_u_out) {
  auto *h = static_cast<AV7CarrierHandle *>(ptr);
  h->br->reset_transient(false);
  double cur[B_AUD], nxt[B_AUD], cln[B_AUD];
  for (int j = 0; j < B_AUD; j++) cur[j] = start_cue[j];
  double zero_s[B_AUD]{}, nz[N_VOC]{}, u_out[N_VOC]{};
  double max_u = 0.0;
  int max_s = h->br->g.use_adaptive ? MAX_THINK_STEPS : 0;
  int steps = 0;
  for (int s = 0; s < max_s; s++) {
    steps++;
    for (int k = 0; k < h->br->active; k++) { h->br->h[k][0] = h->br->h[k][1] = 0.0; }
    for (int i = 0; i < N_VOC; i++) h->br->ch[i].prev_u = 0.0;
    for (int t = 0; t < 20; t++) {
      h->br->tick(cur, zero_s, zero_s, h->m_pos, h->m_vel, nz, false, false, false, true, false, u_out);
      for (int i = 0; i < N_VOC; i++) {
        double au = std::fabs(u_out[i]);
        if (au > max_u) max_u = au;
      }
    }
    double u_int[N_VOC];
    for (int i = 0; i < N_VOC; i++) u_int[i] = h->br->ch[i].prev_u;
    h->br->predict_aud_from_u(u_int, nxt);
    h->br->wernicke_cleanup(nxt, cln);
    double d_step = l2_aud(cln, cur);
    for (int j = 0; j < B_AUD; j++) cur[j] = h->br->g.inner_gain * cln[j];
    double h_logit = h->br->g.halt_b - h->br->g.halt_d * d_step +
                     h->br->g.halt_rho * h->br->weighted_mastery + h->br->g.halt_s * double(steps);
    if (h_logit > 0.0) break;
  }
  for (int j = 0; j < B_AUD; j++) final_cue_out[j] = cur[j];
  if (steps_out) *steps_out = steps;
  if (max_u_out) *max_u_out = max_u;
}

void av7_carrier_relational_route(void *ptr, const double *wm0, const double *wm1,
                                  const double *wm2, const double *wm3, double *routed_out) {
  auto *h = static_cast<AV7CarrierHandle *>(ptr);
  for (int j = 0; j < B_AUD; j++) {
    h->br->wm_slot[0][j] = wm0[j];
    h->br->wm_slot[1][j] = wm1[j];
    h->br->wm_slot[2][j] = wm2[j];
    h->br->wm_slot[3][j] = wm3[j];
  }
  h->br->prefrontal_relational_route(routed_out);
}

void av7_carrier_record_pain(void *ptr, const double *cue_raw, double pain_val) {
  auto *h = static_cast<AV7CarrierHandle *>(ptr);
  h->br->record_contradiction(cue_raw, pain_val);
}

void av7_carrier_backtrack_check(void *ptr, const double *cue_raw, int *triggered_out, double *max_u_out) {
  auto *h = static_cast<AV7CarrierHandle *>(ptr);
  h->br->reset_transient(false);
  double max_u = 0.0;
  if (h->br->g.use_backtrack) {
    double zero_s[B_AUD]{}, nz[N_VOC]{}, u_out[N_VOC]{}, imag[B_AUD], cln[B_AUD];
    for (int t = 0; t < 20; t++) {
      h->br->tick(cue_raw, zero_s, zero_s, h->m_pos, h->m_vel, nz, false, false, false, true, false, u_out);
      for (int i = 0; i < N_VOC; i++) {
        double au = std::fabs(u_out[i]);
        if (au > max_u) max_u = au;
      }
    }
    double u1[N_VOC];
    for (int i = 0; i < N_VOC; i++) u1[i] = h->br->ch[i].prev_u;
    h->br->predict_aud_from_u(u1, imag);
    h->br->wernicke_cleanup(imag, cln);
    double pain = h->br->predict_contradiction(cln);
    if (pain > h->br->g.bt_thresh) {
      for (int i = 0; i < N_VOC; i++) h->br->inhib_u[i] = u1[i];
      h->br->has_inhib = true;
    }
  }
  if (triggered_out) *triggered_out = h->br->has_inhib ? 1 : 0;
  if (max_u_out) *max_u_out = max_u;
}

double av7_carrier_curiosity_score(void *ptr, const double *cue_raw, double *act_out, double *rho_out) {
  auto *h = static_cast<AV7CarrierHandle *>(ptr);
  double a = 0.0, r = 0.0;
  h->br->peek_familiarity(cue_raw, a, r);
  if (act_out) *act_out = a;
  if (rho_out) *rho_out = r;
  return h->br->curiosity_score(cue_raw);
}

} // extern "C"
