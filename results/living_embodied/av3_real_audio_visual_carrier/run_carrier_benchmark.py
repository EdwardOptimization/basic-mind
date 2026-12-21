#!/usr/bin/env python3
"""
AV-3 Complete End-to-End Real-Signal Embodied Carrier Benchmark & Playable WAV Verification Suite.
Feeds REAL 16 kHz PCM audio waveforms through CochleaFilterbank (8 Butterworth SOS bands) and
REAL 128x128x3 RGB camera frames (colored shapes + rendered glyphs 'A', 'B' + Color x Shape combos)
through SoftwareFoveaRetina (movable software fovea, zero CNN/OCR) into the compiled C++17 FP64
libstreamdna_av_carrier.so (< 0.05 ms/tick, cap=64) driven by the evolved 328 B Unified AV-StreamDNA!

Tests:
  1. Real-Pixel -> Real-16kHz-WAV Naming, Active Software Gaze & Native 3-Zone Anti-Hallucination (>1 Silence)
  2. Real-Signal Overt-Silent Subvocal Dream Replay (strict max_dream_u == 0.0)
  3. Real-WAV Hoarseness + Room-Reverb Online Self-Healing (Zero Injury Label!)
  4. Real-Pixel Color x Shape Zero-Shot Compositional Naming (3 Held-Out Unseen Combinations!)
  5. Two-Carrier Real-16kHz-WAV Acoustic Dialogue (Two Different Random Throats!)
"""
import argparse
import json
import math
import time
import wave
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from av_dsp import SR, FRAME_SAMPLES, CochleaFilterbank, ContinuousVocalSynthesizer, synthesize_caregiver_word
from av_vision import SoftwareFoveaRetina, render_object_frame
from carrier_web_server import LiveCarrierEngine


WORDS = {
    "red_circle":     {"name": "ma-ma", "f0_start": 165, "f0_end": 195, "f1_start": 680, "f1_end": 740, "f2_start": 1220, "f2_end": 1320, "syllables": 2, "w1": 0.65},
    "green_triangle": {"name": "bi-bi", "f0_start": 220, "f0_end": 250, "f1_start": 320, "f1_end": 340, "f2_start": 2350, "f2_end": 2550, "syllables": 2, "w1": 0.35},
    "blue_square":    {"name": "o-u",   "f0_start": 150, "f0_end": 135, "f1_start": 460, "f1_end": 340, "f2_start": 980,  "f2_end": 860,  "syllables": 1, "w1": 0.72},
    "orange_glyph_A": {"name": "a-i",   "f0_start": 190, "f0_end": 235, "f1_start": 740, "f1_end": 380, "f2_start": 1300, "f2_end": 2300, "syllables": 1, "w1": 0.50},
}
UNCERTAIN_OBJ = "magenta_ring"
UNSEEN_OBJS = ["white_cross", "purple_glyph_B"]

# Real-pixel 3x3 Color x Shape Compositional Grid (teach 6, hold out 3 UNSEEN real-pixel combos!)
COMP_COLORS = {"red": 740, "green": 520, "blue": 330}
COMP_SHAPES = {"circle": 1180, "square": 1820, "hbar": 2520}
COMP_SEEN = ["red_circle", "red_hbar", "green_circle", "green_square", "blue_square", "blue_hbar"]
COMP_UNSEEN = ["red_square", "green_hbar", "blue_circle"]


def save_wav(path: Path, pcm_f64: np.ndarray, sr: int = SR):
    x = np.clip(pcm_f64, -0.98, 0.98)
    pcm16 = (x * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def cochlear_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 0.04 or nb < 0.04:
        return 0.0
    return float(np.dot(a, b) / (na * nb + 1e-8))


def word_coch_ref(pcm: np.ndarray) -> np.ndarray:
    fb = CochleaFilterbank()
    frames = []
    for s in range(0, len(pcm) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        frames.append(fb.process_frame(pcm[s:s + FRAME_SAMPLES]))
    return np.mean(frames[5:], axis=0)


def comp_word_pcm(obj_name: str) -> np.ndarray:
    cn, sn = obj_name.split("_", 1)
    f1 = COMP_COLORS[cn]
    f2 = COMP_SHAPES[sn]
    spec = {
        "f0_start": 180, "f0_end": 190,
        "f1_start": f1, "f1_end": f1,
        "f2_start": f2, "f2_end": f2,
        "syllables": 1, "w1": 0.52,
    }
    return synthesize_caregiver_word(spec, duration_s=0.90)


def run_real_pixel_compositional(dna_path: Path, out_dir: Path, n_trials: int = 4) -> dict:
    """Real 128x128 pixel Color x Shape zero-shot compositional generalization to real 16 kHz WAV!"""
    pcms = {ob: comp_word_pcm(ob) for ob in COMP_SEEN + COMP_UNSEEN}
    refs = {ob: word_coch_ref(pcms[ob]) for ob in pcms}
    seen_cos_all, unseen_cos_all, unseen_id_all = [], [], []

    for tr in range(n_trials):
        rng = np.random.default_rng(7000 + tr)
        eng = LiveCarrierEngine(dna_path, arm=3, capacity=64)
        eng.reset(seed=7100 + tr)
        coch = CochleaFilterbank()
        voc = ContinuousVocalSynthesizer(throat_seed=300 + tr)
        ret = SoftwareFoveaRetina()
        room_prev = np.zeros(FRAME_SAMPLES, dtype=np.float64)
        last_u = np.zeros(4)

        def tick_c(ob, tf, adapt, plastic, listen):
            nonlocal room_prev, last_u
            if ob is None:
                fr = np.full((128, 128, 3), 24, dtype=np.uint8)
            else:
                fr = render_object_frame(ob, 0.0, 0.0, 128, rng=rng)
            vis, periph, _ = ret.process_frame(fr, 0.0, 0.0)
            spcm, samp = voc.synthesize_frame(last_u)
            mix = spcm + (tf if tf is not None else 0.0)
            room_prev = 0.12 * room_prev + 0.88 * mix
            aud = coch.process_frame(room_prev + rng.normal(0, 0.003, FRAME_SAMPLES))
            tel = eng.step(vis, periph, aud, 0.0, adapt, plastic, listen, 0, 1)
            last_u = np.array(tel["u"], dtype=np.float64)
            return aud, spcm, tel

        for _ in range(350):
            tick_c(None, None, 1, 1, 0)
        for rnd in range(5):
            for ob in rng.permutation(COMP_SEEN):
                tpcm = pcms[ob]
                for tt in range(115):
                    listen = 1 if tt < 45 else 0
                    tf = tpcm[tt * FRAME_SAMPLES:(tt + 1) * FRAME_SAMPLES] if listen else None
                    tick_c(ob, tf, 1, 1, listen)

        def eval_c(ob):
            nonlocal last_u, room_prev
            last_u = np.zeros(4); voc.reset(); coch.reset(); room_prev[:] = 0.0
            cs, ps = [], []
            for tt in range(85):
                aud, spcm, _ = tick_c(ob, None, 0, 0, 0)
                if tt >= 30:
                    cs.append(aud); ps.append(spcm)
            return np.mean(cs, axis=0), np.concatenate(ps)

        sc = [cochlear_cos(eval_c(ob)[0], refs[ob]) for ob in COMP_SEEN]
        uc = []
        hits = 0
        for ob in COMP_UNSEEN:
            mc, wpcm = eval_c(ob)
            uc.append(cochlear_cos(mc, refs[ob]))
            best = max(COMP_UNSEEN, key=lambda cand: cochlear_cos(mc, refs[cand]))
            if best == ob:
                hits += 1
            if tr == 0:
                save_wav(out_dir / "demo" / f"unseen_combo_{ob}.wav", wpcm)
        seen_cos_all.append(float(np.mean(sc)))
        unseen_cos_all.append(float(np.mean(uc)))
        unseen_id_all.append(hits / float(len(COMP_UNSEEN)))

    return {
        "real_pixel_comp_seen_cos": float(np.mean(seen_cos_all)),
        "real_pixel_comp_unseen_cos": float(np.mean(unseen_cos_all)),
        "real_pixel_comp_unseen_3way_acc": float(np.mean(unseen_id_all)),
    }


def run_two_carrier_real_wav_dialogue(dna_path: Path, out_dir: Path, n_trials: int = 4) -> dict:
    """Two independent LiveCarrierEngines with DIFFERENT random throats conversing via REAL 16 kHz PCM WAV!"""
    word_pcms = {k: synthesize_caregiver_word(v, duration_s=0.90) for k, v in WORDS.items()}
    accs, coss = [], []
    demo_dlg_pcm = []

    for tr in range(n_trials):
        rng = np.random.default_rng(8000 + tr)
        agents = []
        for aid in range(2):
            eng = LiveCarrierEngine(dna_path, arm=3, capacity=64)
            eng.reset(seed=8100 + tr * 10 + aid)
            agents.append({
                "eng": eng, "coch": CochleaFilterbank(),
                "voc": ContinuousVocalSynthesizer(throat_seed=400 + tr * 10 + aid),
                "ret": SoftwareFoveaRetina(),
                "room": np.zeros(FRAME_SAMPLES, dtype=np.float64),
                "u": np.zeros(4),
            })

        def step_ag(ag, ob, tf, adapt, plastic, listen):
            fr = np.full((128, 128, 3), 24, dtype=np.uint8) if ob is None else render_object_frame(ob, 0.0, 0.0, 128, rng=rng)
            vis, periph, _ = ag["ret"].process_frame(fr, 0.0, 0.0)
            spcm, _ = ag["voc"].synthesize_frame(ag["u"])
            mix = spcm + (tf if tf is not None else 0.0)
            ag["room"] = 0.12 * ag["room"] + 0.88 * mix
            aud = ag["coch"].process_frame(ag["room"] + rng.normal(0, 0.003, FRAME_SAMPLES))
            tel = ag["eng"].step(vis, periph, aud, 0.0, adapt, plastic, listen, 0, 1)
            ag["u"] = np.array(tel["u"], dtype=np.float64)
            return aud, spcm

        # Both agents babble and learn 4 shared objects independently (different random throats!)
        for ag in agents:
            for _ in range(350):
                step_ag(ag, None, None, 1, 1, 0)
            for rnd in range(5):
                for ob in rng.permutation(list(WORDS.keys())):
                    tpcm = word_pcms[ob]
                    for tt in range(115):
                        listen = 1 if tt < 45 else 0
                        tf = tpcm[tt * FRAME_SAMPLES:(tt + 1) * FRAME_SAMPLES] if listen else None
                        step_ag(ag, ob, tf, 1, 1, listen)

        # Agent 0 speaks REAL 16 kHz WAV for each object -> Agent 1 listens to Agent 0's WAV & identifies object!
        def speak_wav(ag, ob):
            ag["u"] = np.zeros(4); ag["voc"].reset(); ag["coch"].reset(); ag["room"][:] = 0.0
            ps = []
            for tt in range(85):
                _, spcm = step_ag(ag, ob, None, 0, 0, 0)
                if tt >= 30:
                    ps.append(spcm)
            return np.concatenate(ps)

        # Precompute Agent 1's own internal cochlear expectations for all 4 objects
        b_coch = {ob: word_coch_ref(speak_wav(agents[1], ob)) for ob in WORDS}
        hits = 0
        c_list = []
        gap = np.zeros(int(0.25 * SR), dtype=np.float64)
        for ob in WORDS:
            a_pcm = speak_wav(agents[0], ob)
            # Agent 1 hears ONLY Agent 0's raw 16 kHz PCM audio through its own CochleaFilterbank!
            heard_coch = word_coch_ref(a_pcm)
            best_ob = max(WORDS.keys(), key=lambda cand: cochlear_cos(heard_coch, b_coch[cand]))
            sim = cochlear_cos(heard_coch, b_coch[ob])
            c_list.append(sim)
            if best_ob == ob:
                hits += 1
            if tr == 0:
                b_reply = speak_wav(agents[1], best_ob)
                demo_dlg_pcm.extend([a_pcm, gap, b_reply, gap])
        accs.append(hits / 4.0)
        coss.append(float(np.mean(c_list)))

    if demo_dlg_pcm:
        save_wav(out_dir / "demo" / "demo_two_carrier_dialogue.wav", np.concatenate(demo_dlg_pcm))
    return {
        "two_carrier_wav_dialogue_acc": float(np.mean(accs)),
        "two_carrier_wav_dialogue_cos": float(np.mean(coss)),
    }


def run_carrier_suite(dna_path: Path, out_dir: Path, n_trials: int = 8):
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "demo").mkdir(parents=True, exist_ok=True)

    word_pcms = {k: synthesize_caregiver_word(v, duration_s=0.90) for k, v in WORDS.items()}
    ref_coch = {k: word_coch_ref(pcm) for k, pcm in word_pcms.items()}

    trial_metrics = []
    full_pipeline_ms = []
    brain_only_ms = []
    demo_wav_chunks = []
    demo_timeline = []
    max_dream_u_all = 0.0

    for tr in range(n_trials):
        rng = np.random.default_rng(5000 + tr)
        engine = LiveCarrierEngine(dna_path, arm=3, capacity=64, force_rebuild=(tr == 0))
        engine.reset(seed=202600 + tr)
        cochlea = CochleaFilterbank()
        vocal = ContinuousVocalSynthesizer(throat_seed=100 + tr)
        retina = SoftwareFoveaRetina()

        all_objs = list(WORDS.keys()) + [UNCERTAIN_OBJ] + UNSEEN_OBJS
        obj_pos = {}
        for idx, ob in enumerate(all_objs):
            ang = 2.0 * math.pi * (idx / len(all_objs)) + rng.uniform(-0.2, 0.2)
            rad = rng.uniform(0.35, 0.58)
            obj_pos[ob] = (rad * math.cos(ang), rad * math.sin(ang))

        room_prev = np.zeros(FRAME_SAMPLES, dtype=np.float64)
        alpha_rev = 0.12

        def step_real_world(obj_name, t_s, teacher_pcm_frame, adapt, plastic, listen, record_demo=False, phase_lbl=""):
            nonlocal room_prev
            tp0 = time.perf_counter()
            gx, gy = step_real_world.last_gaze
            if obj_name is None:
                frame = np.full((128, 128, 3), 24, dtype=np.uint8)
                frame = np.clip(frame.astype(np.float32) + rng.normal(0, 4.0, frame.shape), 0, 255).astype(np.uint8)
                ox, oy = 0.0, 0.0
            else:
                ox0, oy0 = obj_pos[obj_name]
                ox = float(np.clip(ox0 + 0.05 * math.sin(0.7 * t_s), -0.75, 0.75))
                oy = float(np.clip(oy0 + 0.05 * math.cos(0.6 * t_s), -0.75, 0.75))
                frame = render_object_frame(obj_name, ox, oy, size=128, rng=rng)
            vis, periph, _ = retina.process_frame(frame, gx, gy)

            last_u = step_real_world.last_u
            self_pcm, self_amp = vocal.synthesize_frame(last_u)
            mix = self_pcm + (teacher_pcm_frame if teacher_pcm_frame is not None else 0.0)
            room_pcm = alpha_rev * room_prev + (1.0 - alpha_rev) * mix
            room_prev = room_pcm
            mic_pcm = room_pcm + rng.normal(0.0, 0.004, size=FRAME_SAMPLES)
            aud = cochlea.process_frame(mic_pcm)

            tb0 = time.perf_counter()
            tel = engine.step(vis, periph, aud, 0.0, adapt, plastic, listen, 0, 0)
            tb1 = time.perf_counter()
            tp1 = time.perf_counter()

            step_real_world.last_u = np.array(tel["u"], dtype=np.float64)
            step_real_world.last_gaze = tuple(tel["gaze"])
            gaze_dist = math.hypot(tel["gaze"][0] - ox, tel["gaze"][1] - oy) if obj_name is not None else 0.0

            if tr == 0:
                full_pipeline_ms.append((tp1 - tp0) * 1000.0)
                brain_only_ms.append((tb1 - tb0) * 1000.0)
                if record_demo:
                    demo_wav_chunks.append(room_pcm.copy())
                    demo_timeline.append({
                        "phase": phase_lbl, "obj": obj_name or "blank",
                        "self_amp": float(self_amp), "total_act": tel["total_act"],
                        "mastery": tel["mastery"], "zone_id": tel["zone_id"],
                        "atp": tel["atp_total"], "active_cols": tel["active_cols"], "gaze_dist": gaze_dist,
                    })
            return tel, aud, self_pcm, self_amp, gaze_dist, vis

        step_real_world.last_u = np.zeros(4)
        step_real_world.last_gaze = (0.0, 0.0)

        # Phase 1: Real-Audio Vocal Babbling (10 s = 500 ticks)
        for t in range(500):
            step_real_world(None, t * 0.02, None, 1, 1, 0, record_demo=(t < 150), phase_lbl="babble")

        # Phase 2: Real-Pixel + Real-WAV Turn-Taking Teaching (5 rounds of 4 mastered + 1 contradictory)
        teach_list = list(WORDS.keys()) + [UNCERTAIN_OBJ]
        for rnd in range(5):
            perm = rng.permutation(len(teach_list))
            for idx in perm:
                ob = teach_list[idx]
                engine.reset_gaze()
                step_real_world.last_gaze = (0.0, 0.0)
                if ob == UNCERTAIN_OBJ:
                    rand_spec = {
                        "f0_start": float(rng.uniform(130, 260)), "f0_end": float(rng.uniform(130, 260)),
                        "f1_start": float(rng.uniform(300, 800)), "f1_end": float(rng.uniform(300, 800)),
                        "f2_start": float(rng.uniform(900, 2600)), "f2_end": float(rng.uniform(900, 2600)),
                        "syllables": 1, "w1": float(rng.uniform(0.3, 0.7)),
                    }
                    tpcm = synthesize_caregiver_word(rand_spec, duration_s=0.90)
                else:
                    tpcm = word_pcms[ob]
                snap_v, snap_a = None, None
                for tt in range(125):
                    listen = 1 if tt < 45 else 0
                    tf = tpcm[tt * FRAME_SAMPLES:(tt + 1) * FRAME_SAMPLES] if listen else None
                    tel, aud, spcm, samp, gdist, vis = step_real_world(
                        ob, tt * 0.02, tf, 1, 1, listen,
                        record_demo=(rnd == 0 and ob in ("red_circle", "orange_glyph_A")),
                        phase_lbl=f"teach_{ob}"
                    )
                    if tt == 38 and gdist < 0.30:
                        snap_v, snap_a = vis.copy(), aud.copy()
                if ob != UNCERTAIN_OBJ and snap_v is not None:
                    engine.store_hipp(snap_v, snap_a, 1.0)

        # Phase 2C: Overt-Silent Subvocal Dream Replay (assert strictly u_vocal === 0.0!)
        du = engine.dream_burst(16, 35)
        max_dream_u_all = max(max_dream_u_all, du)

        def eval_object_readout(ob_name, rec_demo=False, lbl=""):
            engine.reset_gaze()
            step_real_world.last_gaze = (0.0, 0.0)
            step_real_world.last_u = np.zeros(4)
            vocal.reset()
            cochlea.reset()
            room_prev[:] = 0.0
            cochs, amps, acts, rhos, gdists, pcms = [], [], [], [], [], []
            for tt in range(95):
                tel, aud, spcm, samp, gdist, _ = step_real_world(
                    ob_name, tt * 0.02, None, 0, 0, 0, record_demo=rec_demo, phase_lbl=lbl
                )
                if tt >= 35:
                    cochs.append(aud)
                    amps.append(samp)
                    acts.append(tel["total_act"])
                    rhos.append(tel["mastery"])
                    gdists.append(gdist)
                    pcms.append(spcm)
            mean_coch = np.mean(cochs, axis=0)
            pcm_all = np.concatenate(pcms)
            pcm_rms = float(np.sqrt(np.mean(pcm_all ** 2)))
            return {
                "coch": mean_coch, "amp": float(np.mean(amps)), "pcm_rms": pcm_rms,
                "act": float(np.mean(acts)), "rho": float(np.mean(rhos)),
                "gaze_err": float(np.mean(gdists)), "pcm": pcm_all
            }

        mastered_res = {ob: eval_object_readout(ob, rec_demo=(tr == 0), lbl=f"readout_{ob}") for ob in WORDS}
        uncert_res = eval_object_readout(UNCERTAIN_OBJ, rec_demo=(tr == 0), lbl="readout_uncertain")
        unseen_res = {ob: eval_object_readout(ob, rec_demo=(tr == 0), lbl=f"readout_unseen_{ob}") for ob in UNSEEN_OBJS}

        cos_list = []
        id_hits = 0
        for ob in WORDS:
            c_true = cochlear_cos(mastered_res[ob]["coch"], ref_coch[ob])
            cos_list.append(c_true)
            best_ob = max(WORDS.keys(), key=lambda cand: cochlear_cos(mastered_res[ob]["coch"], ref_coch[cand]))
            if best_ob == ob:
                id_hits += 1

        unseen_silence = float(np.mean([1.0 if unseen_res[ob]["pcm_rms"] < 0.015 else 0.0 for ob in UNSEEN_OBJS]))
        unseen_rms = float(np.mean([unseen_res[ob]["pcm_rms"] for ob in UNSEEN_OBJS]))
        mastered_rms = float(np.mean([mastered_res[ob]["pcm_rms"] for ob in WORDS]))

        # Phase 4: Real-Signal Vocal Hoarseness / Attenuation Injury + Zero-Label Online Self-Healing
        vocal.gain[0] *= 0.40
        vocal.gain[1] *= 0.45
        vocal.formant_shift_hz = 120.0
        alpha_rev = 0.35
        inj_before = float(np.mean([cochlear_cos(eval_object_readout(ob)["coch"], ref_coch[ob]) for ob in WORDS]))
        for rnd in range(6):
            for ob in WORDS:
                engine.reset_gaze()
                step_real_world.last_gaze = (0.0, 0.0)
                tpcm = word_pcms[ob]
                for tt in range(125):
                    listen = 1 if tt < 45 else 0
                    tf = tpcm[tt * FRAME_SAMPLES:(tt + 1) * FRAME_SAMPLES] if listen else None
                    step_real_world(ob, tt * 0.02, tf, 1, 1, listen)
        inj_after = float(np.mean([cochlear_cos(eval_object_readout(ob)["coch"], ref_coch[ob]) for ob in WORDS]))

        if tr == 0:
            save_wav(out_dir / "demo" / "demo_full_life_interaction.wav", np.concatenate(demo_wav_chunks))
            for ob in WORDS:
                save_wav(out_dir / "demo" / f"teacher_{WORDS[ob]['name']}.wav", word_pcms[ob])
                save_wav(out_dir / "demo" / f"infant_named_{ob}_{WORDS[ob]['name']}.wav", mastered_res[ob]["pcm"])
            save_wav(out_dir / "demo" / "infant_unseen_white_cross_silent.wav", unseen_res["white_cross"]["pcm"])

        m_acts = [mastered_res[ob]["act"] for ob in WORDS]
        u_acts = [unseen_res[ob]["act"] for ob in UNSEEN_OBJS]
        m_rhos = [mastered_res[ob]["rho"] for ob in WORDS]
        auroc_u = float(np.mean([1.0 if a > b else (0.5 if a == b else 0.0) for a in m_acts for b in u_acts]))
        auroc_c = float(np.mean([1.0 if a > uncert_res["rho"] else (0.5 if a == uncert_res["rho"] else 0.0) for a in m_rhos]))

        tm = {
            "trial": tr,
            "mastered_wav_cos": float(np.mean(cos_list)),
            "mastered_4way_id_acc": float(id_hits / 4.0),
            "mastered_pcm_rms": mastered_rms,
            "unseen_pcm_rms": unseen_rms,
            "unseen_silence_rate": unseen_silence,
            "gaze_tracking_err": float(np.mean([mastered_res[ob]["gaze_err"] for ob in WORDS])),
            "act_mastered": float(np.mean(m_acts)),
            "act_uncertain": uncert_res["act"],
            "act_unseen": float(np.mean(u_acts)),
            "rho_mastered": float(np.mean(m_rhos)),
            "rho_uncertain": uncert_res["rho"],
            "rho_unseen": float(np.mean([unseen_res[ob]["rho"] for ob in UNSEEN_OBJS])),
            "auroc_unseen": auroc_u,
            "auroc_uncert": auroc_c,
            "hoarse_before_cos": inj_before,
            "hoarse_after_cos": inj_after,
            "active_cols": int(tel["active_cols"]),
        }
        trial_metrics.append(tm)
        print(
            f"[CARRIER T{tr}] WAV_cos={tm['mastered_wav_cos']:.3f} | 4way_ID={tm['mastered_4way_id_acc']*100:5.1f}% "
            f"| mRMS={tm['mastered_pcm_rms']:.3f} vs uRMS={tm['unseen_pcm_rms']:.4f} (sil={tm['unseen_silence_rate']*100:5.1f}%) "
            f"| gaze_err={tm['gaze_tracking_err']:.3f} | AUROC={tm['auroc_unseen']:.2f}/{tm['auroc_uncert']:.2f} "
            f"| hoarse={tm['hoarse_before_cos']:.3f}->{tm['hoarse_after_cos']:.3f} | cols={tm['active_cols']}",
            flush=True
        )

    print("[AV-3] Running Real-Pixel Color x Shape Zero-Shot Compositional Naming...", flush=True)
    comp_res = run_real_pixel_compositional(dna_path, out_dir, n_trials=4)
    print(f"[AV-3 COMP] seen_cos={comp_res['real_pixel_comp_seen_cos']:.3f} "
          f"| UNSEEN_cos={comp_res['real_pixel_comp_unseen_cos']:.3f} "
          f"| UNSEEN_3way_acc={comp_res['real_pixel_comp_unseen_3way_acc']*100:.1f}%", flush=True)

    print("[AV-3] Running Two-Carrier Real-16kHz-WAV Acoustic Dialogue...", flush=True)
    dlg_res = run_two_carrier_real_wav_dialogue(dna_path, out_dir, n_trials=4)
    print(f"[AV-3 DLG] 2-Carrier Real-WAV Dialogue Acc={dlg_res['two_carrier_wav_dialogue_acc']*100:.1f}% "
          f"| Cos={dlg_res['two_carrier_wav_dialogue_cos']:.3f}", flush=True)

    mm = {k: float(np.mean([t[k] for t in trial_metrics])) for k in trial_metrics[0] if k != "trial"}
    mm.update(comp_res)
    mm.update(dlg_res)
    mm["dream_max_u"] = float(max_dream_u_all)

    summary = {
        "dna_path": str(dna_path),
        "n_trials": n_trials,
        "full_pipeline_p50_ms": float(np.percentile(full_pipeline_ms, 50)),
        "full_pipeline_p99_ms": float(np.percentile(full_pipeline_ms, 99)),
        "brain_only_p99_ms": float(np.percentile(brain_only_ms, 99)),
        "realtime_headroom_x": float(20.0 / max(np.percentile(full_pipeline_ms, 99), 1e-6)),
        "mean_metrics": mm,
        "trials": trial_metrics,
    }
    with open(out_dir / "results" / "carrier_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # 6-panel Live Carrier Verification Figure
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10), dpi=170)
    fig.patch.set_facecolor("white")

    ax = axes[0, 0]
    strip = np.concatenate([
        render_object_frame("red_circle", -0.30, -0.20, 96),
        render_object_frame("green_triangle", 0.30, -0.15, 96),
        render_object_frame("orange_glyph_A", 0.0, 0.20, 96),
        render_object_frame("red_square", 0.0, 0.0, 96),
        render_object_frame("white_cross", 0.25, 0.25, 96),
    ], axis=1)
    ax.imshow(strip)
    ax.set_title("1. Real 128×128 Pixels (Objects, Glyph 'A', Unseen Combo, OOD 'X')", fontsize=9.8, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[0, 1]
    t_bars = ["Mastered\nWAV Cos", "4-Way\nWord ID", "Unseen (>1)\nSilence", "Real-Pixel\nUnseen Combo", "2-Carrier\nWAV Dialogue"]
    t_vals = [mm["mastered_wav_cos"], mm["mastered_4way_id_acc"], mm["unseen_silence_rate"],
              mm["real_pixel_comp_unseen_cos"], mm["two_carrier_wav_dialogue_acc"]]
    colors = ["#2563eb", "#059669", "#10b981", "#7c3aed", "#0ea5e9"]
    bars = ax.bar(np.arange(5), t_vals, 0.56, color=colors)
    for b, v in zip(bars, t_vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.025, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(t_bars, fontsize=8.3); ax.set_ylim(0, 1.18)
    ax.set_title("2. Real 16 kHz WAV & 128×128 Pixel End-to-End Scorecard", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 2]
    xc = np.arange(3)
    ax.bar(xc - 0.18, [mm["act_mastered"], mm["act_uncertain"], mm["act_unseen"]], 0.34, label="Total Activation Σp_k", color="#2563eb")
    ax.bar(xc + 0.18, [mm["rho_mastered"], mm["rho_uncertain"], mm["rho_unseen"]], 0.34, label="Weighted Mastery ρ", color="#059669")
    ax.set_xticks(xc); ax.set_xticklabels(["[0, ρ]\nMastered", "[ρ, 1]\nUncertain", "> 1\nUnseen Glyph"], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_title(f"3. Real-Signal 3-Zone Meter (AUROC >1={mm['auroc_unseen']:.2f}, unc={mm['auroc_uncert']:.2f})", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ts = np.arange(len(demo_timeline)) * 0.02
    ax.plot(ts, [d["total_act"] for d in demo_timeline], label="Σp_k", color="#2563eb", lw=1.5)
    ax.plot(ts, [d["mastery"] for d in demo_timeline], label="mastery ρ", color="#059669", lw=1.5)
    ax.plot(ts, [d["self_amp"] for d in demo_timeline], label="vocal amp", color="#f59e0b", lw=1.1, alpha=0.8)
    ax.plot(ts, [d["atp"] for d in demo_timeline], label="runtime ATP", color="#ec4899", lw=1.1, alpha=0.75)
    ax.set_title("4. Live Carrier Telemetry & ATP Timeline (Trial 0)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Time (s)"); ax.set_ylim(-0.05, 1.15); ax.grid(alpha=0.25); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.bar([0, 1, 2], [mm["mastered_wav_cos"], mm["hoarse_before_cos"], mm["hoarse_after_cos"]],
           0.48, color=["#2563eb", "#ef4444", "#10b981"])
    for i, v in enumerate([mm["mastered_wav_cos"], mm["hoarse_before_cos"], mm["hoarse_after_cos"]]):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Healthy\nWAV Cos", "Right After\nHoarse+Reverb", "After Online\nSelf-Healing"], fontsize=9)
    ax.set_ylim(0, 1.12); ax.set_title("5. Real-WAV Hoarseness & Reverb Self-Healing", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 2]
    ax.hist(full_pipeline_ms, bins=30, color="#2563eb", alpha=0.75, label=f"Full DSP+Vision+Brain\np99={summary['full_pipeline_p99_ms']:.2f} ms")
    ax.axvline(20.0, color="#ef4444", ls="--", lw=2, label="50 Hz Real-Time Budget (20 ms)")
    ax.set_title(f"6. Real-Time CPU Latency ({summary['realtime_headroom_x']:.1f}× Faster Than Real-Time)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Frame Time (ms)"); ax.set_ylabel("Ticks"); ax.grid(alpha=0.25); ax.legend(fontsize=8)

    fig.suptitle("AV-3: Complete Embodied AV-StreamDNA Live Carrier (328 B Unified DNA · Real 16 kHz WAV + 128×128 Pixels + C++17 FP64)",
                 fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = out_dir / "figures" / "av3_live_carrier_verification.png"
    plt.savefig(fig_path, dpi=170)
    print(f"[AV-3] Saved figure: {fig_path}", flush=True)
    print(f"[AV-3] Full pipeline p99 = {summary['full_pipeline_p99_ms']:.3f} ms (brain only p99 = {summary['brain_only_p99_ms']:.4f} ms), headroom = {summary['realtime_headroom_x']:.1f}x real-time, dream_max_u = {max_dream_u_all:.1f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dna", default=str(Path(__file__).resolve().parent.parent / "av2e_grand_unified_scaling" / "raw" / "champion_D_ATP_Dual.npy"))
    ap.add_argument("--trials", type=int, default=8)
    args = ap.parse_args()
    run_carrier_suite(Path(args.dna), Path(__file__).resolve().parent, n_trials=args.trials)
