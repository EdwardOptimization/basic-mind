#!/usr/bin/env python3
"""
AV-8 Real 16 kHz Live-Speech Transfer & Playable WAV Exporter!
Plugs the evolved C++17 FP64 StreamDNA champions (A, B, C, D) DIRECTLY into the real
16 kHz time-domain KlattVocalTract10 + 24-Band Butterworth Mel Cochlea (Cochlea24Mel).

Every baby starts at birth with 0 microcolumns and 0 synapses on a RANDOM 10x10 orthogonal throat:
  1. Babbles spontaneously for 10 seconds in real 16 kHz audio to self-organize its dorsal stream;
  2. Listens to REAL 16 kHz caregiver CV syllables ('ma', 'pa', 'sa', 'shi', 'di', 'gu') and learns online;
  3. Speaks REAL 16 kHz human syllables & 2-syllable words ('ma-ma', 'pa-pa', 'sa-sa', 'shi-shi', 'di-di', 'gu-gu')
     purely from VISUAL cues (ZERO audio prompt!), echoes UNSEEN CV ('mi', 'ba', 'su', 'ta') zero-shot,
     and stays honestly silent on unheard OOD visual cues!
"""
import ctypes, json, os, subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import av8_klatt_dsp as kd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"
DEMO = ROOT / "demo"
DEMO.mkdir(parents=True, exist_ok=True)

ARMS = [
    ("A_Static_NoDorsal",        0),
    ("B_Osc4_NoDorsal",          1),
    ("C_Static_Dorsal",          2),
    ("D_Full_AV8_HumanSyllable", 3),
]

CORE_SYLS = [("m", "a"), ("p", "a"), ("s", "a"), ("sh", "i"), ("d", "i"), ("g", "u")]
UNSEEN_SYLS = [("m", "i"), ("b", "a"), ("s", "u"), ("t", "a")]
SYL_NAMES = ["ma", "pa", "sa", "shi", "di", "gu", "mi", "ba", "su", "ta"]


def build_and_load_cpu():
    so_path = ROOT / "libav8_live_cpu.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_av8_cpu.cpp"), "-o", str(so_path)
    ], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.av8_live_create.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64]
    lib.av8_live_create.restype = ctypes.c_void_p
    lib.av8_live_destroy.argtypes = [ctypes.c_void_p]
    lib.av8_live_onset_reset.argtypes = [ctypes.c_void_p]
    lib.av8_live_update_dorsal.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ]
    lib.av8_live_tick.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.av8_live_active_cols.argtypes = [ctypes.c_void_p]
    lib.av8_live_active_cols.restype = ctypes.c_int
    return lib, so_path


def write_wav(path: Path, pcm: np.ndarray):
    x = np.clip(pcm, -1.0, 1.0)
    wavfile.write(str(path), kd.SR, (x * 32767.0).astype(np.int16))


def seq_cos(a: np.ndarray, b: np.ndarray, t0: int, t1: int) -> float:
    aa, bb = a[t0:t1], b[t0:t1]
    na, nb = np.linalg.norm(aa), np.linalg.norm(bb)
    if na < 1e-3 or nb < 1e-3:
        return 0.0
    return float(np.sum(aa * bb) / (na * nb))


def run_live_arm(lib, arm_name: str, arm_id: int, seed: int = 11101, export_demos: bool = False):
    dna = np.load(RAW / f"champion_{arm_name}.npy").astype(np.float32)
    h = lib.av8_live_create(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arm_id, ctypes.c_uint64(seed))

    rng = np.random.default_rng(seed)
    vis_cues = np.zeros((12, 8), dtype=np.float64)
    for c in range(12):
        b1 = c % 8
        b2 = (c * 3 + 2) % 8
        if b2 == b1:
            b2 = (b1 + 1) % 8
        vis_cues[c, b1] = 0.85 + 0.15 * rng.uniform()
        vis_cues[c, b2] = (0.60 if c < 6 else -0.75) + 0.10 * rng.uniform()
        if c >= 10:
            vis_cues[c, :] = 0.0
            vis_cues[c, (c - 10) * 4 + 0] = -0.95
            vis_cues[c, (c - 10) * 4 + 3] = -0.95

    # Real 16 kHz Caregiver reference recordings (ALL 10 syllables!)
    caregiver_tract = kd.KlattVocalTract10(identity_throat=True, throat_seed=seed)
    caregiver_coch = kd.Cochlea24Mel()
    ref_specs = []
    ref_pcms = []
    for c_str, v_str in CORE_SYLS + UNSEEN_SYLS:
        traj = kd.make_cv_trajectory(c_str, v_str, n_ticks=24)
        caregiver_tract.reset(); caregiver_coch.reset()
        sp_list, pcm_list = [], []
        for t in range(24):
            pcm, _ = caregiver_tract.synthesize_frame(traj[t])
            sp = caregiver_coch.process_frame(pcm)
            sp_list.append(sp); pcm_list.append(pcm)
        ref_specs.append(np.array(sp_list, dtype=np.float64))
        ref_pcms.append(np.concatenate(pcm_list))

    # Baby's OWN real 16 kHz Klatt vocal tract with a RANDOM 10x10 orthogonal throat!
    baby_tract = kd.KlattVocalTract10(throat_seed=seed + 777, identity_throat=False)
    baby_coch = kd.Cochlea24Mel()

    # 1. Spontaneous 10s real-16kHz self-babbling (500 frames)
    u_bab = np.zeros(10, dtype=np.float64)
    t_bab = np.zeros(10, dtype=np.float64)
    prev_aud = np.zeros(24, dtype=np.float64)
    baby_tract.reset(); baby_coch.reset()
    for t in range(500):
        if t % 6 == 0:
            t_bab = np.clip(0.75 * rng.normal(size=10), -1.0, 1.0)
        u_bab = 0.55 * u_bab + 0.45 * t_bab
        pcm, amp = baby_tract.synthesize_frame(u_bab)
        aud = baby_coch.process_frame(pcm)
        lib.av8_live_update_dorsal(
            h,
            aud.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            prev_aud.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            baby_tract.m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(amp),
        )
        prev_aud = aud.copy()

    # 2. Live online caregiver imitation in REAL 16 kHz audio (12 epochs x 6 core syllables)
    zero_aud = np.zeros(24, dtype=np.float64)
    zero_vis = np.zeros(8, dtype=np.float64)
    u_out = np.zeros(10, dtype=np.float64)
    prog_clips = []

    def speak_visual_word(syl_idx: int, reps: int = 2) -> tuple:
        baby_tract.reset(); baby_coch.reset()
        pcms_w, sp_first = [], []
        for rep in range(reps):
            lib.av8_live_onset_reset(h)
            aud_now = np.zeros(24, dtype=np.float64)
            for t in range(24):
                lib.av8_live_tick(
                    h,
                    vis_cues[syl_idx].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    aud_now.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    zero_aud.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1, 0, 0, 1 if t < 9 else 0,
                    baby_tract.m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                pcm, _ = baby_tract.synthesize_frame(u_out)
                aud_now = baby_coch.process_frame(pcm)
                pcms_w.append(pcm)
                if rep == 0:
                    sp_first.append(aud_now.copy())
            if rep + 1 < reps:
                for _ in range(3):
                    pcm, _ = baby_tract.synthesize_frame(np.zeros(10))
                    _ = baby_coch.process_frame(pcm)
                    pcms_w.append(pcm)
        return np.concatenate(pcms_w), np.array(sp_first, dtype=np.float64)

    for ep in range(12):
        for s in range(6):
            idx = (s + ep) % 6
            baby_tract.reset(); baby_coch.reset()
            lib.av8_live_onset_reset(h)
            aud_now = np.zeros(24, dtype=np.float64)
            for t in range(24):
                echo_t = np.ascontiguousarray(ref_specs[idx][t], dtype=np.float64)
                lib.av8_live_tick(
                    h,
                    vis_cues[idx].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    aud_now.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    echo_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1, 1, 1, 1 if t < 9 else 0,
                    baby_tract.m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                pcm, _ = baby_tract.synthesize_frame(u_out)
                aud_now = baby_coch.process_frame(pcm)
        if export_demos and ep in (0, 3, 11):
            p_ma, _ = speak_visual_word(0, reps=2)
            prog_clips.append(p_ma)

    # 3. Blind Real-16kHz Evaluation (ZERO learning!)
    spoken_specs = []
    spoken_word_pcms = {}
    tot_list, on_list, vw_list = [], [], []
    per_syl = {}
    for s in range(6):
        pcm_w, sp1 = speak_visual_word(s, reps=2)
        spoken_specs.append(sp1)
        spoken_word_pcms[SYL_NAMES[s]] = pcm_w
        ct = seq_cos(sp1, ref_specs[s], 0, 22)
        co = seq_cos(sp1, ref_specs[s], 0, 9)
        cv = seq_cos(sp1, ref_specs[s], 10, 22)
        tot_list.append(ct); on_list.append(co); vw_list.append(cv)
        per_syl[SYL_NAMES[s]] = {"total_cos": ct, "onset_cos": co, "vowel_cos": cv}
        if export_demos:
            write_wav(DEMO / f"baby_D_{SYL_NAMES[s]}{SYL_NAMES[s]}.wav", pcm_w)

    # 6-way real-16kHz ID accuracy
    id_f, id_o = 0, 0
    for s in range(6):
        bf = max(range(6), key=lambda c: seq_cos(spoken_specs[s], ref_specs[c], 0, 22))
        bo = max(range(6), key=lambda c: seq_cos(spoken_specs[s], ref_specs[c], 0, 9))
        if bf == s: id_f += 1
        if bo == s: id_o += 1

    # Zero-Shot Unseen CV Echo (mi, ba, su, ta) in REAL 16 kHz audio!
    unseen_tot, unseen_on = [], []
    unseen_pcms = []
    gap = np.zeros(int(0.25 * kd.SR), dtype=np.float64)
    for s in range(6, 10):
        baby_tract.reset(); baby_coch.reset()
        lib.av8_live_onset_reset(h)
        aud_now = np.zeros(24, dtype=np.float64)
        sp_u, pcm_u = [], []
        for t in range(24):
            echo_t = np.ascontiguousarray(ref_specs[s][t], dtype=np.float64)
            lib.av8_live_tick(
                h,
                zero_vis.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                aud_now.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                echo_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                0, 1, 0, 1 if t < 9 else 0,
                baby_tract.m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            pcm, _ = baby_tract.synthesize_frame(u_out)
            aud_now = baby_coch.process_frame(pcm)
            sp_u.append(aud_now.copy()); pcm_u.append(pcm)
        sp_u = np.array(sp_u)
        ct = seq_cos(sp_u, ref_specs[s], 0, 22)
        co = seq_cos(sp_u, ref_specs[s], 0, 9)
        unseen_tot.append(ct); unseen_on.append(co)
        per_syl[f"unseen_{SYL_NAMES[s]}"] = {"total_cos": ct, "onset_cos": co}
        unseen_pcms.extend([ref_pcms[s], np.zeros(int(0.12 * kd.SR)), np.concatenate(pcm_u), gap])

    # OOD Unheard Visual Cue Honest Silence in REAL 16 kHz audio!
    ood_max_amp = 0.0
    ood_pcms = []
    for c in (10, 11):
        baby_tract.reset(); baby_coch.reset()
        lib.av8_live_onset_reset(h)
        aud_now = np.zeros(24, dtype=np.float64)
        for t in range(24):
            lib.av8_live_tick(
                h,
                vis_cues[c].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                aud_now.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                zero_aud.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1, 0, 0, 1 if t < 9 else 0,
                baby_tract.m_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            pcm, amp = baby_tract.synthesize_frame(u_out)
            aud_now = baby_coch.process_frame(pcm)
            ood_max_amp = max(ood_max_amp, amp)
            ood_pcms.append(pcm)

    if export_demos:
        # Export caregiver + epoch 1 + epoch 4 + epoch 12 learning progression of "ma-ma"
        caregiver_mama = np.concatenate([ref_pcms[0], np.zeros(int(0.06 * kd.SR)), ref_pcms[0]])
        write_wav(DEMO / "caregiver_ref_mama.wav", caregiver_mama)
        write_wav(DEMO / "baby_D_learning_progression_mama.wav",
                  np.concatenate([caregiver_mama, gap, prog_clips[0], gap, prog_clips[1], gap, prog_clips[2]]))
        write_wav(DEMO / "baby_D_unseen_cv_echo_mi_ba_su_ta.wav", np.concatenate(unseen_pcms))
        write_wav(DEMO / "baby_D_ood_silence.wav", np.concatenate(ood_pcms))

    active_cols = lib.av8_live_active_cols(h)
    lib.av8_live_destroy(h)
    metrics = {
        "vis_total_cos": float(np.mean(tot_list)),
        "vis_onset_cos": float(np.mean(on_list)),
        "vis_vowel_cos": float(np.mean(vw_list)),
        "vis_id_acc": id_f / 6.0,
        "onset_id_acc": id_o / 6.0,
        "unseen_echo_cos": float(np.mean(unseen_tot)),
        "unseen_onset_cos": float(np.mean(unseen_on)),
        "ood_max_amp": float(ood_max_amp),
        "active_cols": int(active_cols),
        "per_syllable": per_syl,
    }
    return metrics, spoken_word_pcms, ref_pcms


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    lib, so_path = build_and_load_cpu()
    all_metrics = {}
    arm_pcms = {}
    ref_pcms = None
    for arm_name, arm_id in ARMS:
        m, sp_pcms, r_pcms = run_live_arm(lib, arm_name, arm_id, seed=11101,
                                          export_demos=(arm_id == 3))
        all_metrics[arm_name] = m
        arm_pcms[arm_name] = sp_pcms
        ref_pcms = r_pcms
        print(f"[REAL-16kHz] {arm_name:24s} | vis(tot={m['vis_total_cos']:.3f},on={m['vis_onset_cos']:.3f},"
              f"vw={m['vis_vowel_cos']:.3f}) | ID=(full:{m['vis_id_acc']*100:.0f}%,on:{m['onset_id_acc']*100:.0f}%) "
              f"| unseen={m['unseen_echo_cos']:.3f} | ood_amp={m['ood_max_amp']:.4f}")

    # Export side-by-side comparison WAV for "ma-ma", "pa-pa", "sa-sa": Caregiver -> A -> C -> D!
    gap_s = np.zeros(int(0.22 * kd.SR), dtype=np.float64)
    gap_l = np.zeros(int(0.55 * kd.SR), dtype=np.float64)
    comp = []
    for idx, sname in [(0, "ma"), (1, "pa"), (2, "sa")]:
        cg_w = np.concatenate([ref_pcms[idx], np.zeros(int(0.06 * kd.SR)), ref_pcms[idx]])
        comp.extend([
            cg_w, gap_s,
            arm_pcms["A_Static_NoDorsal"][sname], gap_s,
            arm_pcms["C_Static_Dorsal"][sname], gap_s,
            arm_pcms["D_Full_AV8_HumanSyllable"][sname], gap_l,
        ])
    write_wav(DEMO / "compare_caregiver_vs_A_C_D_mama_papa_sasa.wav", np.concatenate(comp))
    so_path.unlink(missing_ok=True)

    with open(RES / "real_16khz_speech_metrics.json", "w") as f:
        json.dump({"seed": 11101, "sr": kd.SR, "arms": all_metrics}, f, indent=2)
    print(f"[REAL-16kHz] Exported playable WAV demos to {DEMO}/ and metrics to {RES / 'real_16khz_speech_metrics.json'}")


if __name__ == "__main__":
    main()
