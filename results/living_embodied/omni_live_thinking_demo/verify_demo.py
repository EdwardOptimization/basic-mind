#!/usr/bin/env python3
"""Automated End-to-End Verification & 16 kHz WAV Demo Generator for Omni-Live.
Exercises ALL 5 interactive storyboard stages on the real 536 B C++17 FP64 OmniField9 engine!"""
import ctypes, json, subprocess, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DNA_PATH = ROOT.parent / "omni9_inner_critic_growth" / "raw" / "champion_C_Omni9_InnerCritic_Growth.npy"
WAV_DIR = ROOT / "demo_wavs"
WAV_DIR.mkdir(exist_ok=True)
SYLS = ["ma", "pa", "sa", "shi", "di", "gu", "mi", "ba", "su", "ta"]


def save_wav(lib, path: Path):
    arr = np.zeros(16000, dtype=np.int16)
    n = lib.ol_get_wav(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), len(arr))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(arr[:n].tobytes())
    return n


def main():
    so_path = ROOT / "libomni_live_verify.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "omni_live_engine.cpp"), "-o", str(so_path),
    ], check=True)
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.ol_init.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_uint64]
        lib.ol_childhood.argtypes = [ctypes.c_int]
        lib.ol_social.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.ol_midlife_obj6.argtypes = [ctypes.c_int]
        lib.ol_interact.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int]
        lib.ol_get_wav.argtypes = [ctypes.POINTER(ctypes.c_int16), ctypes.c_int]
        lib.ol_get_wav.restype = ctypes.c_int
        lib.ol_get_state_json.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.ol_get_state_json.restype = ctypes.c_int

        dna = np.ascontiguousarray(np.load(DNA_PATH), dtype=np.float32)
        jbuf = ctypes.create_string_buffer(262144)
        def state():
            n = lib.ol_get_state_json(jbuf, len(jbuf))
            return json.loads(jbuf.raw[:n].decode("utf-8"))

        # Stage 1: Birth (0 columns!)
        lib.ol_init(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_uint64(14904))
        st0 = state()
        assert st0["counts"]["l3"] == 0 and st0["counts"]["slow"] == 0
        print(f"[LIVE-1 BIRTH] L3 cols = {st0['counts']['l3']} (0-column birth verified!)")

        # Stage 2: Babble + Childhood
        lib.ol_babble()
        lib.ol_childhood(10)
        st1 = state()
        pre_cols = st1["counts"]["l3"]
        assert pre_cols >= 8
        print(f"[LIVE-2 CHILDHOOD] V1={st1['counts']['v1']} A1={st1['counts']['a1']} L3={pre_cols} cols grown & myelinated!")

        # Stage 3: Sparse Social Reasoning School (2.0s silence, secret rule /ma/->pa(1), /su/->di(4))
        lib.ol_social(30, 1, 4)
        st2 = state()
        assert st2["counts"]["slow"] >= 2
        print(f"[LIVE-3 SOCIAL] Slow WM cols = {st2['counts']['slow']}, secret rule: /ma/->pa(1), /su/->di(4)")

        # Check Obj 6 is 100% OOD SILENT BEFORE mid-life growth!
        lib.ol_interact(-1, 0, 6, 15.5, 15.5, 0)
        st_pre6 = state()
        assert st_pre6["last"]["spoken"] == -1 and st_pre6["last"]["max_amp"] < 0.05
        print(f"[LIVE-4A PRE-GROWTH OBJ 6] OOD SILENT verified (amp={st_pre6['last']['max_amp']:.4f}, max_L3={st_pre6['last']['max_l3_act']:.3f})")

        # Watch live closed-loop silent thinking on Obj 1 ("pa") under UNSEEN 3.5s silence for /su/ -> "di" (2 hops)!
        lib.ol_interact(8, 137, 1, 15.5, 15.5, 0)
        st_th = state()
        assert st_th["last"]["think_max_u"] == 0.0
        assert st_th["last"]["spoken"] == 4, f"Expected /di/(4), got {st_th['last']['spoken']}"
        assert len(st_th["thoughts"]) - 1 == 2, f"Expected 2 silent hops, got {len(st_th['thoughts'])-1}"
        n_smp = save_wav(lib, WAV_DIR / "01_ring_35s_silent_think.wav")
        print(f"[LIVE-4B 3.5s SILENT THINK Obj 1('pa') under /su/->'di'] spoken=/{SYLS[st_th['last']['spoken']]}/ "
              f"cos={st_th['last']['cos']:.3f} hops={len(st_th['thoughts'])-1} think_max_u={st_th['last']['think_max_u']:.1e} "
              f"step_ms={st_th['last']['step_ms']:.4f}ms wav_samples={n_smp}")
        for th in st_th["thoughts"]:
            print(f"    Hop {th['hop']}: imagined=/{SYLS[th['syl']] if th['syl']>=0 else '?'}/ "
                  f"Critic={th['eval']:+.3f} p_loop={th['p_loop']:.2f} {'ACCEPT' if th['accepted'] else 'REJECT'} max_u={th['max_u']:.1e}")

        # Stage 5: LIVE Mid-Life Cortical Growth of brand-new Obj 6 ("mi" -> "pa")!
        lib.ol_midlife_obj6(8)
        st_post6 = state()
        grown = st_post6["counts"]["l3"] - pre_cols
        assert grown >= 1
        print(f"[LIVE-5A MID-LIFE GROWTH] Sprouted +{grown} brand-new L3 cortical columns ({pre_cols} -> {st_post6['counts']['l3']})!")

        # Casual naming of newly grown Obj 6 ("mi") in shifted 2D
        lib.ol_interact(-1, 0, 6, 15.5, 15.5, 0)
        st_o6d = state()
        assert st_o6d["last"]["spoken"] == 6, f"Expected /mi/(6), got {st_o6d['last']['spoken']}"
        save_wav(lib, WAV_DIR / "02_midlife_obj6_direct_mi.wav")
        print(f"[LIVE-5B NEW OBJ 6 DIRECT] spoken=/{SYLS[st_o6d['last']['spoken']]}/ cos={st_o6d['last']['cos']:.3f}")

        # ZERO-SHOT Silent Thinking through brand-new Obj 6 under /ma/ -> "pa" (3.5s silence, ZERO social training on Obj 6!)
        lib.ol_interact(0, 137, 6, 15.5, 15.5, 0)
        st_o6th = state()
        assert st_o6th["last"]["think_max_u"] == 0.0
        assert st_o6th["last"]["spoken"] == 1, f"Expected /pa/(1), got {st_o6th['last']['spoken']}"
        assert len(st_o6th["thoughts"]) - 1 == 1, f"Expected 1 silent hop (mi->pa), got {len(st_o6th['thoughts'])-1}"
        save_wav(lib, WAV_DIR / "03_midlife_obj6_zeroshot_think_35s.wav")
        print(f"[LIVE-5C NEW OBJ 6 ZERO-SHOT THINK (3.5s!)] spoken=/{SYLS[st_o6th['last']['spoken']]}/ "
              f"cos={st_o6th['last']['cos']:.3f} hops={len(st_o6th['thoughts'])-1} think_max_u={st_o6th['last']['think_max_u']:.1e}")
        for th in st_o6th["thoughts"]:
            print(f"    Hop {th['hop']}: imagined=/{SYLS[th['syl']] if th['syl']>=0 else '?'}/ "
                  f"Critic={th['eval']:+.3f} p_loop={th['p_loop']:.2f} {'ACCEPT' if th['accepted'] else 'REJECT'} max_u={th['max_u']:.1e}")

        # Untaught Obj 7 stays 100% OOD silent!
        lib.ol_interact(-1, 0, 7, 15.5, 15.5, 0)
        st_ood = state()
        assert st_ood["last"]["spoken"] == -1 and st_ood["last"]["max_amp"] < 0.05
        print(f"[LIVE-6 UNTAUGHT OBJ 7 OOD] Honest OOD silence verified (amp={st_ood['last']['max_amp']:.4f}, max_L3={st_ood['last']['max_l3_act']:.3f})")

        with open(ROOT / "demo_trace.json", "w") as f:
            json.dump({
                "pre_growth_cols": pre_cols, "post_growth_cols": st_post6["counts"]["l3"], "cols_grown": grown,
                "step_ms": st_th["last"]["step_ms"],
                "ring_35s_thoughts": st_th["thoughts"],
                "obj6_zeroshot_35s_thoughts": st_o6th["thoughts"],
                "obj6_direct_spoken": SYLS[st_o6d["last"]["spoken"]] if st_o6d["last"]["spoken"] >= 0 else "SILENT",
                "obj6_zeroshot_spoken": SYLS[st_o6th["last"]["spoken"]] if st_o6th["last"]["spoken"] >= 0 else "SILENT",
                "obj7_ood_amp": st_ood["last"]["max_amp"],
            }, f, indent=2)
        print("[VERIFY-DEMO] ALL OMNI-LIVE END-TO-END CHECKS PASSED (EXIT 0)!")
    finally:
        if so_path.exists():
            so_path.unlink()


if __name__ == "__main__":
    main()
