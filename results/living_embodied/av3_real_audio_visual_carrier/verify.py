#!/usr/bin/env python3
"""Independent Verification Suite for AV-3 Live Embodied AV-StreamDNA Carrier (CPU-only)."""
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from carrier_web_server import LiveCarrierEngine, HTML_PAGE
from av_dsp import SR, FRAME_SAMPLES, CochleaFilterbank, ContinuousVocalSynthesizer
from av_vision import SoftwareFoveaRetina, render_object_frame


def main():
    dna_path = ROOT.parent / "av2e_grand_unified_scaling" / "raw" / "champion_D_ATP_Dual.npy"
    assert dna_path.exists(), f"Missing unified champion DNA: {dna_path}"

    # 1. Fresh C++17 FP64 compile + determinism check
    eng1 = LiveCarrierEngine(dna_path, arm=3, capacity=64, force_rebuild=True)
    eng2 = LiveCarrierEngine(dna_path, arm=3, capacity=64, force_rebuild=False)
    eng1.reset(seed=9999)
    eng2.reset(seed=9999)
    rng = np.random.default_rng(42)
    max_diff = 0.0
    for t in range(60):
        vis = rng.normal(0, 0.5, 8)
        per = rng.normal(0, 0.3, 2)
        aud = np.abs(rng.normal(0, 0.3, 8))
        r1 = eng1.step(vis, per, aud, 0.0, 1, 1, int(t < 20), 0, 0)
        r2 = eng2.step(vis, per, aud, 0.0, 1, 1, int(t < 20), 0, 0)
        for a, b in zip(r1["u"], r2["u"]):
            max_diff = max(max_diff, abs(a - b))
    assert max_diff == 0.0, f"Non-deterministic carrier engine: {max_diff}"
    print(f"[AV-3 VERIFY] Native C++17 FP64 carrier bit-exact determinism (diff={max_diff:.1e}) PASS")

    # 2. Overt-silent Dream check (strict max_u == 0.0)
    eng1.store_hipp(np.ones(8) * 0.4, np.ones(8) * 0.3, 1.0)
    du = eng1.dream_burst(16, 35)
    assert du == 0.0, f"Dream overt silence violated: {du}"
    print(f"[AV-3 VERIFY] Overt-silent Subvocal Dream strict silence (max_u={du:.1f}) PASS")

    # 3. Real-pixel + real-16kHz-WAV pipeline timing check
    coch = CochleaFilterbank()
    voc = ContinuousVocalSynthesizer(throat_seed=77)
    ret = SoftwareFoveaRetina()
    lats = []
    u_prev = np.zeros(4)
    gx, gy = 0.0, 0.0
    for t in range(120):
        t0 = time.perf_counter()
        fr = render_object_frame("red_circle", 0.2, -0.2, 128)
        vis, per, _ = ret.process_frame(fr, gx, gy)
        pcm, _ = voc.synthesize_frame(u_prev)
        aud = coch.process_frame(pcm)
        tel = eng1.step(vis, per, aud, 0.0, 1, 1, 0, 0, 0)
        u_prev = np.array(tel["u"])
        gx, gy = tel["gaze"]
        lats.append((time.perf_counter() - t0) * 1000.0)
    p99 = float(np.percentile(lats, 99))
    assert p99 < 10.0, f"Pipeline too slow for 50Hz real-time: p99={p99:.2f}ms"
    print(f"[AV-3 VERIFY] Real-pixel + Real-16kHz-WAV 50 Hz pipeline p99={p99:.3f} ms (<20 ms budget) PASS")

    # 4. Live HTTP Web Carrier loopback smoke test (/, /tick, /dream, /reset)
    port = 18765
    srv = subprocess.Popen(
        [sys.executable, str(ROOT / "carrier_web_server.py"),
         "--host", "127.0.0.1", "--port", str(port), "--dna", str(dna_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        for _ in range(30):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1.0) as resp:
                    html = resp.read().decode("utf-8")
                    assert "AV-StreamDNA" in html and resp.status == 200
                break
            except Exception:
                time.sleep(0.15)
        else:
            raise RuntimeError("Web server failed to start on loopback")

        for ep, body in [
            ("/tick", {"vis": [0.1]*8, "periph": [0.2, -0.1], "aud": [0.05]*8, "social": 0.0, "adapt": 1, "plastic": 1, "listen": 0}),
            ("/dream", {}),
            ("/reset", {}),
        ]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{ep}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                assert resp.status == 200
                js = json.loads(resp.read().decode("utf-8"))
                if ep == "/tick":
                    assert "u" in js and "gaze" in js and "atp_total" in js and "zone_id" in js
        print("[AV-3 VERIFY] Live HTTP Web Carrier (/, /tick, /dream, /reset) loopback PASS")
    finally:
        srv.terminate()
        srv.wait(timeout=5)

    # 5. Check benchmark outputs & playable WAV files exist
    summ_p = ROOT / "results" / "carrier_summary.json"
    assert summ_p.exists(), "Missing results/carrier_summary.json"
    summ = json.loads(summ_p.read_text())
    assert summ["mean_metrics"]["dream_max_u"] == 0.0
    for wav_name in [
        "demo_full_life_interaction.wav",
        "demo_two_carrier_dialogue.wav",
        "infant_unseen_white_cross_silent.wav",
    ]:
        wp = ROOT / "demo" / wav_name
        assert wp.exists() and wp.stat().st_size > 1000, f"Missing WAV demo: {wp}"
    print("[AV-3 VERIFY] Benchmark summary & playable 16 kHz WAV demos PASS")
    print("[AV-3 VERIFY] ALL CHECKS PASSED (EXIT 0)")


if __name__ == "__main__":
    main()
