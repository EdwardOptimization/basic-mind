"""
Real-time 16 kHz Continuous Cochlear DSP Front-End & Formant Vocal-Tract Synthesizer.
Zero ASR, zero text, zero tokenizer — pure continuous acoustic signal processing at 50 Hz (320 samples/tick).
"""
import math
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

SR = 16000
TICK_HZ = 50
FRAME_SAMPLES = SR // TICK_HZ  # 320 samples = 20 ms
B_AUD = 8

# 8 log-spaced cochlear frequency bands spanning human speech fundamentals + formants (160 Hz .. 3600 Hz)
BAND_EDGES = np.geomspace(160.0, 3600.0, B_AUD + 1)
BAND_CENTERS = np.sqrt(BAND_EDGES[:-1] * BAND_EDGES[1:])


class CochleaFilterbank:
    """Continuous 8-band real-time cochlear filterbank (stateful Butterworth SOS bandpass + envelope)."""
    def __init__(self, sr=SR):
        self.sr = sr
        self.sos_list = []
        self.zi_list = []
        for b in range(B_AUD):
            lo = max(40.0, BAND_EDGES[b] * 0.85)
            hi = min(sr * 0.45, BAND_EDGES[b + 1] * 1.15)
            sos = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
            self.sos_list.append(sos)
            self.zi_list.append(sosfilt_zi(sos) * 0.0)
        self.env = np.zeros(B_AUD, dtype=np.float64)

    def reset(self):
        for b in range(B_AUD):
            self.zi_list[b][:] = 0.0
        self.env[:] = 0.0

    def process_frame(self, pcm_frame: np.ndarray) -> np.ndarray:
        """Convert 320-sample (20 ms) float32/float64 PCM audio into 8 continuous cochlear band envelopes."""
        x = np.asarray(pcm_frame, dtype=np.float64)
        out = np.zeros(B_AUD, dtype=np.float64)
        for b in range(B_AUD):
            y, self.zi_list[b] = sosfilt(self.sos_list[b], x, zi=self.zi_list[b])
            rms = float(np.sqrt(np.mean(y * y) + 1e-12))
            # Smooth log-compressed hair-cell envelope in [0, ~1.5]
            val = math.log1p(12.0 * rms) / 2.2
            self.env[b] = 0.25 * self.env[b] + 0.75 * val
            out[b] = self.env[b]
        return out


class ContinuousVocalSynthesizer:
    """
    Phase-continuous 16 kHz real-time formant vocal-tract synthesizer driven directly by
    4 continuous muscle commands u[0..3] in [-1, 1].
    Strictly silent (exact 0.0 PCM) when muscle magnitude <= 0.06!
    """
    def __init__(self, sr=SR, throat_seed=42):
        self.sr = sr
        rng = np.random.default_rng(throat_seed)
        M = rng.normal(size=(4, 4))
        Q, R = np.linalg.qr(M)
        self.Q = Q * np.sign(np.where(np.diag(R) == 0, 1.0, np.diag(R)))
        self.gain = np.ones(4, dtype=np.float64)
        self.formant_shift_hz = 0.0
        self.m_pos = np.zeros(4, dtype=np.float64)
        self.phase_f0 = 0.0
        self.phase_f1 = 0.0
        self.phase_f2 = 0.0

    def reset(self):
        self.m_pos[:] = 0.0
        self.phase_f0 = self.phase_f1 = self.phase_f2 = 0.0

    def synthesize_frame(self, u_cmd: np.ndarray, n_samples: int = FRAME_SAMPLES) -> tuple:
        """Returns (pcm_float64[n_samples], amp_scalar)."""
        u = np.clip(np.asarray(u_cmd, dtype=np.float64), -1.0, 1.0)
        self.m_pos = 0.55 * self.m_pos + 0.45 * u
        y = self.Q @ (self.gain * self.m_pos)
        mag = float(np.linalg.norm(y))
        if mag <= 0.06:
            return np.zeros(n_samples, dtype=np.float64), 0.0
        amp = math.tanh(1.4 * (mag - 0.06))
        uh = y / (mag + 1e-6)
        # Map continuous vocal muscles to physical human vocal frequencies (Hz)
        f0 = float(np.clip(180.0 + 70.0 * uh[1], 110.0, 320.0))
        f1 = float(np.clip(480.0 + 260.0 * uh[0] + 90.0 * uh[1] + self.formant_shift_hz, 240.0, 950.0))
        f2 = float(np.clip(1750.0 + 650.0 * uh[2] + 220.0 * uh[3] + self.formant_shift_hz * 1.5, 950.0, 3000.0))
        w1 = 0.52 + 0.28 * uh[1]
        w2 = 1.0 - w1

        t_idx = np.arange(n_samples, dtype=np.float64) / self.sr
        ph0 = self.phase_f0 + 2.0 * math.pi * f0 * t_idx
        ph1 = self.phase_f1 + 2.0 * math.pi * f1 * t_idx
        ph2 = self.phase_f2 + 2.0 * math.pi * f2 * t_idx
        self.phase_f0 = float((ph0[-1] + 2.0 * math.pi * f0 / self.sr) % (2.0 * math.pi))
        self.phase_f1 = float((ph1[-1] + 2.0 * math.pi * f1 / self.sr) % (2.0 * math.pi))
        self.phase_f2 = float((ph2[-1] + 2.0 * math.pi * f2 / self.sr) % (2.0 * math.pi))

        # Glottal carrier modulated by dual vocal-tract formants (warm, natural audible vowel!)
        glottal = 0.65 + 0.35 * np.sin(ph0)
        pcm = 0.38 * amp * glottal * (
            0.22 * np.sin(ph0) + w1 * np.sin(ph1) + w2 * np.sin(ph2)
        )
        return pcm, amp


def synthesize_caregiver_word(word_spec: dict, duration_s: float = 0.90, sr: int = SR) -> np.ndarray:
    """Synthesize a real 16 kHz continuous human-like vowel/syllable glide (e.g. 'mama', 'papa', 'bibi', 'o-u')."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    frac = t / max(duration_s, 1e-6)
    f0 = word_spec["f0_start"] + (word_spec["f0_end"] - word_spec["f0_start"]) * frac
    f1 = word_spec["f1_start"] + (word_spec["f1_end"] - word_spec["f1_start"]) * frac
    f2 = word_spec["f2_start"] + (word_spec["f2_end"] - word_spec["f2_start"]) * frac
    # Smooth syllable amplitude envelope
    syll = word_spec.get("syllables", 1)
    env = np.sin(math.pi * frac) ** 0.4
    if syll == 2:
        env = env * (0.45 + 0.55 * (np.sin(2.0 * math.pi * frac) ** 2))
    ph0 = np.cumsum(2.0 * math.pi * f0 / sr)
    ph1 = np.cumsum(2.0 * math.pi * f1 / sr)
    ph2 = np.cumsum(2.0 * math.pi * f2 / sr)
    w1 = word_spec.get("w1", 0.55)
    pcm = 0.38 * env * (0.65 + 0.35 * np.sin(ph0)) * (
        0.22 * np.sin(ph0) + w1 * np.sin(ph1) + (1.0 - w1) * np.sin(ph2)
    )
    return pcm.astype(np.float64)
