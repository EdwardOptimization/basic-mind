#!/usr/bin/env python3
"""Omni-Live Real-Time Interactive Thinking Brain & Live Cortex Microscope Server.
Zero external web dependencies (pure Python stdlib + native C++17 FP64 OmniField9 536 B engine!)."""
import ctypes, io, json, os, subprocess, sys, wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DNA_PATH = ROOT.parent / "omni9_inner_critic_growth" / "raw" / "champion_C_Omni9_InnerCritic_Growth.npy"
SO_PATH = ROOT / "libomni_live.so"


def load_engine():
    if not SO_PATH.exists() or SO_PATH.stat().st_mtime < (ROOT / "omni_live_engine.cpp").stat().st_mtime:
        subprocess.run([
            "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
            str(ROOT / "omni_live_engine.cpp"), "-o", str(SO_PATH),
        ], check=True)
    lib = ctypes.CDLL(str(SO_PATH))
    lib.ol_init.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_uint64]
    lib.ol_childhood.argtypes = [ctypes.c_int]
    lib.ol_social.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.ol_midlife_obj6.argtypes = [ctypes.c_int]
    lib.ol_interact.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int]
    lib.ol_feedback.argtypes = [ctypes.c_double]
    lib.ol_get_wav.argtypes = [ctypes.POINTER(ctypes.c_int16), ctypes.c_int]
    lib.ol_get_wav.restype = ctypes.c_int
    lib.ol_get_state_json.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ol_get_state_json.restype = ctypes.c_int
    return lib


LIB = load_engine()
DNA = np.ascontiguousarray(np.load(DNA_PATH), dtype=np.float32)
JSON_BUF = ctypes.create_string_buffer(262144)


def get_state_bytes() -> bytes:
    n = LIB.ol_get_state_json(JSON_BUF, len(JSON_BUF))
    return JSON_BUF.raw[:n]


def get_wav_bytes() -> bytes:
    arr = np.zeros(16000, dtype=np.int16)
    n = LIB.ol_get_wav(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), len(arr))
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(arr[:n].tobytes())
    return bio.getvalue()


LIB.ol_init(DNA.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_uint64(14904))


class OmniLiveHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", (ROOT / "index.html").read_bytes())
        elif self.path == "/api/state":
            self._send(200, "application/json", get_state_bytes())
        elif self.path.startswith("/api/wav"):
            self._send(200, "audio/wav", get_wav_bytes())
        else:
            self._send(404, "text/plain", b"Not Found")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
        if self.path == "/api/birth":
            seed = int(body.get("seed", 14904))
            LIB.ol_init(DNA.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_uint64(seed))
        elif self.path == "/api/babble":
            LIB.ol_babble()
        elif self.path == "/api/childhood":
            LIB.ol_childhood(int(body.get("epochs", 10)))
        elif self.path == "/api/social":
            LIB.ol_social(int(body.get("trials", 30)), int(body.get("t0", -1)), int(body.get("t1", -1)))
        elif self.path == "/api/midlife":
            LIB.ol_midlife_obj6(int(body.get("epochs", 8)))
        elif self.path == "/api/interact":
            LIB.ol_interact(
                int(body.get("ctx_syl", -1)),
                int(body.get("sil_ticks", 62)),
                int(body.get("obj_id", 1)),
                float(body.get("cx", 15.0)),
                float(body.get("cy", 15.0)),
                int(body.get("plastic_slow", 0)),
            )
        elif self.path == "/api/feedback":
            LIB.ol_feedback(float(body.get("r", 1.0)))
        else:
            self._send(404, "application/json", b'{"error":"unknown"}')
            return
        self._send(200, "application/json", get_state_bytes())


def main():
    port = int(os.environ.get("OMNI_LIVE_PORT", "8765"))
    srv = HTTPServer(("0.0.0.0", port), OmniLiveHandler)
    print(f"[Omni-Live] 536 B C++17 FP64 Thinking Brain Server listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
