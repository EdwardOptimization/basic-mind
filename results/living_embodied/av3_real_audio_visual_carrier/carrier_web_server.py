#!/usr/bin/env python3
"""
AV-StreamDNA Live Embodied Carrier Web Server (Webcam + Microphone + Speaker).
Zero external web frameworks, zero tokenizer, zero text, zero local GPU required!
Runs the compiled C++17 FP64 libstreamdna_av_carrier.so (< 0.05 ms/tick, cap=64/128) at real-time 50 Hz,
driven by the Unified Grand-Champion 328 B AV-StreamDNA (Dual-Pathway Compositional Cortex + ATP + Myelin + Dream + Gaze + Social Smile).

Usage:
    python3 carrier_web_server.py --port 8765
Then open http://localhost:8765 in Chrome/Edge/Safari (supports SSH port forwarding).
"""
import argparse
import ctypes
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np

K_MAX = 128
N_VOC = 4
B_AUD = 8
B_VIS = 8


class CarrierTelemetry(ctypes.Structure):
    _fields_ = [
        ("out_u", ctypes.c_double * N_VOC),
        ("gaze_x", ctypes.c_double),
        ("gaze_y", ctypes.c_double),
        ("total_act", ctypes.c_double),
        ("weighted_mastery", ctypes.c_double),
        ("g_fam", ctypes.c_double),
        ("err_aud", ctypes.c_double),
        ("atp_total", ctypes.c_double),
        ("atp_remodel", ctypes.c_double),
        ("active_cols", ctypes.c_int),
        ("zone_id", ctypes.c_int),
        ("p_col", ctypes.c_double * K_MAX),
        ("rho_col", ctypes.c_double * K_MAX),
        ("myelin_col", ctypes.c_double * K_MAX),
        ("beta_col", ctypes.c_double * K_MAX),
    ]


class LiveCarrierEngine:
    def __init__(self, dna_path: Path, arm: int = 3, capacity: int = 64, force_rebuild: bool = False):
        wd = Path(__file__).resolve().parent
        so = wd / "libstreamdna_av_carrier.so"
        src = wd / "carrier_engine.cpp"
        if force_rebuild or (not so.exists()) or (src.stat().st_mtime > so.stat().st_mtime):
            subprocess.check_call([
                "g++", "-O3", "-std=c++17", "-ffp-contract=off",
                "-shared", "-fPIC", "-DAV_USE_DOUBLE",
                str(src), "-o", str(so)
            ])
        self.lib = ctypes.CDLL(str(so))
        self.lib.av_carrier_create.restype = ctypes.c_void_p
        self.lib.av_carrier_destroy.argtypes = [ctypes.c_void_p]
        self.lib.av_carrier_reset_gaze.argtypes = [ctypes.c_void_p]
        self.lib.av_carrier_store_hipp.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.c_double
        ]
        self.lib.av_carrier_dream_burst.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.av_carrier_dream_burst.restype = ctypes.c_double
        assert self.lib.av_carrier_sizeof_telemetry() == ctypes.sizeof(CarrierTelemetry)

        dna_path = Path(dna_path)
        if dna_path.suffix == ".npy":
            self.dna = np.ascontiguousarray(np.load(dna_path), dtype=np.float32)
            self.arm = arm
        else:
            z = np.load(dna_path)
            self.dna = np.ascontiguousarray(z["dna"], dtype=np.float32)
            self.arm = int(z["arm"]) if "arm" in z else arm
        self.capacity = capacity
        self.lock = threading.Lock()
        self.handle = None
        self.reset(seed=20261222)

    def reset(self, seed=20261222):
        with self.lock:
            if self.handle is not None:
                self.lib.av_carrier_destroy(ctypes.c_void_p(self.handle))
            self.handle = self.lib.av_carrier_create(
                self.dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int(self.arm), ctypes.c_int(self.capacity), ctypes.c_uint64(seed)
            )

    def step(self, vis, periph, aud, social, adapt, plastic, listen, dream, freeze_gaze):
        v = np.ascontiguousarray(vis, dtype=np.float64)
        p = np.ascontiguousarray(periph, dtype=np.float64)
        a = np.ascontiguousarray(aud, dtype=np.float64)
        tel = CarrierTelemetry()
        with self.lock:
            self.lib.av_carrier_step(
                ctypes.c_void_p(self.handle),
                v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(float(social)),
                ctypes.c_int(int(adapt)), ctypes.c_int(int(plastic)),
                ctypes.c_int(int(listen)), ctypes.c_int(int(dream)),
                ctypes.c_int(int(freeze_gaze)), ctypes.byref(tel)
            )
        ac = int(tel.active_cols)
        return {
            "u": [float(tel.out_u[i]) for i in range(N_VOC)],
            "gaze": [float(tel.gaze_x), float(tel.gaze_y)],
            "total_act": float(tel.total_act),
            "mastery": float(tel.weighted_mastery),
            "g_fam": float(tel.g_fam),
            "err_aud": float(tel.err_aud),
            "atp_total": float(tel.atp_total),
            "atp_remodel": float(tel.atp_remodel),
            "active_cols": ac,
            "zone_id": int(tel.zone_id),
            "cols": [
                {"p": float(tel.p_col[k]), "rho": float(tel.rho_col[k]),
                 "myelin": float(tel.myelin_col[k]), "beta": float(tel.beta_col[k])}
                for k in range(ac)
            ],
        }

    def store_hipp(self, vis, aud, prio=1.0):
        v = np.ascontiguousarray(vis, dtype=np.float64)
        a = np.ascontiguousarray(aud, dtype=np.float64)
        with self.lock:
            self.lib.av_carrier_store_hipp(
                ctypes.c_void_p(self.handle),
                v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(float(prio))
            )

    def reset_gaze(self):
        with self.lock:
            self.lib.av_carrier_reset_gaze(ctypes.c_void_p(self.handle))

    def dream_burst(self, episodes=16, ticks=35) -> float:
        with self.lock:
            return float(self.lib.av_carrier_dream_burst(
                ctypes.c_void_p(self.handle), ctypes.c_int(episodes), ctypes.c_int(ticks)
            ))


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>AV-StreamDNA 活体具身载体 (328 B 双通路皮层 · 眼/耳/口)</title>
<style>
  body { background:#0b1020; color:#e5e7eb; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:18px; }
  h1 { margin:0 0 8px 0; font-size:20px; color:#93c5fd; }
  .sub { color:#9ca3af; font-size:13px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns: 360px 1fr; gap:18px; max-width:1160px; }
  .card { background:#111827; border:1px solid #1f2937; border-radius:12px; padding:14px; }
  canvas { width:100%; border-radius:8px; background:#000; }
  .controls { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
  button { background:#1f2937; color:#f9fafb; border:1px solid #374151; border-radius:8px; padding:8px 12px; cursor:pointer; font-weight:600; }
  button:hover { background:#374151; }
  button.active { background:#2563eb; border-color:#60a5fa; }
  button.smile { background:#065f46; border-color:#10b981; }
  button.dream { background:#4c1d95; border-color:#a78bfa; }
  .badge { display:inline-block; padding:6px 12px; border-radius:999px; font-weight:700; font-size:14px; margin-bottom:10px; }
  .z0 { background:#065f46; color:#a7f3d0; }
  .z1 { background:#92400e; color:#fde68a; }
  .z2 { background:#7f1d1d; color:#fecaca; }
  .bar-row { display:flex; align-items:center; gap:10px; margin:6px 0; font-size:13px; }
  .bar-bg { flex:1; height:12px; background:#1f2937; border-radius:6px; overflow:hidden; }
  .bar-fill { height:100%; transition:width 40ms linear; }
  .col-grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(112px, 1fr)); gap:8px; margin-top:10px; max-height:260px; overflow-y:auto; }
  .col-box { background:#1f2937; border-radius:8px; padding:6px 8px; font-size:11px; }
</style>
</head>
<body>
<h1>AV-StreamDNA 活体视听载体（328 B 双通路皮层 · 零分词器 · 连续流 · Cap=64）</h1>
<div class="sub">摄像头（主动软件中央凹眼动）+ 麦克风（8 频段连续耳蜗）+ 音响（连续双共振峰声道）· 髓鞘防遗忘 · 协同树突组合泛化 · 实时 ATP 代谢遥测</div>

<div class="grid">
  <div class="card">
    <video id="vid" autoplay playsinline muted style="display:none;"></video>
    <canvas id="cam" width="320" height="240"></canvas>
    <div class="controls">
      <button id="btnStart">▶ 启动摄像头与麦克风</button>
      <button id="btnTeach">🎤 按住教说话 (模仿)</button>
      <button id="btnSmile" class="smile">😊 按住微笑正反馈</button>
      <button id="btnDream" class="dream">🌙 静默默念回放 (Dream)</button>
      <button id="btnReadout">🔒 纯读考场模式</button>
      <button id="btnReset">🔄 零突触重生</button>
    </div>
  </div>

  <div class="card">
    <div id="zoneBadge" class="badge z2">&gt; 1 未听过的未知区 (诚实静音)</div>
    <div class="bar-row"><span style="width:130px">总微柱激活 Σp_k</span><div class="bar-bg"><div id="barAct" class="bar-fill" style="width:0%;background:#3b82f6;"></div></div><span id="txtAct" style="width:48px">0.00</span></div>
    <div class="bar-row"><span style="width:130px">组合熟悉门 g_fam</span><div class="bar-bg"><div id="barFam" class="bar-fill" style="width:0%;background:#06b6d4;"></div></div><span id="txtFam" style="width:48px">0.00</span></div>
    <div class="bar-row"><span style="width:130px">局部掌握度 ρ</span><div class="bar-bg"><div id="barRho" class="bar-fill" style="width:0%;background:#10b981;"></div></div><span id="txtRho" style="width:48px">0.00</span></div>
    <div class="bar-row"><span style="width:130px">声学残差 E_aud</span><div class="bar-bg"><div id="barErr" class="bar-fill" style="width:0%;background:#f59e0b;"></div></div><span id="txtErr" style="width:48px">0.00</span></div>
    <div class="bar-row"><span style="width:130px">实时代谢 ATP</span><div class="bar-bg"><div id="barAtp" class="bar-fill" style="width:0%;background:#ec4899;"></div></div><span id="txtAtp" style="width:48px">0.00</span></div>
    <div style="margin-top:10px;font-size:13px;color:#93c5fd;">活跃生长微柱（出生 0 柱 → 动态招募 + 髓鞘防遗忘锁定，上限 64）: <b id="colCnt">0</b></div>
    <div id="colGrid" class="col-grid"></div>
  </div>
</div>

<script>
let running = false, teaching = false, smiling = false, pureReadout = false;
let gaze = [0, 0];
let audioCtx, analyser, freqBuf, osc0, osc1, osc2, masterGain;
const vid = document.getElementById('vid');
const canvas = document.getElementById('cam');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
let prevGray = null;

async function startHW() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: true });
  vid.srcObject = stream;
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const mic = audioCtx.createMediaStreamSource(stream);
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 512;
  mic.connect(analyser);
  freqBuf = new Uint8Array(analyser.frequencyBinCount);

  osc0 = audioCtx.createOscillator(); osc1 = audioCtx.createOscillator(); osc2 = audioCtx.createOscillator();
  masterGain = audioCtx.createGain(); masterGain.gain.value = 0.0;
  osc0.type = 'sawtooth'; osc1.type = 'sine'; osc2.type = 'sine';
  osc0.connect(masterGain); osc1.connect(masterGain); osc2.connect(masterGain);
  masterGain.connect(audioCtx.destination);
  osc0.start(); osc1.start(); osc2.start();
  running = true;
  document.getElementById('btnStart').classList.add('active');
  loop();
}

function extractAud8() {
  analyser.getByteFrequencyData(freqBuf);
  const edges = [2, 4, 7, 11, 18, 28, 44, 70, 115];
  const out = [];
  for (let b = 0; b < 8; b++) {
    let s = 0, c = 0;
    for (let i = edges[b]; i < edges[b+1] && i < freqBuf.length; i++) { s += freqBuf[i]/255; c++; }
    out.push(c > 0 ? s / c : 0);
  }
  return out;
}

function extractVis8AndPeriph() {
  ctx.drawImage(vid, 0, 0, 320, 240);
  const img = ctx.getImageData(0, 0, 320, 240).data;
  let sumS = 0, sx = 0, sy = 0;
  const gNow = new Float32Array(32 * 24);
  for (let y = 0; y < 24; y++) {
    for (let x = 0; x < 32; x++) {
      const idx = ((y * 10) * 320 + (x * 10)) * 4;
      const g = (0.3*img[idx] + 0.59*img[idx+1] + 0.11*img[idx+2]) / 255;
      gNow[y*32+x] = g;
      const mot = prevGray ? Math.abs(g - prevGray[y*32+x]) : 0;
      const sal = mot * 3.0 + Math.abs(g - 0.5) * 0.4;
      sumS += sal; sx += sal * (x/15.5 - 1); sy += sal * (y/11.5 - 1);
    }
  }
  prevGray = gNow;
  const periph = sumS > 0.2 ? [sx/sumS - gaze[0], sy/sumS - gaze[1]] : [0, 0];

  const cx = Math.round((gaze[0]*0.5 + 0.5) * 319);
  const cy = Math.round((gaze[1]*0.5 + 0.5) * 239);
  const half = 42;
  let rg=0, by=0, hEdge=0, vEdge=0, d1=0, d2=0, cen=0, ring=0, cnt=0;
  for (let dy = -half; dy < half; dy += 4) {
    for (let dx = -half; dx < half; dx += 4) {
      const x = Math.min(319, Math.max(0, cx + dx));
      const y = Math.min(239, Math.max(0, cy + dy));
      const idx = (y*320 + x)*4;
      const r = img[idx]/255, g = img[idx+1]/255, b = img[idx+2]/255;
      const l = 0.3*r + 0.59*g + 0.11*b;
      rg += (r - g); by += (b - 0.5*(r+g));
      const nx = dx/half, ny = dy/half, rr = Math.hypot(nx, ny);
      hEdge += l * Math.cos(Math.PI * 2 * nx);
      vEdge += l * Math.cos(Math.PI * 2 * ny);
      d1 += l * Math.cos(Math.PI * 1.5 * (nx+ny));
      d2 += l * Math.cos(Math.PI * 1.5 * (nx-ny));
      cen += l * (rr < 0.45 ? 1 : -0.5);
      ring += l * (Math.abs(rr - 0.6) < 0.2 ? 1 : -0.4);
      cnt++;
    }
  }
  const vis = [rg*3, by*3, hEdge*2, vEdge*2, d1*2, d2*2, cen*2, ring*2].map(v => Math.tanh(v / Math.max(1, cnt)));
  ctx.strokeStyle = '#10b981'; ctx.lineWidth = 2;
  ctx.strokeRect(cx - half, cy - half, half*2, half*2);
  ctx.beginPath(); ctx.moveTo(cx-8, cy); ctx.lineTo(cx+8, cy); ctx.moveTo(cx, cy-8); ctx.lineTo(cx, cy+8); ctx.stroke();
  return { vis, periph };
}

function driveSpeaker(u) {
  const mag = Math.hypot(u[0], u[1], u[2], u[3]);
  if (mag <= 0.06 || teaching) { masterGain.gain.setTargetAtTime(0.0, audioCtx.currentTime, 0.015); return; }
  const amp = Math.tanh(1.4 * (mag - 0.06)) * 0.16;
  const inv = 1 / (mag + 1e-6);
  const f0 = Math.max(110, Math.min(320, 180 + 70 * u[1]*inv));
  const f1 = Math.max(240, Math.min(950, 480 + 260 * u[0]*inv + 90 * u[1]*inv));
  const f2 = Math.max(950, Math.min(3000, 1750 + 650 * u[2]*inv + 220 * u[3]*inv));
  osc0.frequency.setTargetAtTime(f0, audioCtx.currentTime, 0.015);
  osc1.frequency.setTargetAtTime(f1, audioCtx.currentTime, 0.015);
  osc2.frequency.setTargetAtTime(f2, audioCtx.currentTime, 0.015);
  masterGain.gain.setTargetAtTime(amp, audioCtx.currentTime, 0.015);
}

async function loop() {
  if (!running) return;
  const { vis, periph } = extractVis8AndPeriph();
  const aud = extractAud8();
  try {
    const resp = await fetch('/tick', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        vis, periph, aud,
        social: smiling ? 0.92 : 0.0,
        adapt: pureReadout ? 0 : 1,
        plastic: pureReadout ? 0 : 1,
        listen: teaching ? 1 : 0,
        dream: 0, freeze_gaze: 0
      })
    });
    const d = await resp.json();
    gaze = d.gaze;
    driveSpeaker(d.u);
    const zb = document.getElementById('zoneBadge');
    if (d.zone_id === 0) { zb.className='badge z0'; zb.textContent='[0, ρ] 清楚掌握区 (高置信发声)'; }
    else if (d.zone_id === 1) { zb.className='badge z1'; zb.textContent='[ρ, 1] 听过但不确定区 (探索/求证)'; }
    else { zb.className='badge z2'; zb.textContent='> 1 未听过的未知区 (诚实静音防幻觉)'; }
    document.getElementById('barAct').style.width = Math.min(100, d.total_act*100)+'%';
    document.getElementById('txtAct').textContent = d.total_act.toFixed(2);
    document.getElementById('barFam').style.width = Math.min(100, d.g_fam*100)+'%';
    document.getElementById('txtFam').textContent = d.g_fam.toFixed(2);
    document.getElementById('barRho').style.width = Math.min(100, d.mastery*100)+'%';
    document.getElementById('txtRho').textContent = d.mastery.toFixed(2);
    document.getElementById('barErr').style.width = Math.min(100, d.err_aud*40)+'%';
    document.getElementById('txtErr').textContent = d.err_aud.toFixed(2);
    document.getElementById('barAtp').style.width = Math.min(100, d.atp_total*120)+'%';
    document.getElementById('txtAtp').textContent = d.atp_total.toFixed(3);
    document.getElementById('colCnt').textContent = d.active_cols;
    document.getElementById('colGrid').innerHTML = d.cols.map((c,i) =>
      `<div class="col-box"><b>Col ${i}</b><br>p=${c.p.toFixed(2)} ρ=${c.rho.toFixed(2)}<br>myelin=${c.myelin.toFixed(2)} β=${c.beta.toFixed(1)}</div>`
    ).join('');
  } catch (e) {}
  setTimeout(loop, 25);
}

document.getElementById('btnStart').onclick = startHW;
const bt = document.getElementById('btnTeach');
bt.onmousedown = bt.ontouchstart = () => { teaching = true; bt.classList.add('active'); };
bt.onmouseup = bt.onmouseleave = bt.ontouchend = () => { teaching = false; bt.classList.remove('active'); };
const bs = document.getElementById('btnSmile');
bs.onmousedown = bs.ontouchstart = () => { smiling = true; bs.classList.add('active'); };
bs.onmouseup = bs.onmouseleave = bs.ontouchend = () => { smiling = false; bs.classList.remove('active'); };
document.getElementById('btnReadout').onclick = (e) => { pureReadout = !pureReadout; e.target.classList.toggle('active', pureReadout); };
document.getElementById('btnDream').onclick = async () => { await fetch('/dream', {method:'POST'}); };
document.getElementById('btnReset').onclick = async () => { await fetch('/reset', {method:'POST'}); };
</script>
</body>
</html>
"""


def run_server(dna_path: Path, host: str, port: int, capacity: int = 64):
    engine = LiveCarrierEngine(dna_path, arm=3, capacity=capacity, force_rebuild=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            if self.path == "/tick":
                res = engine.step(
                    payload["vis"], payload["periph"], payload["aud"],
                    payload.get("social", 0.0), payload.get("adapt", 1),
                    payload.get("plastic", 1), payload.get("listen", 0),
                    payload.get("dream", 0), payload.get("freeze_gaze", 0)
                )
            elif self.path == "/dream":
                max_u = engine.dream_burst(16, 35)
                res = {"status": "dream_complete", "max_dream_u": max_u}
            elif self.path == "/reset":
                engine.reset()
                res = {"status": "reset_complete"}
            else:
                self.send_error(404); return
            body = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"[AV-StreamDNA Live Carrier] Serving on http://{host}:{port} | DNA={dna_path} | cap={capacity}", flush=True)
    HTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--capacity", type=int, default=64)
    ap.add_argument("--dna", default=str(Path(__file__).resolve().parent.parent / "av2e_grand_unified_scaling" / "raw" / "champion_D_ATP_Dual.npy"))
    args = ap.parse_args()
    run_server(Path(args.dna), args.host, args.port, args.capacity)
