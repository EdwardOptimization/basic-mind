#pragma once
#include <cstddef>
#include <cstdint>
using I = int8_t;
using H = uint16_t;
using B = uint8_t;
using U = uint32_t;
using S16 = int16_t;
constexpr int CAP = 16, FAN = 4, GENES = 160, SUBSTEPS = 3, CAL = 240,
              START = 1900 * CAL, YOLK = 3840;
enum Op {
  NO_IMPULSE = 4194304,
  NO_PREBRAKE = 2097152,
  RAW_CMD = 524288,
  NO_HOLD = 1048576,
  STOP = 1,
  OFF = 2,
  NODIFF = 4,
  ONE = 8,
  FLAT = 16,
  MEAN = 32,
  INSTANT = 64,
  REMOTE_CUT = 128,
  NO_REFRACT = 65536,
  WHITE = 131072,
  UNGATED = 262144,
  LONE = 256,
  MUTE = 512,
  POOL_CTX = 1024,
  KEEP_CELL = 2048,
  KEEP_EDGE = 4096,
  NO_BOOT = 8192,
  NO_RELAX = 16384,
  UNBOUNDED = 32768
};
enum Hit { NIL, ADVANCE, TOUCH, BUMP, STALL, FOOD, HARM, EMPTY };
struct DNA {
  I d[GENES];
};
struct Link {
  H id : 5, w : 6, idle : 5;
};
struct Cell {
  H last, wrote;
  I r[6], mu[8], w[16], el[16], v[8];
  B hold, motor, write, tag, rec, stress;
  I code, brake[2], conn;
  Link e[4];
  S16 balance[2]; // local inverse command, Q4
  S16 bias, ctxv[4];
  I gain[2][4], sub[2][4], carry[4]; // signed Q7 residue, read through
  I basis[4], eta[2];
  S16 effort[2];
  H power;
  B ticks;
  B last_signs : 4,
      caution : 4; // two bits per axis, 0 unseen, 1 positive, 2 negative
};
struct Pool {
  int cash;
  U alive;
  H yolk, age;
  B n, edges, driver, cursor, folded, pending, ready, reserved;
  int delta;
  I prior[8], priorctx[4], noise[2];
  B flags, band, amp, satisfied, free_sample, learned;
  S16 command[2];
  U tagged;
  Cell c[CAP];
  I approach[3][2]; // last 3 half-speed samples, approach only
  H owners;         // three 4-bit indices, valid only with nonzero momentum
};
struct Job {
  U id;
  int mode, priv, when, cut, focus;
};
// Only z and a private random draw enter begin(). learn() also sees energy and
// contact. Coordinates, read markers, split and outcome are instrument channels
// outside the body.
struct Frame {
  int t, shear, coin, a, h, y, lot, claim, start, finish, pre, post, died, cost,
      base, build, milk, wire, move, work, child, removed, snip, bound, mask,
      seen, dual, quiet, quietwrite, changed, goal, empty, tie, old, edges,
      price;
  int origin[4], signals[4], ctx, home, nextval, paidtd, residual,
      protected_latch, relaxed, pain_bound;
  int z[8], ux, uy, dx, dy, impact, wall, stuck, soft, mark, cross, right,
      credit, px, py, vx, vy, fx, fy, innovation[2], value, signal, braked,
      source, ridge, stopwall;
  int phi[4], pulse[2], suppressed, lane, active;
  int amp, entered, satisfied, steer[2], subchanged, prev_injury, trace_len,
      positive;
  // 104..109 available to the controller. 110..117 belong only to the lab.
  int estimate[2], effort[2], plain[2];
  int servo, equilibrium[2], force[2], wrong, trials, excess;
  int traction, friction;
  int prebrake[2], caution, teach;         // 120..123 internal
  int surface, shock, press_cost, payload; // apparatus only, 124..127
  // 128..133. Residual and score for the previous transition, before its label.
  int kin[2], risk, phase, shield, sensitized;
  // 134..143. Offline instrumentation only, never passed to the policy as
  // input.
  int peak_step, concealed, sub0, sub1, sub2, pressure0, pressure1, pressure2,
      gliding, rebound;
  // scalar metabolic receipts, never an estimator input
};
enum Meter {
  R,
  TIME,
  ACT,
  EAT,
  PAIN,
  BILL,
  DEAD,
  NEW,
  EDGE,
  READS,
  MULTI,
  SILENT,
  QWRITE,
  CTX_USED,
  BOOT_USED,
  NMET
};
struct Sum {
  int a[NMET];
};
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#else
#define FN inline
#endif
FN U hash8(U x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
FN U key8(U id) { return id * 2654435761u + 0x57a81cbd; }
FN U rand8(U k, int t, int r) {
  return hash8(k + U(t) * 0x9e3779b9u + U(r) * 0x5a992d31u);
}
FN int clip8(int x, int a, int b) { return x < a ? a : x > b ? b : x; }
FN int bits8(U x) {
#ifdef __CUDA_ARCH__
  return __popc(x);
#else
  return __builtin_popcount(x);
#endif
}
FN int lowbit(U b) {
#ifdef __CUDA_ARCH__
  return __ffs(b) - 1;
#else
  return __builtin_ctz(b);
#endif
}
FN int mode8(const Job &j, int seat, int t, U code) {
  return int(code >> 16) |
         ((t >= j.when && (j.focus < 0 || seat == j.focus)) ? j.cut : 0);
}
FN int mag(int x) { return x < 0 ? -x : x; }
FN int sat(int x) { return clip8(x, -127, 127); }
FN int sign1(int x) { return (x > 0) - (x < 0); }
FN int capq(int x) { return clip8(x, -15000, 15000); }
FN int width(const Cell &c) { return 4 + c.hold * c.hold / 5; }
FN bool valid(const Pool &b, const Cell &c) {
  return c.wrote && b.age - c.wrote <= width(c);
}
static_assert(sizeof(Link) == 2 && offsetof(Pool, c) == 52);
static_assert(sizeof(Pool) == 2044 && sizeof(Frame) == 576 &&
              sizeof(Pool) < 2048 && sizeof(Cell) == 124 && sizeof(DNA) == 160);
