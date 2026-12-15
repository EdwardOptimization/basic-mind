#pragma once
#include "wire.h"
namespace fast {
FN void birth(Pool &b) {
  b.n = 1;
  b.cash = START;
  b.yolk = YOLK;
  b.alive = 1;
}
FN bool charge(Pool &b, int amount, int kind, Frame &f) {
  b.cash -= amount;
  f.cost += amount;
  if (b.cash <= 0) {
    f.died = kind;
    return false;
  }
  return true;
}
FN int reg(const Cell &z, const I *g, int j) {
  int s = 0;
#pragma unroll
  for (int d = 0; d < 6; d++)
    s += z.r[d] * g[50 + 6 * j + d];
  return sat(g[86 + j] + s / 48);
}
FN void express(Cell &z, const I *g, bool root) {
  int motor = reg(z, g, 0) + z.r[0];
  z.motor = clip8(motor + 16, root ? 1 : 0, 96);
  z.hold = clip8(18 + reg(z, g, 1) / 3, 0, 48);
  z.write = clip8(60 + reg(z, g, 2), 4, 126);
  z.tag = sat(reg(z, g, 3) + z.r[3]) + 127;
  z.rec = sat(reg(z, g, 4) + z.r[4]) + 127;
  z.conn = reg(z, g, 5);
}
FN void setup(Pool &b, const I *g, const Frame &f) {
  Cell &z = b.c[0];
#pragma unroll
  for (int i = 0; i < 8; i++)
    z.mu[i] = f.z[i];
#pragma unroll
  for (int i = 0; i < 16; i++)
    z.w[i] = g[i];
#pragma unroll
  for (int i = 0; i < 6; i++)
    z.r[i] = g[32 + i];
  express(z, g, true);
  b.ready = 1;
}
FN void flatten(Pool &b, const I *g) {
#pragma unroll 1
  for (int d = 0; d < 6; d++) {
    int sum = 0;
    for (U a = b.alive; a; a &= a - 1)
      sum += b.c[lowbit(a)].r[d];
    for (U a = b.alive; a; a &= a - 1)
      b.c[lowbit(a)].r[d] = sum / b.n;
  }
  for (U a = b.alive; a; a &= a - 1)
    express(b.c[lowbit(a)], g, true);
  b.folded = 1;
}
FN void prune(Pool &b, const I *g, int op, Frame &f) {
  if (b.n < 2)
    return;
  int h = b.cursor;
  b.cursor = (h + 1) % CAP;
  if (!(b.alive >> h & 1))
    return;
  Cell &z = b.c[h];
  bool kill = h && !(op & KEEP_CELL) && !valid(b, z) &&
              b.age - z.last > 76 + g[100] + z.hold;
  if (kill) {
    b.alive ^= 1u << h;
    b.tagged &= ~(1u << h);
    b.n--;
    f.removed = h + 1;
    for (U a = b.alive | (1u << h); a; a &= a - 1) {
      int i = lowbit(a);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        auto &e = b.c[i].e[j];
        if (e.id && (i == h || e.id == h + 1)) {
          e = {};
          b.edges--;
          f.snip++;
        }
      }
    }
    z = {};
    return;
  }
  if (op & KEEP_EDGE)
    return;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    auto &e = z.e[j];
    if (!e.id)
      continue;
    if (valid(b, b.c[e.id - 1]))
      e.idle = 0;
    else if (++e.idle > 3 + (g[101] + 48) / 16) {
      e = {};
      b.edges--;
      f.snip++;
    }
  }
}
FN int dot8(const I *w, const Frame &f) {
  int v = 0;
#pragma unroll
  for (int i = 0; i < 8; i++)
    v += w[i] * f.z[i];
  return v;
}
FN int affinity(const Pool &b, const Cell &z, const Cell &other, int op) {
  return (op & FLAT) ? 64 : 127 - mag(z.rec - other.tag);
}
FN int choose(Pool &b, const I *g, int op, Frame &f) {
  int near = 2048, score = -100000, k = 0;
  U live = op & LONE ? 1 : b.alive;
  for (U a = live; a; a &= a - 1) {
    int i = lowbit(a);
    Cell &z = b.c[i];
    if (!z.motor)
      continue;
    int gap = 0;
#pragma unroll
    for (int d = 0; d < 8; d++)
      gap += mag(f.z[d] - z.mu[d]);
    if (gap < near)
      near = gap;
    int s = z.motor - gap;
    if (s > score) {
      k = i;
      score = s;
    }
  }
  b.driver = k;
  if (b.n == CAP || op & (LONE | STOP))
    return k;
  Cell &p = b.c[k];
  // A brief afferent episode can recruit one matching carrier. An existing
  // receptive interneuron can serve a new pulse without another mitosis.
  if (f.signal && !(op & NO_REFRACT)) {
    bool held = b.reserved;
    for (U active = b.alive & ~1u; active && !held; active &= active - 1) {
      const auto &existing = b.c[lowbit(active)];
      held = !existing.motor && mag(f.signal) >= existing.write;
    }
    if (held) {
      f.suppressed = 1;
      return k;
    }
  }
  int growth = g[92] + near * (48 + g[93]) / 256 +
               p.stress * (g[94] + 48) / 256 + mag(f.signal) * g[95] / 64;
  if (growth <= int(U(f.coin) % 64) + b.n * (g[96] + 48) / 32 + 16)
    return k;
  f.milk = b.yolk < 480 ? b.yolk : 480;
  b.yolk -= f.milk;
  f.build = 480 - f.milk;
  if (!charge(b, f.build, 2, f))
    return -1;
  int h = lowbit(~b.alive);
  Cell &z = b.c[h];
  b.n++;
  b.alive |= 1u << h;
  f.child = h + 1;
  if (f.signal)
    b.reserved = 1;
  z.last = b.age;
#pragma unroll
  for (int d = 0; d < 8; d++)
    z.mu[d] = f.z[d];
#pragma unroll
  for (int d = 0; d < 16; d++)
    z.w[d] = sat((int(p.w[d]) + g[d]) / 2 +
                 ((op & (NODIFF | MEAN))
                      ? 0
                      : (int(g[128 + d]) * sat(g[21] * f.z[5] / 32) / 128)));
#pragma unroll
  for (int d = 0; d < 6; d++) {
    int bias = g[38 + d] + mag(f.signal) * g[44 + d] / 64 +
               int((U(f.coin) >> (4 * d)) & 15) - 8;
    z.r[d] = (op & (NODIFF | MEAN)) ? p.r[d] : sat(p.r[d] + bias);
  }
  express(z, g, op & (NODIFF | MEAN));
  p.stress /= 2;
  if (z.motor)
    k = h;
  b.driver = k;
  return k;
}
FN void latch(Pool &b, const I *g, int op, Frame &f, int k) {
  if (!f.signal)
    return;
  for (U a = op & LONE ? 1 : b.alive; a; a &= a - 1) {
    int i = lowbit(a);
    Cell &p = b.c[i];
    if (p.motor && i != k)
      continue;
    if (mag(f.signal) < p.write)
      continue;
    if (!p.motor && valid(b, p)) {
      ++f.protected_latch;
      continue;
    }
    p.code = f.signal;
    p.wrote = b.age;
    p.last = b.age;
    if (!p.motor) {
      ++f.quietwrite;
      f.source |= 1 << i;
    }
  }
}
// Dendrites compete for recruitment only. All eligible bound inputs contribute,
// without an age score.
FN bool receive(Pool &b, const I *g, int op, Frame &f, int k) {
  if (op & (LONE | OFF) || b.n < 2)
    return true;
  Cell &z = b.c[k];
  U possible = b.alive ^ (1u << k);
  int spare = -1, best = -1000, combined = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    Link &e = z.e[j];
    if (!e.id) {
      spare = j;
      continue;
    }
    int i = e.id - 1;
    possible &= ~(1u << i);
    Cell &q = b.c[i];
    if (!valid(b, q) || ((op & MUTE) && !q.motor))
      continue;
    int a = affinity(b, z, q, op);
    if (a + z.conn + e.w < g[98])
      continue;
    int tap = q.code * g[108 + j] / 32;
    if (!tap)
      continue;
    e.idle = 0;
    f.origin[j] = i + 1;
    f.signals[j] = tap;
    int s = mag(tap) + a;
    if (!(op & ONE) || s > best) {
      if (op & ONE) {
        combined = 0;
        f.mask = 0;
        f.quiet = 0;
      }
      f.mask |= 1 << j;
      combined += tap;
      f.quiet += !q.motor;
      best = s;
    }
  }
  f.dual = bits8(f.mask) > 1;
  f.seen = sat(combined);
  if (spare < 0 || !possible)
    return true;
  int rank = -1000, cand = -1;
  for (U a = possible; a; a &= a - 1) {
    int i = lowbit(a);
    auto &p = b.c[i];
    if (!valid(b, p) || ((op & MUTE) && !p.motor))
      continue;
    int match = affinity(b, z, p, op) + z.conn;
    if (match > rank) {
      rank = match;
      cand = i;
    }
  }
  if (cand >= 0 && rank > g[97] + 32) {
    f.wire = 60;
    if (!charge(b, 60, 3, f))
      return false;
    z.e[spare] = {B(cand + 1), 8, 0};
    ++b.edges;
    f.bound = cand + 1;
  }
  return true;
}
FN int transduce(const I *w, const Frame &f) {
  return sat((w[0] * f.z[6] + w[1] * f.z[7]) / 32);
}
FN void basis(const I *g, int op, Frame &f) {
  int z = transduce(g + 30, f);
  if ((op & POOL_CTX) || mag(z) <= 48 + g[25])
    return;
  int l = clip8(2 * z, -64, 64),
      r = (op & (LONE | REMOTE_CUT | OFF)) ? 0 : clip8(f.seen, -64, 64);
  f.active = f.phi[0] = mag(l);
  f.phi[1] = r;
  f.phi[2] = l;
  f.ctx = f.phi[3] = r * l / 64;
}
FN int cf(const Cell &z, int j) { return int(z.ctxv[j]) * 128 + z.carry[j]; }
FN int af(const Cell &z, int d, int j) {
  return int(z.gain[d][j]) * 128 + z.sub[d][j];
}
FN int context_value(const Cell &z, const Frame &f) {
  int c = 0;
  if (f.active) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      c += cf(z, j) * f.phi[j];
  }
  return c / 16384;
}
FN int threshold(const I *g) { return 1 + (int(g[127]) + 48) / 8; }
FN int value(const Cell &z, const Frame &f) {
  return capq(z.bias + dot8(z.v, f) / 16 + context_value(z, f));
}
FN int relax(int w, int g) {
  int n = 1 + mag(w) * (g + 48) / 512;
  return w > 0 ? (w > n ? w - n : 0) : (w < -n ? w + n : 0);
}
// Preserve nonzero signed increments at the Q7 frontier. Symmetric clipping.
FN int away(int n, int den) { return sign1(n) * ((mag(n) + den - 1) / den); }
// Input magnitude drives a centered inhibitory conductance. DNA can
// turn it off but cannot reverse the sign of the slope coefficient.
FN int reject(int u, int offset, int slope, int center) {
  int mid = 48 + center / 2;
  int state = clip8(2 * (mag(u) - mid), -32, 32);
  return sign1(u) * clip8(mag(u) + offset - (slope + 48) * state / 32, 1, 127);
}
FN void reset_trace(Cell &q) {
  q.power = q.ticks = q.last_signs = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    q.basis[j] = 0;
#pragma unroll
  for (int d = 0; d < 2; ++d)
    q.effort[d] = q.eta[d] = 0;
}
FN void erase(Pool &b) {
  for (U m = b.tagged; m; m &= m - 1)
    reset_trace(b.c[lowbit(m)]);
  b.tagged = 0;
}
FN void update_traces(Pool &b, const I *g, int op, const Frame &f) {
  if (op & (INSTANT | POOL_CTX))
    erase(b);
  if (op & POOL_CTX)
    return;
  if (f.active)
    b.tagged |= 1u << (f.work - 1);
  int keep = 232 + (g[107] + 48) / 4;
  for (U m = b.tagged; m; m &= m - 1) {
    int i = lowbit(m);
    auto &q = b.c[i];
    if (f.active && i + 1 == f.work) {
      // A band shares its local projection and clock. The efference copy
      // integrates each contribution. Re-entry after a gap starts a new
      // eligibility record.
      bool first = f.entered || !q.ticks || q.power != 4096;
      int n = first ? 0 : int(q.ticks);
      if (n >= 32)
        n = 0;
      if (!n) {
        q.last_signs = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          q.basis[j] = f.phi[j];
      }
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        if (f.effort[d]) {
          const int shift = 2 * d;
          q.last_signs = (q.last_signs & ~(3 << shift)) |
                         ((1 + (f.effort[d] < 0)) << shift);
        }
        q.effort[d] = (n ? int(q.effort[d]) : 0) + f.effort[d];
        if (!n)
          q.eta[d] = f.innovation[d];
        else if (op & WHITE)
          q.eta[d] = (q.eta[d] * n + f.innovation[d]) / (n + 1);
      }
      q.ticks = n + 1;
      q.power = 4096;
    } else {
      q.power = q.power * keep / 256;
      if (!q.power) {
        reset_trace(q);
        b.tagged &= ~(1u << i);
      }
    }
  }
}
FN int signed_mean(const Cell &q, int d) {
  if (q.effort[d])
    return away(q.effort[d], q.ticks);
  int bits = (q.last_signs >> (2 * d)) & 3;
  return (bits & 1) - (bits >> 1);
}
FN void credit(Cell &q, const I *g, int drive, int rate, Frame &f) {
  int intensity = clip8(mag(drive), 0, 1024);
  int sq = (intensity * intensity + 1023) / 1024;
  int shape = (sq * sq + 1023) / 1024;
  int strength = (drive > 0 ? g[20] : g[105]) + 49;
  int den = drive > 0 ? 97 * 1024 : 64 * 1024;
  int m = sign1(drive) * ((shape * strength * int(q.power) + den - 1) / den);
  // A late contact belongs to this trace's own receptive basis, even
  // after its sensory band is gone. Keep the actor's original signal.
  int prediction = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    prediction += cf(q, j) * int(q.basis[j]);
  int ctx_drive = clip8(drive - prediction / 16384, -4096, 4096);
  int cv = away(ctx_drive * rate * int(q.power), 4096);
  // Limit a saturated Walsh update as one vector, never component-by-component.
  bool Walsh =
      mag(q.basis[0]) + mag(q.basis[1]) + mag(q.basis[2]) + mag(q.basis[3]) ==
      256;
  int room = 1920000;
  if (Walsh) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      room = clip8(1920000 - sign1(cv * q.basis[j]) * cf(q, j), 0, room);
  }
  f.trace_len = q.ticks;
  f.positive = drive > 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int old = cf(q, j);
    int now = clip8(old + clip8(away(cv * q.basis[j], 128), -room, room),
                    -1920000, 1920000);
    if (now != old)
      f.credit |= 4;
    q.ctxv[j] = now / 128;
    q.carry[j] = now % 128;
  }
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    int u = signed_mean(q, d);
    int e = drive > 0 ? q.eta[d]
                      : sat(away(reject(u, g[16 + d], g[18 + d], g[28 + d]) *
                                     (49 + g[144 + d]),
                                 64));
    if (e)
      f.credit |= 16;
    int head = 16256;
    if (Walsh) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        head = clip8(16256 - sign1(m * e * q.basis[j]) * af(q, d, j), 0, head);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int prev = af(q, d, j);
      int change = away(m * e * q.basis[j], 8192);
      int now = clip8(prev + clip8(change, -head, head), -16256, 16256);
      if (now != prev)
        f.credit |= 2;
      if (now / 128 != q.gain[d][j])
        f.credit |= 32;
      if (now % 128 != q.sub[d][j])
        f.subchanged = 1;
      q.gain[d][j] = now / 128;
      q.sub[d][j] = now % 128;
    }
  }
}
FN void commit(Pool &b, const I *g, int op, int next, Frame &f) {
  if (!b.pending)
    return;
  auto &z = b.c[b.pending - 1];
  b.pending = 0;
  int context = 0;
  if (!(op & POOL_CTX) && b.priorctx[0]) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      context += cf(z, j) * b.priorctx[j];
  }
  int v = 0;
#pragma unroll
  for (int d = 0; d < 8; ++d)
    v += z.v[d] * b.prior[d];
  int estimate = capq(z.bias + v / 16 + context / 16384);
  f.nextval = op & NO_BOOT ? 0 : next;
  f.goal = capq(b.delta / 16 + f.nextval * clip8(48 + g[102] / 2, 0, 63) / 64);
  int error = f.goal - estimate;
  if ((f.pain_bound || f.h == BUMP) && error > 0)
    error = 0;
  f.paidtd = error;
  f.prev_injury = b.flags >> 7;
  int drive = clip8(error, -4096, 4096);
  int rate = g[103] + 49;
  z.bias = capq(z.bias + error * rate / 128);
  f.credit = 0;
  for (U m = op & POOL_CTX ? 0 : b.tagged; m; m &= m - 1) {
    auto &q = b.c[lowbit(m)];
    f.credit |= 1 | (&q != &z ? 8 : 0);
    credit(q, g, drive, rate, f);
  }
#pragma unroll
  for (int d = 0; d < 8; d++)
    z.v[d] = sat(z.v[d] + drive * b.prior[d] * rate / 4194304);
#pragma unroll
  for (int d = 0; d < 2; d++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int n = d * 8 + j;
      // Negative terminal feedback belongs to the delayed routing trace.
      int motor_td = (f.home && f.y < 0) ? 0 : drive;
      int w = z.w[n] + motor_td * z.el[n] * (g[104] + 49) / 1048576;
      z.w[n] = sat(w);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; j++)
    if (b.flags >> j & 1) {
      Link &e = z.e[j];
      if (e.id)
        e.w = clip8(e.w + sign1(error), 0, 63);
    }
  z.stress = clip8(z.stress * 7 / 8 + mag(drive) / 32, 0, 255);
  f.changed = 1;
}
// Local inverse response in Q4. At clipping the sample is a one-sided
// constraint under the nominal model. Do not treat it as an exact target.
FN int innovate(int x, int cmd, int prev, int now, int slow, int rapid,
                int clip_v) {
  int sample = 16 * cmd - (256 * now - 200 * prev) * 3 / 16;
  int diff = sample - x;
  if (mag(now) >= clip_v && diff * now >= 0)
    return x;
  // Q10 step. Quartic surprise ramps continuously into a one-step catch.
  int a = clip8(mag(diff), 0, 256);
  int e = a * a / 256;
  int rate = clip8(64 + slow + (e * e * (96 + rapid)) / 1536, 0, 1024);
  return clip8(x + diff * rate / 1024, -2032, 2032);
}
// The learned byte belongs to the organism, never to the apparatus.
// High five bits are gain memory, low three bits a short loaded-motion phase.
// flags[4] marks a previous within-flight response, flags[7] its pain receipt.
FN void impulse_response(Pool &b, Frame &f, const I *g, int op) {
  if (!(b.flags & 16))
    return;
  Cell &prev = b.c[b.driver];
  int lost = 0;
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    int e = b.command[d] - prev.balance[d] / 16;
    int lim = d ? 124 : 127;
    int expected = clip8((200 * b.prior[3 + d] + 85 * e) / 256, -lim, lim);
    int opposing = sign1(expected) * (expected - f.z[3 + d]);
    f.kin[d] = (op & NO_IMPULSE) ? 0 : clip8(opposing, 0, 255);
    if (f.kin[d] > lost)
      lost = f.kin[d];
  }
  int weight = b.learned >> 3;
  int trace = mag(b.approach[0][0]) + mag(b.approach[0][1]) +
              (mag(b.approach[1][0]) + mag(b.approach[1][1])) / 2 +
              (mag(b.approach[2][0]) + mag(b.approach[2][1])) / 4;
  // Deposit the score before consulting the last transition's caloric label.
  f.risk = lost * (128 + weight * 4 + trace);
  int phase = clip8((b.learned & 7) - 1, 0, 7);
  bool near = b.prior[0] < 116 || f.z[0] < 116;
  int floor = 4 + (48 + g[156]) / 12;
  bool engage = near && f.kin[0] >= floor && b.prior[3] > 0;
  if (engage)
    phase = 4 + (48 + g[157]) / 25;
  if (f.z[0] >= 116)
    phase = 0;
  if (near && lost >= floor && (b.flags & 128) && !(op & UNBOUNDED)) {
    int sensitivity = (g[158] + 48) * clip8(trace, 0, 128) * lost;
    weight = clip8(weight + (sensitivity + 65535) / 65536, 0, 31);
  } else if (!(b.flags & 128) && mag(f.z[5]) > floor && f.z[3] > 0 &&
             lost < floor && weight && (f.coin & 15) == 0)
    --weight;
  f.phase = phase;
  f.sensitized = weight;
  b.learned = 8 * weight + phase;
  // Large direction-opposed innovations in the vicinity of contact are poor
  // inverse-dynamics samples. Do not censor free-space origin changes.
  f.shield = b.free_sample && near && (lost >= floor || phase > 0);
  if (f.shield)
    b.free_sample = 0;
}
FN void observer(Pool &b, const Frame &f, const I *g) {
  if (!b.free_sample)
    return;
  auto &z = b.c[b.driver];
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    z.balance[d] = innovate(z.balance[d], b.command[d], b.prior[3 + d],
                            f.z[3 + d], g[146 + d], g[149 + d], d ? 124 : 127);
  }
  b.free_sample = 0;
}
FN int unload(int u, int origin, int strength) {
  return u - (u - origin) * strength / 96;
}
FN void pay(Pool &b, Frame &f) {
  f.move = f.traction;
  if (!charge(b, f.move, 4, f))
    f.a = 0;
}
// Local momentum eligibility. Velocity is in public half-speed units.
// Each slot binds the previous movement to the cell that actually issued it.
FN int closing(const Frame &f, int d) {
  int v = f.z[3 + d];
  if (!d)
    return v > 0 && f.z[0] < 116 ? v : 0;
  return (v > 0 ? f.z[1] : f.z[2]) < 12 && mag(v) >= 84 ? v : 0;
}
FN int anticipate(const Pool &b, const Cell &z, const I *g, const Frame &f,
                  int d, int cmd, int origin) {
  int v = closing(f, d);
  int gap = (!d ? f.z[0] : v > 0 ? f.z[1] : f.z[2]);
  int speed = 2 * mag(v);
  if (!v)
    return cmd;
  int rise = clip8(mag(f.z[5]) - mag(b.prior[5]), 0, 64);
  // Opposing touch or a rise in load increases the forward momentum
  // estimate. A brief reversal of reaction during braking keeps one sample.
  int reaction = clip8(-int(b.prior[5]), 0, 8);
  reaction = clip8(-f.z[5], reaction, 8);
  int load = d ? 0 : clip8(2 * reaction + rise / 2, 0, 16);
  // Sustained traction without lost momentum permits relaxation. A detected
  // inertial change instead gates a short-range velocity servo. Its reference
  // is always the same local estimate as for the static brake.
  if (!d && f.phase && gap < 64) {
    int ceiling = 113 + g[152] / 4 - f.sensitized - 2 * int(z.caution);
    int limit = clip8((ceiling - speed * 200 / 256) * 2, -124, 110);
    int drive = clip8(cmd - origin - limit, 0, 512);
    cmd -= drive * (g[159] + 48) / 96;
  }
  int momentum = speed + speed * load / 32;
  int excess = momentum - (146 + g[152] / 2 - 3 * int(z.caution)) +
               (d ? 0 : f.sensitized / 2);
  if (excess <= 0)
    return cmd;
  // The time-to-contact envelope uses only local range and closing speed.
  if (gap * (7 + d) > speed + 54 + rise + (d ? 0 : speed / 3))
    return cmd;
  int gain = (g[153 + 2 * d] + 48);
  int blend = clip8(gain * 2 + int(z.caution) * 3, 0, 96);
  int oppose = clip8(excess * (gain + int(z.caution) * 3 + rise) / 144, 0, 124);
  int against = sign1(v) * (cmd - origin) + oppose;
  return cmd - sign1(v) * clip8(against, 0, 512) * blend / 96;
}
FN void teach_impact(Pool &b, Cell &z, const I *g, Frame &f, bool pain) {
  // Last three samples, including the approach immediately before integration.
  if (pain && !f.home) {
    U seen = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      int who = (b.owners >> (4 * i)) & 15;
      int x = b.approach[i][0], y = b.approach[i][1];
      int momentum = mag(x) + mag(y);
      if (!momentum || (seen >> who & 1))
        continue;
      seen |= 1u << who;
      Cell &w = b.c[who];
      int rise = (momentum * (48 + g[154]) * (3 - i) + 4095) / 4096;
      int add = clip8(rise, 0, 15 - w.caution);
      w.caution += add;
      f.teach += add;
      // Caution modulates near-field damping only. No motor synapse write.
    }
  } else if (f.h == TOUCH && z.caution && (f.coin & 7) == 0) {
    --z.caution;
  }
  if (f.home) {
    b.owners = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j)
      b.approach[j][0] = b.approach[j][1] = 0;
  }
}
FN void begin(Pool &b, const DNA &dna, U coin, int op, Frame &f) {
  if (b.cash <= 0)
    return;
  auto g = dna.d;
  f.t = ++b.age;
  f.pre = b.cash;
  f.coin = coin & 0x7fffffff;
  if (b.age > 128)
    b.yolk = 0;
  if (!b.ready)
    setup(b, g, f);
  if ((op & MEAN) && !b.folded)
    flatten(b, g);
  f.old = b.n;
  f.edges = b.edges;
  f.base = 36 + 3 * b.n + b.edges;
  if (!charge(b, f.base, 1, f))
    return;
  if (!(op & LONE))
    prune(b, g, op, f);
  if (!f.start)
    return;
  int src = transduce(g + 22, f);
  f.signal = mag(src) > 48 + g[24] ? src : 0;
  if (!f.signal)
    b.reserved = 0;
  impulse_response(b, f, g, op);
  const bool free_last = b.free_sample;
  observer(b, f, g);
  int prev = b.driver;
  int k = choose(b, g, op, f);
  if (k < 0)
    return;
  Cell &z = b.c[k];
  f.work = k + 1;
  z.last = b.age;
  latch(b, g, op, f, k);
  if (!receive(b, g, op, f, k))
    return;
  basis(g, op, f);
  // Read the pre-commit local projection. The somatic critic still handles TD.
  int local_value = context_value(z, f);
  f.value = capq(z.bias + dot8(z.v, f) / 16 + local_value);
  commit(b, g, op, f.value, f);
  if (!f.active)
    b.band = 0;
  else if (!b.band) {
    b.band = f.entered = 1;
    b.satisfied = local_value >= threshold(g);
    b.amp = (op & UNGATED) || !b.satisfied ? int(g[126]) + 48 : 0;
  }
  f.amp = f.active ? b.amp : (48 + g[106]) / 3;
  f.satisfied = f.active && b.satisfied;
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    int draw = (coin >> (d * 8)) & 255;
    int magnitude = (draw & 127) * f.amp / 127;
    int impulse = draw & 128 ? -magnitude : magnitude;
    if (f.active) {
      if (f.entered || (op & WHITE))
        b.noise[d] = impulse;
      impulse = b.noise[d];
    }
    f.innovation[d] = impulse;
    int raw = 0;
    if (f.active) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        raw += af(z, d, j) * f.phi[j];
    }
    int du = f.pulse[d] = raw / 8192;
    f.steer[d] = g[26 + d] * f.active / 64 + du + impulse;
    z.balance[d] = b.c[prev].balance[d];
    int est = f.estimate[d] = z.balance[d] / 16;
    int origin = (op & (RAW_CMD | NO_HOLD)) ? 0 : est;
    int before = f.plain[d] = ((op & NO_HOLD) ? 0 : est) +
                              sat(dot8(z.w + d * 8, f) / 32 + f.steer[d]);
    // Use current open clearance before applying the prior stroke's
    // stored brake. No access to the apparatus or to its release flag.
    // A rearward stroke with the front already open can be braking a rear jam.
    if (!d && ((f.z[0] >= 64 && (b.prior[0] < 64 || before >= est)) ||
               (free_last && f.z[0] > 16 && before >= origin)))
      z.brake[0] = 0;
    int passive = unload(before, origin, z.brake[d]);
    int force =
        op & NO_PREBRAKE ? passive : anticipate(b, z, g, f, d, passive, origin);
    f.prebrake[d] = passive - force;
    f.caution = z.caution;
    b.approach[2][d] = b.approach[1][d];
    b.approach[1][d] = b.approach[0][d];
    b.approach[0][d] = closing(f, d);
    f.effort[d] = force - origin;
    b.command[d] = force;
    f.residual += mag(du);
    if (d)
      f.uy = force;
    else
      f.ux = force;
  }
  b.owners = H(((b.owners & 255) << 4) | k);
  f.a = 1;
}
FN void learn(Pool &b, const DNA &dna, int op, Frame &f) {
  if (!f.a)
    return;
  auto g = dna.d;
  Cell &z = b.c[f.work - 1];
  if (f.y < 0) {
    if (!charge(b, -f.y, 5, f)) {
      f.cost += f.y;
      return;
    }
    f.cost += f.y;
  } else
    b.cash += f.y;
  b.free_sample = (!f.home && (f.h == ADVANCE || f.h == STALL || f.h == FOOD));
  if (f.home) {
    b.band = 0;
    b.learned &= 248;
  }
  b.flags &= ~16;
  const bool pain = !f.home && f.y < 0 && !(op & UNBOUNDED);
  teach_impact(b, z, g, f, pain);
  if (f.h == EMPTY) {
    if (f.home)
      erase(b);
    return;
  }
  // Mechanical stall work on any hard stop, computed from the attempted thrust.
  if (f.h == BUMP) {
    int press = f.friction;
    f.move += press;
    if (!charge(b, press, 4, f))
      return;
  }
  if (pain)
    f.pain_bound = 1;
  // A one-transition credit record and local decaying pre/post traces.
  b.pending = f.work;
  b.delta = f.y - f.cost;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    b.priorctx[j] = f.phi[j];
  b.flags = f.mask | (f.home ? 0 : 16) | ((f.h == HARM) << 7);
#pragma unroll
  for (int d = 0; d < 8; d++)
    b.prior[d] = f.z[d];
  update_traces(b, g, op, f);
  int decay = (g[107] + 48) * 2;
#pragma unroll
  for (int d = 0; d < 2; d++) {
    int explore = pain ? f.effort[d] : f.innovation[d];
    // Protect the pre-impact eligibility against erasure on first contact.
    if (pain && decay < 160)
      decay = 160;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int n = d * 8 + j;
      z.el[n] = sat(z.el[n] * decay / 256 + explore * f.z[j] / 64);
    }
  }
  bool jam = f.h == BUMP;
  if (pain || jam || f.home)
    commit(b, g, op, 0, f);
  if (f.home)
    erase(b);
  if (!(op & NO_RELAX)) {
#pragma unroll
    for (int d = 0; d < 2; d++) {
      int old = z.brake[d];
      // A reverse jam in open side clearance also loads the longitudinal axis.
      const bool front = f.z[0] < 64 || (jam && f.effort[0] < 0 &&
                                         f.z[1] >= 48 && f.z[2] >= 48);
      const bool contact = jam || f.h == TOUCH;
      const bool press = d == 0 ? front && contact : !front && jam;
      int v = relax(old, g[d == 0 ? 99 : 151]) / 2;
      if (contact && (front == (d == 1)))
        v = 0;
      if (press || pain) {
        v = g[d == 0 ? 112 : 148] + 64;
        f.braked = 1;
      }
      z.brake[d] = sat(v);
      f.relaxed += mag(old) != mag(v);
    }
    // Asynchronous homeostasis: one randomly sampled synapse tends back to its
    // germline.
    int idx = (U(f.coin) >> 10) & 15;
    if (((U(f.coin) >> 18) & 127) < U(g[113] + 48)) {
      int drift = z.w[idx] - g[idx];
      z.w[idx] = sat(g[idx] + relax(drift, g[99]));
    }
  }
  if (!(op & (NODIFF | MEAN)) && !(b.age & 31)) {
#pragma unroll
    for (int d = 0; d < 6; d++)
      z.r[d] =
          sat(z.r[d] + (g[114 + d] * f.signal + g[120 + d] * z.stress) / 4096);
    express(z, g, f.work == 1);
  }
}
} // namespace fast
