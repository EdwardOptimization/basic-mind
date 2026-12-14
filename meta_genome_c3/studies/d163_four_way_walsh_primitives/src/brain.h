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
  // A purely local receptor envelope, no simulator phase input.
  int v = transduce(g + 30, f);
  if ((op & POOL_CTX) || mag(v) <= g[25] + 48)
    return;
  int local = clip8(2 * v, -64, 64);
  int remote = (op & (LONE | REMOTE_CUT | OFF)) ? 0 : clip8(f.seen, -64, 64);
  f.phi[0] = remote;
  f.phi[1] = local;
  f.phi[2] = f.ctx = local * remote / 64;
  f.active = mag(local);
}
FN int value(const Cell &z, const Frame &f) {
  int n = 0;
#pragma unroll
  for (int j = 0; j < 3; ++j)
    n += z.ctxv[j] * f.phi[j];
  return capq(z.bias + dot8(z.v, f) / 16 + n / 128);
}
FN int relax(int w, int g) {
  int n = 1 + mag(w) * (g + 48) / 512;
  return w > 0 ? (w > n ? w - n : 0) : (w < -n ? w + n : 0);
}
// The mask is a sparse set of LOCAL eligibility traces, including former
// drivers.
FN void erase(Pool &b) {
  for (U m = b.tagged; m; m &= m - 1) {
    Cell &z = b.c[lowbit(m)];
#pragma unroll
    for (int j = 0; j < 3; ++j)
      z.ctx_el[j] = z.tr[0][j] = z.tr[1][j] = 0;
  }
  b.tagged = 0;
}
FN void update_traces(Pool &b, const I *g, int op, const Frame &f, bool pain) {
  if (op & (POOL_CTX | INSTANT))
    erase(b);
  if (op & POOL_CTX)
    return;
  if (f.active)
    b.tagged |= 1u << (f.work - 1);
  int decay = 232 + (g[107] + 48) / 4;
  for (U m = b.tagged; m; m &= m - 1) {
    int i = lowbit(m);
    Cell &q = b.c[i];
    bool fresh = f.active && i == f.work - 1;
    int any = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int v = f.phi[j];
      q.ctx_el[j] = fresh ? 128 * v : int(q.ctx_el[j]) * decay / 256;
      any |= q.ctx_el[j];
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        int u = d ? f.uy : f.ux;
        // A signed basal eligibility and a rectified postsynaptic current.
        // Both coefficients are mutable. No lane or target coordinates.
        int e =
            sat(g[16 + d] + g[18 + d] * (f.pulse[d] > 0 ? f.pulse[d] : 0) / 32 +
                f.innovation[d]);
        if (pain)
          e = u;
        q.tr[d][j] = fresh ? 2 * v * e : int(q.tr[d][j]) * decay / 256;
        any |= q.tr[d][j];
      }
    }
    if (!any)
      b.tagged &= ~(1u << i);
  }
}
FN int increment(int drive, int trace, int rate, S16 &carry, int den) {
  // Product up to 4096*30000. Split the multiply to keep intermediate values
  // signed-32.
  int n = drive * trace;
  int q = (n / 256) * rate + ((n % 256) * rate) / 256 + carry;
  carry = q % den;
  return q / den;
}
FN void commit(Pool &b, const I *g, int op, int next, Frame &f) {
  if (!b.pending)
    return;
  Cell &z = b.c[b.pending - 1];
  b.pending = 0;
  int context = 0;
  if (!(op & POOL_CTX)) {
#pragma unroll
    for (int j = 0; j < 3; ++j)
      context += z.ctxv[j] * b.priorctx[j];
  }
  int v = 0;
#pragma unroll
  for (int d = 0; d < 8; d++)
    v += z.v[d] * b.prior[d];
  int estimate = capq(z.bias + v / 16 + context / 128);
  f.nextval = op & NO_BOOT ? 0 : next;
  f.goal = capq(b.delta / 16 + f.nextval * clip8(48 + g[102] / 2, 0, 63) / 64);
  int error = f.goal - estimate;
  if ((f.pain_bound || f.stuck) && error > 0)
    error = 0;
  f.paidtd = error;
  int drive = clip8(error, -4096, 4096);
  int rate = (g[103] + 49);
  z.bias = capq(z.bias + error * rate / 128);
  // No gate on instantaneous phi. All locally tagged cells receive this TD
  // pulse, even if another motor has taken control since the causal steering
  // impulse.
  f.credit = 0;
  for (U m = (op & POOL_CTX) ? 0u : b.tagged; m; m &= m - 1) {
    int i = lowbit(m);
    Cell &q = b.c[i];
    f.credit |= 1 | (&q != &z ? 8 : 0);
    // Local signed TD modulation. Potentiation and depression have
    // independent DNA rates. No branches on landmark, law, food or lane.
    int a = clip8(drive, -1024, 1024);
    int strength = (a < 0 ? g[105] : g[20]) + 49;
    int mod = (a * mag(a) / 1024) * strength / 64;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int old = q.ctxv[j];
      q.ctxv[j] =
          capq(old + increment(drive, q.ctx_el[j], rate, q.carry[j], 8192));
      if (old != q.ctxv[j])
        f.credit |= 4;
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        int e = q.tr[d][j];
        if (e)
          f.credit |= 16;
        int delta = mod * e / 131072;
        int prev = q.gain[d][j];
        q.gain[d][j] = sat(prev + delta);
        if (q.gain[d][j] != prev)
          f.credit |= 2;
        if (j == 1)
          q.common[d] = sat(q.common[d] + delta * sign1(q.ctx_el[j]));
      }
    }
  }
#pragma unroll
  for (int d = 0; d < 8; d++)
    z.v[d] = sat(z.v[d] + drive * b.prior[d] * rate / 4194304);
#pragma unroll
  for (int d = 0; d < 2; d++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int n = d * 8 + j;
      int w = z.w[n] + drive * z.el[n] * (g[104] + 49) / 1048576;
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
  f.value = value(z, f);
  commit(b, g, op, f.value, f);
  int amp = clip8(1 + (g[106] + 48) / 3 + g[126] * mag(f.ctx) / 128 +
                      g[127] * z.stress / 256,
                  0, 64);
#pragma unroll
  for (int d = 0; d < 2; d++) {
    int impulse = (int(coin >> (d * 8) & 255) - 128) * amp / 128;
    f.innovation[d] = impulse;
    int raw = z.common[d] * f.active;
#pragma unroll
    for (int j = 0; j < 3; ++j)
      raw += z.gain[d][j] * f.phi[j];
    int du = f.pulse[d] = raw / 64;
    int bias = g[26 + d] * f.active / 64;
    int force =
        sat(dot8(z.w + d * 8, f) / 32 + bias + du + impulse + z.brake[d]);
    f.residual += mag(du);
    if (!d)
      f.ux = force;
    else
      f.uy = force;
  }
  f.move = (mag(f.ux) + mag(f.uy) + 1) / 2;
  if (!charge(b, f.move, 4, f))
    return;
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
  if (f.h == EMPTY) {
    if (f.home)
      erase(b);
    return;
  }
  // Mechanical stall work on any hard stop, computed from the attempted thrust.
  if (f.h == BUMP) {
    int press = (f.ux * f.ux + f.uy * f.uy) / 4;
    f.move += press;
    if (!charge(b, press, 4, f))
      return;
  }
  bool pain = f.y < 0 && !(op & UNBOUNDED);
  if (pain)
    f.pain_bound = 1;
  // A one-transition credit record and local decaying pre/post traces.
  b.pending = f.work;
  b.priorux = f.ux;
  b.prioruy = f.uy;
  b.delta = f.y - f.cost;
#pragma unroll
  for (int j = 0; j < 3; ++j)
    b.priorctx[j] = f.phi[j];
  b.flags = f.mask;
#pragma unroll
  for (int d = 0; d < 8; d++)
    b.prior[d] = f.z[d];
  update_traces(b, g, op, f, pain);
  int decay = (g[107] + 48) * 2;
#pragma unroll
  for (int d = 0; d < 2; d++) {
    int explore = pain ? (d ? f.uy : f.ux) : f.innovation[d];
    if (pain)
      decay = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int n = d * 8 + j;
      z.el[n] = sat(z.el[n] * decay / 256 + explore * f.z[j] / 64);
    }
  }
  if (pain || f.stuck || f.home)
    commit(b, g, op, 0, f);
  if (f.home)
    erase(b);
  if (!(op & NO_RELAX)) {
#pragma unroll
    for (int d = 0; d < 2; d++) {
      int old = z.brake[d], u = d ? f.uy : f.ux;
      int v = relax(old, g[99]);
      if (f.stuck || pain) {
        v -= u * (g[112] + 64) / 80;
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
