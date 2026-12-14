#pragma once
#include "wire.h"
#include <algorithm>
#include <cstdlib>
#include <numeric>
namespace ref {
inline void birth(Pool &p) {
  p = {};
  p.cash = START;
  p.alive = p.n = 1;
  p.yolk = YOLK;
}
inline bool debit(Pool &p, Frame &r, int cost, int how) {
  r.cost += cost;
  p.cash -= cost;
  if (p.cash > 0)
    return true;
  r.died = how;
  return false;
}
inline void phenotype(Cell &q, const I *dna, bool keep) {
  int levels[6];
  for (int i = 0; i < 6; i++) {
    int dot = std::inner_product(q.r, q.r + 6, dna + 50 + i * 6, 0);
    levels[i] = std::clamp(dna[86 + i] + dot / 48, -127, 127);
  }
  q.motor = std::clamp(16 + q.r[0] + levels[0], int(keep), 96);
  q.hold = std::clamp(18 + levels[1] / 3, 0, 48);
  q.write = std::clamp(60 + levels[2], 4, 126);
  q.tag = std::clamp(levels[3] + q.r[3] + 127, 0, 254);
  q.rec = std::clamp(levels[4] + q.r[4] + 127, 0, 254);
  q.conn = levels[5];
}
inline bool open(const Pool &p, const Cell &q) {
  return q.wrote != 0 && p.age <= q.wrote + 4 + q.hold * q.hold / 5;
}
inline int fade(int x, int control) {
  int a = std::abs(x);
  int reduced = std::max(0, a - 1 - (control + 48) * a / 512);
  return x > 0 ? reduced : -reduced;
}
inline int potential(const Cell &q, const int *z, const int *fields) {
  int s = std::inner_product(q.v, q.v + 8, z, 0);
  return std::clamp(q.bias + s / 16 +
                        std::inner_product(q.ctxv, q.ctxv + 3, fields, 0) / 128,
                    -15000, 15000);
}
inline void adapt(Pool &p, const I *d, int mode, int future, Frame &r) {
  if (p.pending == 0)
    return;
  Cell &q = p.c[p.pending - 1];
  p.pending = 0;
  int c = mode & POOL_CTX
              ? 0
              : std::inner_product(p.priorctx, p.priorctx + 3, q.ctxv, 0);
  int s = std::inner_product(q.v, q.v + 8, p.prior, 0);
  int pred = std::clamp(q.bias + s / 16 + c / 128, -15000, 15000);
  if (!(mode & NO_BOOT))
    r.nextval = future;
  else
    r.nextval = 0;
  int discount = std::clamp(48 + d[102] / 2, 0, 63);
  r.goal = std::clamp(p.delta / 16 + discount * r.nextval / 64, -15000, 15000);
  int surprise = r.goal - pred;
  if (r.pain_bound || r.stuck)
    surprise = std::min(0, surprise);
  int rate = 49 + d[103], signal = std::clamp(surprise, -4096, 4096);
  int mod = rate * surprise;
  q.bias = std::clamp(q.bias + mod / 128, -15000, 15000);
  r.credit = 0;
  if (!(mode & POOL_CTX) && p.tagged) {
    for (int i = 0; i < CAP; i++)
      if ((p.tagged >> i) & 1) {
        Cell &sink = p.c[i];
        r.credit |= 1;
        if (&sink != &q)
          r.credit |= 8;
        for (int k = 0; k < 3; k++) {
          long long acc =
              (1LL * signal * sink.ctx_el[k] * rate) / 256 + sink.carry[k];
          int v = std::clamp(int(sink.ctxv[k] + acc / 8192), -15000, 15000);
          if (sink.ctxv[k] != v)
            r.credit |= 4;
          sink.ctxv[k] = v;
          sink.carry[k] = acc % 8192;
        }
        int intensity = std::min(std::abs(signal), 1024);
        int curve = (intensity * intensity / 1024) *
                    (49 + d[signal < 0 ? 105 : 20]) / 64;
        for (int axis = 0; axis < 2; axis++)
          for (int k = 0; k < 3; k++) {
            int e = sink.tr[axis][k];
            if (e != 0)
              r.credit |= 16;
            int change = ((signal < 0 ? -curve : curve) * e) / 131072;
            auto &out = sink.gain[axis][k];
            int target = std::clamp(out + change, -127, 127);
            if (target != out)
              r.credit |= 2;
            out = target;
            if (k == 1) {
              int sign = (sink.ctx_el[1] > 0) - (sink.ctx_el[1] < 0);
              sink.common[axis] =
                  std::clamp(int(sink.common[axis]) + change * sign, -127, 127);
            }
          }
      }
  }
  for (int j = 0; j < 8; j++)
    q.v[j] =
        std::clamp(q.v[j] + (signal * rate * p.prior[j]) / 4194304, -127, 127);
  for (int i = 0; i < 16; i++)
    q.w[i] = std::clamp(q.w[i] + (signal * (d[104] + 49) * q.el[i]) / 1048576,
                        -127, 127);
  for (int j = 0; j < 4; j++) {
    auto &e = q.e[j];
    if (e.id && (p.flags & (1 << j)))
      e.w = std::clamp(e.w + (surprise > 0) - (surprise < 0), 0, 63);
  }
  q.stress = std::min(255, 7 * q.stress / 8 + std::abs(signal) / 32);
  r.changed = 1;
  r.paidtd = surprise;
}
inline void cleanup(Pool &p, const I *d, int mode, Frame &r) {
  if ((mode & LONE) || p.n < 2)
    return;
  int k = p.cursor;
  p.cursor = (k + 1) % CAP;
  if (!(p.alive & (1u << k)))
    return;
  auto &q = p.c[k];
  if (k && !(mode & KEEP_CELL) && !open(p, q) &&
      p.age > q.last + 76 + d[100] + q.hold) {
    for (int a = 0; a < CAP; a++) {
      for (auto &e : p.c[a].e)
        if (e.id && (k == a || e.id == k + 1)) {
          e = {};
          p.edges--;
          r.snip++;
        }
    }
    p.alive -= 1u << k;
    p.tagged &= ~(1u << k);
    q = Cell{};
    --p.n;
    r.removed = k + 1;
  } else if (!(mode & KEEP_EDGE)) {
    for (auto &e : q.e)
      if (e.id) {
        if (open(p, p.c[e.id - 1]))
          e.idle = 0;
        else {
          e.idle += 1;
          if (e.idle > 3 + (48 + d[101]) / 16) {
            e = {};
            --p.edges;
            ++r.snip;
          }
        }
      }
  }
}
inline void init(Pool &p, const I *d, int mode, const Frame &r) {
  if (!p.ready) {
    auto &q = p.c[0];
    std::copy_n(r.z, 8, q.mu);
    std::copy_n(d + 32, 6, q.r);
    std::copy_n(d, 16, q.w);
    phenotype(q, d, true);
    p.ready = 1;
  }
  if ((mode & MEAN) && !p.folded) {
    int total[6]{};
    for (int j = 0; j < CAP; j++)
      if (p.alive & (1u << j))
        for (int i = 0; i < 6; i++)
          total[i] += p.c[j].r[i];
    for (int j = 0; j < CAP; j++)
      if (p.alive & (1u << j)) {
        for (int i = 0; i < 6; i++)
          p.c[j].r[i] = total[i] / p.n;
        phenotype(p.c[j], d, true);
      }
    p.folded = 1;
  }
}
inline int assign(Pool &p, const I *d, int mode, Frame &r) {
  int winner = 0, high = -30000, near = 2048;
  for (U list = (mode & LONE) ? 1 : p.alive; list; list &= list - 1) {
    int i = __builtin_ctz(list);
    auto &q = p.c[i];
    if (q.motor) {
      int distance = 0;
      for (int j = 0; j < 8; j++)
        distance += std::abs(q.mu[j] - r.z[j]);
      near = std::min(distance, near);
      if (int(q.motor) - distance > high) {
        winner = i;
        high = q.motor - distance;
      }
    }
  }
  p.driver = winner;
  Cell &q = p.c[winner];
  if ((mode & (STOP | LONE)) || p.n == CAP)
    return winner;
  if (r.signal && !(mode & NO_REFRACT)) {
    int prior = p.reserved;
    for (int i = 1; i < CAP; ++i)
      if ((p.alive >> i) & 1)
        prior += p.c[i].motor == 0 && p.c[i].write <= std::abs(r.signal);
    if (prior) {
      r.suppressed = 1;
      return winner;
    }
  }
  int push = d[92] + near * (48 + d[93]) / 256 +
             int(q.stress) * (48 + d[94]) / 256 +
             std::abs(r.signal) * int(d[95]) / 64;
  int threshold = (r.coin & 63) + 16 + (48 + d[96]) * p.n / 32;
  if (push <= threshold)
    return winner;
  r.milk = std::min(480, int(p.yolk));
  p.yolk -= r.milk;
  r.build = 480 - r.milk;
  if (!debit(p, r, r.build, 2))
    return -1;
  int k = 0;
  while (p.alive & (1u << k))
    ++k;
  if (r.signal)
    p.reserved = 1;
  Cell &daughter = p.c[k];
  daughter.last = p.age;
  std::copy_n(r.z, 8, daughter.mu);
  for (int j = 0; j < 16; j++)
    daughter.w[j] =
        std::clamp((q.w[j] + d[j]) / 2 +
                       ((mode & (MEAN | NODIFF))
                            ? 0
                            : std::clamp(r.z[5] * d[21] / 32, -127, 127) *
                                  d[128 + j] / 128),
                   -127, 127);
  bool identical = mode & (MEAN | NODIFF);
  for (int j = 0; j < 6; j++) {
    int offset = (r.coin >> (4 * j) & 15) - 8 + d[38 + j] +
                 d[44 + j] * std::abs(r.signal) / 64;
    daughter.r[j] = identical ? q.r[j] : std::clamp(q.r[j] + offset, -127, 127);
  }
  phenotype(daughter, d, identical);
  p.alive += 1u << k;
  p.n++;
  q.stress = q.stress / 2;
  r.child = k + 1;
  if (daughter.motor)
    p.driver = k;
  return p.driver;
}
inline bool transmit(Pool &p, const I *d, int mode, int k, Frame &r) {
  U set = (mode & LONE) ? 1 : p.alive;
  if (r.signal)
    for (U rem = set; rem; rem &= rem - 1) {
      int i = __builtin_ctz(rem);
      auto &q = p.c[i];
      if ((!q.motor || i == k) && std::abs(r.signal) >= q.write) {
        if (q.motor || !open(p, q)) {
          q.last = q.wrote = p.age;
          q.code = r.signal;
          if (!q.motor) {
            r.quietwrite++;
            r.source += 1 << i;
          }
        } else
          ++r.protected_latch;
      }
    }
  if (mode & (OFF | LONE) || p.n < 2)
    return true;
  auto &sink = p.c[k];
  int empty = -1;
  auto chem = [&](const Cell &src) {
    return (mode & FLAT) ? 64 : 127 - std::abs(src.tag - sink.rec);
  };
  auto permitted = [&](const Cell &src) {
    return open(p, src) && (!(mode & MUTE) || src.motor);
  };
  int maximum = -1000, chosen = -1;
  set ^= 1u << k;
  for (int j = 0; j < 4; j++) {
    auto &e = sink.e[j];
    if (!e.id) {
      empty = j;
      continue;
    }
    set &= ~(1u << (e.id - 1));
    auto &src = p.c[e.id - 1];
    if (permitted(src) && sink.conn + e.w + chem(src) >= d[98]) {
      int val = src.code * d[108 + j] / 32;
      if (val) {
        e.idle = 0;
        r.signals[j] = val;
        r.origin[j] = e.id;
        if (chem(src) + std::abs(val) > maximum) {
          chosen = j;
          maximum = chem(src) + std::abs(val);
        }
      }
    }
  }
  int total = 0;
  for (int j = 0; j < 4; j++)
    if (r.origin[j] && (!(mode & ONE) || chosen == j)) {
      r.mask += 1 << j;
      total += r.signals[j];
      r.quiet += p.c[r.origin[j] - 1].motor == 0;
    }
  r.seen = std::clamp(total, -127, 127);
  r.dual = (r.mask & (r.mask - 1)) != 0;
  if (empty < 0)
    return true;
  int highest = d[97] + 32, which = 0;
  while (set) {
    int i = __builtin_ctz(set);
    set &= set - 1;
    if (permitted(p.c[i])) {
      int strength = sink.conn + chem(p.c[i]);
      if (strength > highest) {
        highest = strength;
        which = i + 1;
      }
    }
  }
  if (which) {
    r.wire = 60;
    if (!debit(p, r, 60, 3))
      return false;
    sink.e[empty] = {B(which), 8, 0};
    ++p.edges;
    r.bound = which;
  }
  return true;
}
inline void begin(Pool &p, const DNA &dna, U bits, int mode, Frame &r) {
  if (p.cash <= 0)
    return;
  const I *d = dna.d;
  p.age++;
  r.t = p.age;
  r.pre = p.cash;
  r.coin = bits & 0x7fffffff;
  if (p.age >= 129)
    p.yolk = 0;
  init(p, d, mode, r);
  r.edges = p.edges;
  r.old = p.n;
  r.base = 36 + 3 * p.n + p.edges;
  if (!debit(p, r, r.base, 1))
    return;
  cleanup(p, d, mode, r);
  if (!r.start)
    return;
  auto sensory = [&](int offset) {
    return std::clamp(std::inner_product(r.z + 6, r.z + 8, d + offset, 0) / 32,
                      -127, 127);
  };
  int reading = sensory(22);
  r.signal = std::abs(reading) > 48 + d[24] ? reading : 0;
  if (!r.signal)
    p.reserved = 0;
  int w = assign(p, d, mode, r);
  if (w < 0)
    return;
  auto &q = p.c[w];
  q.last = p.age;
  r.work = w + 1;
  if (!transmit(p, d, mode, w, r))
    return;
  int z = sensory(30);
  if (!(mode & POOL_CTX) && std::abs(z) > 48 + d[25]) {
    r.phi[1] = std::clamp(z, -32, 32) * 2;
    if (!(mode & (OFF | REMOTE_CUT | LONE)))
      r.phi[0] = std::clamp(r.seen, -64, 64);
    r.ctx = r.phi[2] = (r.phi[1] * r.phi[0]) / 64;
    r.active = std::abs(r.phi[1]);
  }
  r.value = potential(q, r.z, r.phi);
  adapt(p, d, mode, r.value, r);
  int amp = std::clamp(1 + (48 + d[106]) / 3 + d[126] * std::abs(r.ctx) / 128 +
                           d[127] * q.stress / 256,
                       0, 64);
  int result[2];
  for (int axis = 0; axis < 2; axis++) {
    r.innovation[axis] = (int(bits % 256) - 128) * amp / 128;
    bits >>= 8;
    int basis = std::inner_product(r.z, r.z + 8, q.w + 8 * axis, 0);
    int residual = r.pulse[axis] =
        std::inner_product(r.phi, r.phi + 3, q.gain[axis],
                           r.active * q.common[axis]) /
        64;
    r.residual += std::abs(residual);
    result[axis] = std::clamp(basis / 32 + (d[26 + axis] * r.active) / 64 +
                                  q.brake[axis] + residual + r.innovation[axis],
                              -127, 127);
  }
  r.ux = result[0];
  r.uy = result[1];
  r.move = (std::abs(r.ux) + std::abs(r.uy) + 1) / 2;
  r.a = debit(p, r, r.move, 4);
}
inline void forget_path(Pool &p) {
  while (p.tagged) {
    auto &q = p.c[__builtin_ctz(p.tagged)];
    for (auto &row : q.tr)
      std::fill_n(row, 3, 0);
    std::fill_n(q.ctx_el, 3, 0);
    p.tagged &= p.tagged - 1;
  }
}
inline void learn(Pool &p, const DNA &dna, int mode, Frame &r) {
  if (!r.a)
    return;
  p.cash += r.y;
  if (p.cash <= 0) {
    r.died = 5;
    return;
  }
  if (r.h == EMPTY) {
    if (r.home)
      forget_path(p);
    return;
  }
  if (r.h == BUMP) {
    int tax = (r.ux * r.ux + r.uy * r.uy) / 4;
    r.move += tax;
    if (!debit(p, r, tax, 4))
      return;
  }
  auto d = dna.d;
  Cell &q = p.c[r.work - 1];
  r.pain_bound = r.y < 0 && !(mode & UNBOUNDED);
  p.pending = r.work;
  p.delta = r.y - r.cost;
  std::copy_n(r.phi, 3, p.priorctx);
  p.flags = r.mask;
  p.priorux = r.ux;
  p.prioruy = r.uy;
  std::copy_n(r.z, 8, p.prior);
  if (mode & (INSTANT | POOL_CTX))
    forget_path(p);
  if (!(mode & POOL_CTX)) {
    unsigned candidates = p.tagged;
    if (r.active)
      candidates |= 1u << (r.work - 1);
    int fraction = 232 + (d[107] + 48) / 4;
    p.tagged = 0;
    for (int i = 0; i < CAP && candidates; i++, candidates >>= 1)
      if (candidates & 1) {
        Cell &q0 = p.c[i];
        bool replace = r.active && i + 1 == r.work;
        int alive = 0;
        for (int k = 0; k < 3; k++) {
          S16 &n = q0.ctx_el[k];
          n = replace ? r.phi[k] * 128 : fraction * int(n) / 256;
          alive += n != 0;
        }
        for (int a = 0; a < 2; a++) {
          int activation = std::max(0, r.pulse[a]) * d[18 + a] / 32 +
                           r.innovation[a] + d[16 + a];
          int e = r.pain_bound ? (a ? r.uy : r.ux)
                               : std::clamp(activation, -127, 127);
          for (int k = 0; k < 3; k++) {
            S16 &n = q0.tr[a][k];
            n = replace ? 2 * e * r.phi[k] : fraction * int(n) / 256;
            alive += n != 0;
          }
        }
        if (alive)
          p.tagged += 1u << i;
      }
  }
  int retain = r.pain_bound ? 0 : 2 * (d[107] + 48);
  for (int j = 0; j < 2; j++) {
    int v = r.pain_bound ? (j ? r.uy : r.ux) : r.innovation[j];
    for (int h = 0; h < 8; h++) {
      I &e = q.el[h + 8 * j];
      e = std::clamp(e * retain / 256 + v * r.z[h] / 64, -127, 127);
    }
  }
  if (r.home || r.pain_bound || r.stuck)
    adapt(p, d, mode, 0, r);
  if (r.home)
    forget_path(p);
  if (!(mode & NO_RELAX)) {
    int choice = (r.coin / 1024) % 16;
    if (((r.coin / 262144) % 128) < 48 + d[113])
      q.w[choice] = std::clamp(
          d[choice] + fade(int(q.w[choice]) - d[choice], d[99]), -127, 127);
    for (int j = 0; j < 2; j++) {
      int before = q.brake[j];
      int after = fade(before, d[99]);
      if (r.pain_bound || r.stuck) {
        after -= (d[112] + 64) * (j ? r.uy : r.ux) / 80;
        r.braked = 1;
      }
      r.relaxed += std::abs(before) != std::abs(after);
      q.brake[j] = std::clamp(after, -127, 127);
    }
  }
  if (!(mode & (NODIFF | MEAN)) && p.age % 32 == 0) {
    for (int j = 0; j < 6; j++)
      q.r[j] = std::clamp(
          q.r[j] + (d[j + 114] * r.signal + d[j + 120] * q.stress) / 4096, -127,
          127);
    phenotype(q, d, r.work == 1);
  }
}
} // namespace ref
