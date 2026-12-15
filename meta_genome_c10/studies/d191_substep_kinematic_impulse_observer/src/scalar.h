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
template <class T>
inline int dot_value(const Cell &q, const T *z, const int context) {
  const int s = std::inner_product(q.v, q.v + 8, z, 0);
  return std::clamp(int(q.bias) + s / 16 + context / (128 * 128), -15000,
                    15000);
}
template <class T> inline int cv4(const Cell &q, const T *phi) {
  int sum = 0;
  for (int k = 0; k != 4; k++)
    sum += int(phi[k]) * (q.ctxv[k] * 128 + q.carry[k]);
  return sum;
}
inline int quotient(long long x, int d) {
  if (!x)
    return 0;
  auto n = (std::abs(x) - 1) / d + 1;
  return x > 0 ? int(n) : -int(n);
}
// Scalar oracle works with 64-bit numerators and arrays on the host.
template <class T>
inline int advance(T *integers, I *residue, const I *base, int cap,
                   int modulation, int denominator) {
  int scale = cap;
  bool full = true;
  int movement[4], existing[4];
  for (int k = 0; k < 4; k++) {
    movement[k] = quotient(1LL * modulation * base[k], denominator);
    existing[k] = integers[k] * 128 + residue[k];
    full &= std::abs(base[k]) == 64;
    if (movement[k] > 0)
      scale = std::min(scale, cap - existing[k]);
    if (movement[k] < 0)
      scale = std::min(scale, cap + existing[k]);
  }
  int code = 0;
  for (int k = 0; k < 4; k++) {
    int n =
        std::clamp(existing[k] + (full ? std::clamp(movement[k], -scale, scale)
                                       : movement[k]),
                   -cap, cap);
    if (n != existing[k])
      code |= 1;
    if (n / 128 != integers[k])
      code |= 2;
    if (n % 128 != residue[k])
      code |= 4;
    integers[k] = n / 128;
    residue[k] = n % 128;
  }
  return code;
}
inline void adapt(Pool &p, const I *d, int mode, int successor, Frame &r) {
  if (!p.pending)
    return;
  Cell &q = p.c[p.pending - 1];
  p.pending = 0;
  auto pred = dot_value(q, p.prior, (mode & POOL_CTX) ? 0 : cv4(q, p.priorctx));
  r.nextval = (mode & NO_BOOT) ? 0 : successor;
  r.goal = std::clamp(p.delta / 16 +
                          (std::min(63, 48 + d[102] / 2) * r.nextval) / 64,
                      -15000, 15000);
  int surprise = r.goal - pred;
  if (r.pain_bound || r.h == BUMP)
    surprise = std::min(surprise, 0);
  r.prev_injury = (p.flags & 128) != 0;
  const int rate = 49 + d[103], signal = std::clamp(surprise, -4096, 4096);
  q.bias = std::clamp(q.bias + surprise * rate / 128, -15000, 15000);
  r.credit = 0;
  if (!(mode & POOL_CTX) && p.tagged) {
    for (int slot = 0; slot < CAP; slot++) {
      if (!(p.tagged & (1u << slot)))
        continue;
      Cell &s = p.c[slot];
      r.credit |= (&q == &s ? 1 : 9);
      r.trace_len = s.ticks;
      r.positive = signal > 0;
      int predicted = cv4(s, s.basis) / (128 * 128);
      int vm = quotient(1LL * std::clamp(signal - predicted, -4096, 4096) *
                            rate * s.power,
                        4096);
      if (advance(s.ctxv, s.carry, s.basis, 15000 * 128, vm, 128) & 1)
        r.credit |= 4;
      int a = std::min(std::abs(signal), 1024);
      int cur = quotient(a * a, 1024);
      int factor = quotient(cur * cur, 1024);
      int scale = (signal > 0 ? 97 : 64);
      int m = quotient(1LL * factor * s.power * (49 + d[signal > 0 ? 20 : 105]),
                       1024 * scale);
      if (signal < 0)
        m = -m;
      for (int axis = 0; axis < 2; axis++) {
        int elig = s.eta[axis];
        if (signal <= 0) {
          int effort = quotient(s.effort[axis], s.ticks);
          if (!effort) {
            const int flag = (axis ? s.last_signs / 4 : s.last_signs) % 4;
            effort = flag == 2 ? -1 : flag;
          }
          int a = std::abs(effort);
          int size = std::clamp(a - 48 - d[28 + axis] / 2, -16, 16);
          int response = std::clamp(
              a + d[16 + axis] - (48 + d[18 + axis]) * size / 16, 1, 127);
          elig = effort == 0 ? 0 : (effort > 0 ? response : -response);
          elig = std::clamp(quotient(elig * (int(d[144 + axis]) + 49), 64),
                            -127, 127);
        }
        if (elig)
          r.credit |= 16;
        int flags = advance(s.gain[axis], s.sub[axis], s.basis, 127 * 128,
                            m * elig, 8192);
        if (flags & 1)
          r.credit |= 2;
        if (flags & 2)
          r.credit |= 32;
        if (flags & 4)
          r.subchanged = 1;
      }
    }
  }
  for (int j = 0; j < 8; j++)
    q.v[j] =
        std::clamp(q.v[j] + (signal * rate * p.prior[j]) / 4194304, -127, 127);
  if (!r.home || r.y >= 0)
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
  int issuer = p.driver;
  auto &last = p.c[issuer];
  if (p.flags & 16) {
    int residual = 0;
    for (int a : {1, 0}) {
      const int predicted = std::clamp(
          (200 * p.prior[a + 3] + 85 * (p.command[a] - last.balance[a] / 16)) /
              256,
          a ? -124 : -127, a ? 124 : 127);
      int incident = predicted > 0   ? predicted - r.z[3 + a]
                     : predicted < 0 ? r.z[3 + a] - predicted
                                     : 0;
      r.kin[a] = mode & NO_IMPULSE ? 0 : std::max(0, incident);
      residual = std::max(residual, r.kin[a]);
    }
    int velocity = 0;
    for (int j = 2; j >= 0; --j)
      velocity +=
          (std::abs(p.approach[j][1]) + std::abs(p.approach[j][0])) >> j;
    const int prior = p.learned / 8;
    r.risk = (128 + 4 * prior + velocity) * residual;
    const bool close = std::min(int(p.prior[0]), r.z[0]) <= 115;
    const int sensitivity =
        8 + int(d[156]) / 12 - (int(d[156]) < 0 && int(d[156]) % 12 != 0);
    int countdown = std::max(0, p.learned % 8 - 1);
    if (close && p.prior[3] >= 1 && r.kin[0] >= sensitivity)
      countdown = (148 + d[157]) / 25;
    r.phase = r.z[0] > 115 ? 0 : countdown;
    int gain = prior;
    if (p.flags >= 128) {
      if (!(mode & UNBOUNDED) && close && residual >= sensitivity) {
        int delta = std::min(velocity, 128) * (d[158] + 48) * residual;
        gain = std::min(31, prior + delta / 65536 + int(delta % 65536 != 0));
      }
    } else if (r.coin % 16 == 0 && residual < sensitivity &&
               std::abs(r.z[5]) > sensitivity && r.z[3] > 0)
      gain = std::max(0, prior - 1);
    r.sensitized = gain;
    p.learned = r.phase + (gain << 3);
    if (p.free_sample && close && (residual >= sensitivity || r.phase)) {
      r.shield = 1;
      p.free_sample = 0;
    }
  }
  const bool was_free = p.free_sample != 0;
  if (p.free_sample) {
    for (int a : {1, 0}) {
      int vel = r.z[3 + a];
      const int accel = 96 * vel - 75 * p.prior[3 + a];
      const int sample = 16 * p.command[a] - accel / 2;
      auto &q4 = last.balance[a];
      int diff = sample - q4;
      int limit = a == 0 ? 127 : 124;
      if (vel >= limit)
        diff = std::min(0, diff);
      else if (vel <= -limit)
        diff = std::max(0, diff);
      {
        long long square = std::min(256, diff * diff / 256);
        long long rate =
            64 + d[146 + a] + square * square * (96 + d[149 + a]) / 1536;
        diff = int((diff * std::min(1024LL, rate)) / 1024);
      }
      q4 = std::clamp(int(q4) + diff, -2032, 2032);
    }
    p.free_sample = 0;
  }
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
    int near = std::clamp(z, -32, 32) * 2, far = 0;
    if (!(mode & (OFF | LONE | REMOTE_CUT)))
      far = std::clamp(r.seen, -64, 64);
    r.phi[0] = r.active = std::abs(near);
    r.phi[1] = far;
    r.phi[2] = near;
    r.phi[3] = r.ctx = (far * near) / 64;
  }
  int quadrant = cv4(q, r.phi);
  r.value = dot_value(q, r.z, quadrant);
  adapt(p, d, mode, r.value, r);
  if (r.active) {
    if (!p.band) {
      r.entered = 1;
      p.satisfied = quadrant >= (1 + (48 + d[127]) / 8) * 16384;
      p.amp = (p.satisfied && !(mode & UNGATED)) ? 0 : 48 + d[126];
    }
    r.amp = p.amp;
    r.satisfied = p.satisfied;
  } else
    r.amp = (d[106] + 48) / 3;
  p.band = (r.active != 0);
  int result[2];
  for (int axis = 0; axis < 2; axis++) {
    auto draw = int(bits % 256);
    bits /= 256;
    int noise = (draw >= 128 ? 128 - draw : draw) * r.amp / 127;
    if (p.band) {
      if (r.entered || (mode & WHITE))
        p.noise[axis] = noise;
      noise = p.noise[axis];
    }
    r.innovation[axis] = noise;
    int tonic = std::inner_product(r.z, r.z + 8, q.w + 8 * axis, 0);
    int a = std::inner_product(r.phi, r.phi + 4, q.gain[axis], 0);
    int b = std::inner_product(r.phi, r.phi + 4, q.sub[axis], 0);
    int du = (128 * a + b) / 8192;
    r.residual += std::abs(du);
    r.pulse[axis] = du;
    r.steer[axis] = d[26 + axis] * r.active / 64 + du + noise;
    q.balance[axis] = last.balance[axis];
    int local = r.estimate[axis] = q.balance[axis] / 16;
    int reference = (mode & NO_HOLD) || (mode & RAW_CMD) ? 0 : local;
    int sum = std::clamp(tonic / 32 + r.steer[axis], -127, 127);
    if (!(mode & NO_HOLD))
      sum += local;
    r.plain[axis] = sum;
    bool opened = r.z[0] > 63 && !(p.prior[0] > 63 && sum < local);
    if (!axis && (opened || (was_free && r.z[0] >= 17 && sum >= reference)))
      q.brake[axis] = 0;
    int action = sum + (reference - sum) * q.brake[axis] / 96;
    int unloading = action;
    int speed = r.z[axis + 3];
    int sensor = axis == 0 ? 0 : (speed < 0 ? 2 : 1);
    if (axis == 0 && speed <= 0)
      speed = 0;
    if (r.z[sensor] >= (axis ? 12 : 116) || (axis && std::abs(speed) < 84))
      speed = 0;
    int separation = (axis == 0 ? 7 : 8) * r.z[sensor];
    int rate = std::clamp(std::abs(r.z[5]) - std::abs(int(p.prior[5])), 0, 64);
    int closing_speed = 2 * std::abs(speed);
    int resistance = std::max({0, -int(p.prior[5]), -r.z[5]});
    int scale = axis ? 0 : std::min(16, resistance * 2 + rate / 2);
    int projected = closing_speed * (32 + scale) / 32;
    if (!(mode & NO_PREBRAKE) && axis == 0 && speed > 0 && r.phase &&
        r.z[0] <= 63) {
      int target = 113 + d[152] / 4 - r.sensitized - 2 * q.caution;
      int bound = reference +
                  std::clamp(2 * (target - closing_speed * 25 / 32), -124, 110);
      action -= std::clamp(action - bound, 0, 512) * (48 + d[159]) / 96;
    }
    int threshold =
        146 + d[152] / 2 - 3 * q.caution - (axis ? 0 : r.sensitized / 2);
    r.caution = q.caution;
    if (!(mode & NO_PREBRAKE) && projected > threshold &&
        separation <=
            closing_speed + 54 + rate + (axis ? 0 : closing_speed / 3)) {
      int stiffness = 48 + d[axis ? 155 : 153];
      int bound = std::min(124, (projected - threshold) *
                                    (stiffness + rate + 3 * q.caution) / 144);
      int fraction = std::min(96, stiffness * 2 + 3 * q.caution);
      int target = reference + (speed > 0 ? -bound : bound);
      int difference = speed > 0 ? std::clamp(action - target, 0, 512)
                                 : std::clamp(action - target, -512, 0);
      r.prebrake[axis] = difference * fraction / 96;
      action -= r.prebrake[axis];
    }
    r.prebrake[axis] = unloading - action;
    for (int k = 2; k > 0; --k)
      p.approach[k][axis] = p.approach[k - 1][axis];
    p.approach[0][axis] = speed;
    result[axis] = p.command[axis] = action;
    r.effort[axis] = action - reference;
  }
  p.owners = w + 16 * (p.owners % 256);
  r.ux = result[0];
  r.uy = result[1];
  r.a = 1;
}
inline void zero_path(Cell &c) {
  c.power = 0;
  c.ticks = c.last_signs = 0;
  std::fill_n(c.basis, 4, 0);
  std::fill_n(c.eta, 2, 0);
  std::fill_n(c.effort, 2, 0);
}
inline void forget_path(Pool &p) {
  for (int i = 0; p.tagged; ++i)
    if (p.tagged & (1u << i)) {
      zero_path(p.c[i]);
      p.tagged -= 1u << i;
    }
}
inline void accumulate(Pool &p, const I *d, int mode, Frame &r) {
  if (mode & (POOL_CTX | INSTANT))
    forget_path(p);
  if (mode & POOL_CTX)
    return;
  unsigned mask = p.tagged | (r.active ? (1u << (r.work - 1)) : 0u);
  p.tagged = 0;
  int attenuation = 232 + (48 + d[107]) / 4;
  for (int i = 0; mask; ++i, mask /= 2) {
    if (!(mask % 2))
      continue;
    auto &s = p.c[i];
    if (!r.active || r.work != i + 1) {
      s.power = (int(s.power) * attenuation) / 256;
      if (!s.power)
        zero_path(s);
    } else {
      if (r.entered || s.ticks == 32 || s.power != 4096)
        zero_path(s);
      if (!s.ticks)
        std::copy_n(r.phi, 4, s.basis);
      for (int a = 0; a < 2; ++a) {
        if (!s.ticks || (mode & WHITE))
          s.eta[a] = (s.ticks * s.eta[a] + r.innovation[a]) / (s.ticks + 1);
        s.effort[a] += r.effort[a];
        if (r.effort[a] != 0) {
          int code = r.effort[a] > 0 ? 1 : 2;
          if (!a)
            s.last_signs = 4 * (s.last_signs / 4) + code;
          else
            s.last_signs = s.last_signs % 4 + 4 * code;
        }
      }
      s.power = 4096;
      s.ticks++;
    }
    if (s.power)
      p.tagged |= 1u << i;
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
  p.free_sample = !r.home && (r.h == STALL || r.h == ADVANCE || r.h == FOOD);
  if (r.home) {
    p.band = 0;
    p.learned -= p.learned % 8;
  }
  p.flags &= ~16;
  if (r.y < 0 && r.home == 0 && !(mode & UNBOUNDED)) {
    unsigned used = 0;
    for (int step = 0; step < 3; step++) {
      auto k = unsigned(p.owners) >> (4 * step) & 15;
      int forward = p.approach[step][0], tangent = p.approach[step][1];
      int magnitude = std::abs(tangent) + std::abs(forward);
      if (magnitude == 0 || (used & (1u << k)))
        continue;
      used |= (1u << k);
      auto &cell = p.c[k];
      int inc = quotient((48 + dna.d[154]) * (3 - step) * magnitude, 4096);
      int value = std::min(15, inc + int(cell.caution));
      r.teach += value - cell.caution;
      cell.caution = value;
    }
  } else if (r.h == TOUCH && r.coin % 8 == 0 && p.c[r.work - 1].caution)
    --p.c[r.work - 1].caution;
  if (r.home) {
    p.owners = 0;
    for (auto &pt : p.approach)
      pt[0] = pt[1] = 0;
  }
  if (r.h == EMPTY) {
    if (r.home)
      forget_path(p);
    return;
  }
  if (r.h == BUMP) {
    int tax = r.friction;
    r.move += tax;
    if (!debit(p, r, tax, 4))
      return;
  }
  auto d = dna.d;
  Cell &q = p.c[r.work - 1];
  r.pain_bound = r.y < 0 && r.home == 0 && !(mode & UNBOUNDED);
  p.pending = r.work;
  p.delta = r.y - r.cost;
  std::copy_n(r.phi, 4, p.priorctx);
  p.flags = r.mask + (r.home ? 0 : 16) + (r.h == HARM ? 128 : 0);
  std::copy_n(r.z, 8, p.prior);
  accumulate(p, d, mode, r);
  bool blocked = r.h == BUMP;
  int retain = std::max(r.pain_bound ? 160 : 0, 2 * (d[107] + 48));
  for (int j = 0; j < 2; j++) {
    int v = r.pain_bound ? r.effort[j] : r.innovation[j];
    for (int h = 0; h < 8; h++) {
      I &e = q.el[h + 8 * j];
      e = std::clamp(e * retain / 256 + v * r.z[h] / 64, -127, 127);
    }
  }
  if (r.home || r.pain_bound || blocked)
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
      const bool near =
          r.z[0] < 64 ||
          (blocked && std::min(r.z[1], r.z[2]) >= 48 && r.effort[0] < 0);
      const bool touched = r.h == TOUCH || blocked;
      int after = fade(before, d[j ? 151 : 99]) / 2;
      if (touched && ((j && near) || (!j && !near)))
        after = 0;
      bool engage = j ? (blocked && !near) : (touched && near);
      if (r.pain_bound || engage) {
        after = (j ? d[148] : d[112]) + 64;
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
