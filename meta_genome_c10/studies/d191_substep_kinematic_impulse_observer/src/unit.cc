#include "brain.h"
#include "meadow.h"
#include "pasture.h"
#include "scalar.h"
#include <algorithm>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
static int nb;
#define OK(v, label)                                                           \
  do {                                                                         \
    if (!(v)) {                                                                \
      fprintf(stderr, "FAIL %s line %d\n", label, __LINE__);                   \
      std::abort();                                                            \
    }                                                                          \
    printf("ok %d %s\n", ++nb, label);                                         \
  } while (0)
DNA probe() {
  DNA a{};
  auto g = a.d;
  g[0] = 42;
  g[9] = 18;
  g[10] = -18;
  g[12] = -17;
  g[22] = 32;
  g[31] = 32;
  g[38] = -40;
  g[44] = -36;
  g[91] = 18;
  g[92] = 16;
  g[93] = g[94] = g[96] = -48;
  g[95] = 48;
  g[97] = g[98] = -35;
  g[99] = 20;
  g[100] = g[101] = 47;
  g[102] = 30;
  g[103] = g[104] = g[106] = -48;
  g[105] = 15;
  g[107] = 48;
  g[20] = 48;
  g[17] = 22;
  g[18] = -48;
  g[19] = 0;
  g[27] = 22;
  g[29] = -8;
  g[126] = -48;
  g[127] = 2;
  for (int j = 108; j < 112; j++)
    g[j] = 32;
  g[112] = 48;
  g[144] = -48;
  g[145] = 30;
  g[113] = 22;
  return a;
}
void elementary() {
  DNA a = probe();
  Pool p{};
  fast::birth(p);
  OK(p.n == 1 && p.edges == 0 && p.cash == START && !p.c[0].wrote &&
         p.alive == 1,
     "single cold zygote");
  OK(sizeof(Pool) == 2044 && sizeof(Cell) == 124 && sizeof(DNA) == 160,
     "private layout");
  for (int j = 1; j <= 5; ++j)
    for (int d = -1; d <= 1; d++) {
      Pool z = p;
      Frame r{};
      int fee = j == 1 ? 39 : j == 2 ? 480 : j == 3 ? 60 : j == 4 ? 74 : 11520;
      z.cash = fee + d;
      bool live = fast::charge(z, fee, j, r);
      OK(live == (d > 0) && z.cash == d && r.cost == fee &&
             r.died == (d > 0 ? 0 : j),
         "metabolic boundary");
    }
  Frame q{};
  q.start = 1;
  q.z[6] = 121;
  fast::begin(p, a, 0, 0, q);
  OK(q.child == 2 && p.n == 2 && q.milk == 480 && !q.build,
     "synthesis from yolk");
  OK(!p.c[1].motor && p.c[1].wrote == 1 && width(p.c[1]) >= 35 && q.quietwrite,
     "asymmetric silent daughter");
  OK(q.bound == 2 && p.edges == 1 && q.wire == 60,
     "chemical match and synthesis rent");
  Frame t{};
  t.start = 1;
  t.z[7] = -62;
  fast::begin(p, a, 0, 0, t);
  OK(t.quiet && t.mask && t.ctx < 0 && t.work == 1 && p.c[1].code == 121,
     "quiet signal drives real motor dendrite");
  OK(t.base == 36 + 2 * 3 + 1, "living edge rent");
  t.h = EMPTY;
  Cell cell = p.c[0];
  fast::learn(p, a, 0, t);
  OK(!memcmp(&cell, &p.c[0], sizeof(cell)) && !p.pending,
     "late plate preserves memory");
  Pool y{};
  fast::birth(y);
  y.age = 128;
  Frame w{};
  w.start = 1;
  w.z[6] = 121;
  fast::begin(y, a, 0, 0, w);
  OK(y.yolk == 0 && w.build == 480 && !w.milk, "finite yolk expires");
  Frame e{};
  p.age = 540;
  p.cursor = 1;
  fast::prune(p, a.d, 0, e);
  OK(p.edges == 0 && p.n == 1 && p.alive == 1 && e.removed == 2 && e.snip == 1,
     "apoptosis cleans incident links");
  p = y;
  p.age = 300;
  p.cursor = 0;
  for (auto &l : p.c[0].e)
    if (l.id)
      l.idle = 13;
  e = {};
  fast::prune(p, a.d, 0, e);
  OK(e.snip == 1 && !p.edges && p.n == 2, "independent synapse recycling");
  p = y;
  p.age = 160;
  Frame b{};
  b.start = 1;
  b.z[7] = 66;
  fast::begin(p, a, POOL_CTX, POOL_CTX, b);
  OK(b.mask && b.ctx == 0 && b.quiet,
     "pool residual incision retains transmission");
  Pool f = y;
  Frame r{};
  r.start = 1;
  r.z[7] = 66;
  fast::begin(f, a, 0, MUTE, r);
  OK(!r.mask && !r.ctx, "mute blocks quiet projection");
  p = y;
  p.c[0].e[3] = {};
  p.edges = 0;
  p.c[1].tag = 254;
  p.c[0].rec = 0;
  b = {};
  b.start = 1;
  fast::begin(p, a, 0, 0, b);
  OK(p.edges == 0, "affinity rejection");
  Pool cold{};
  fast::birth(cold);
  Frame n{};
  n.start = 1;
  n.z[6] = 121;
  fast::begin(cold, a, 0, NODIFF, n);
  OK(n.child == 2 && cold.c[1].motor == cold.c[0].motor &&
         !memcmp(cold.c[0].r, cold.c[1].r, 6),
     "homogeneous clamp");
}
void physics() {
  Meadow m{};
  m.open(Job{2200000000, 1}, 21, 0);
  Frame f{};
  f.ux = 80;
  m.act(f);
  int vx = m.vx;
  f = {};
  m.act(f);
  OK(m.vx > 0 && m.vx < vx && m.x > vx, "mass and viscous coasting");
  m.x = m.lip - 50;
  m.vx = 90;
  m.y = m.center(m.x);
  f = {};
  m.act(f);
  OK(m.coupled && !m.opened && !f.y, "inelastic low-speed capture");
  for (int k = 0; k < 18 && !m.compress; k++) {
    Frame j{};
    j.ux = 29;
    m.act(j);
    if (j.y)
      abort();
  }
  OK(m.compress, "finite soft stroke reaches stop");
  f = {};
  m.act(f);
  OK(f.soft && m.opened && f.y == 0, "compliant guard opens");
  m.x = m.lip - 10;
  m.opened = 0;
  m.vx = 226;
  f = {};
  f.ux = 126;
  m.act(f);
  OK(f.sub0 > 0 && f.rebound && f.h == HARM && f.y < 0 && !m.opened &&
         m.x < m.lip && !f.fx,
     "overload barrier damage and rebound");
  int cost = f.y;
  m.x = 200;
  m.vy = -230;
  m.y = m.center(m.x) - m.span;
  m.vx = 0;
  f = {};
  f.uy = -126;
  m.act(f);
  OK(f.sub0 && f.impact > 180 && f.rebound && f.y < 0,
     "curved wall normal injury");
  DNA a = probe();
  Pool p{};
  fast::birth(p);
  Frame q{};
  q.start = 1;
  q.z[0] = 116;
  a.d[104] = 8;
  fast::begin(p, a, 42, 0, q);
  p.c[0].bias = 4245;
  q.y = -11520;
  q.h = HARM;
  q.stuck = 1;
  int prior = p.c[0].w[0];
  Pool u = p;
  Frame j = q;
  fast::learn(p, a, 0, q);
  fast::learn(u, a, UNBOUNDED, j);
  fast::commit(u, a.d, UNBOUNDED, 5841, j);
  OK(q.pain_bound && q.goal < 0 && q.nextval == 0 && q.paidtd < 0 &&
         p.c[0].bias < 4245 && p.c[0].w[0] < prior && p.c[0].brake[0] > 0,
     "negative pain credit even with optimistic successor");
  OK(j.nextval == 5841 && j.goal > 0 && cost < 0,
     "unbounded intervention restores credit");
  p = {};
  fast::birth(p);
  a.d[0] = -18;
  m.open(Job{2200000001, 2}, 2, 0);
  m.x = -384;
  m.wind = m.bend = m.tilt = 0;
  int escape = 0;
  for (int t = 0; t < 8; t++) {
    Frame h{};
    m.see(h);
    fast::begin(p, a, 0, STOP, h);
    m.act(h);
    fast::learn(p, a, STOP, h);
    if (m.x > -384) {
      escape = t + 1;
      break;
    }
  }
  OK(escape >= 2 && escape <= 5, "wall force inhibition escapes");
  a = probe();
  int passes = 0;
  std::set<int> lateral;
  for (int i = 0; i < 64; i++) {
    p = {};
    fast::birth(p);
    m.open(Job{2200000002, 2}, key8(2200000002 + i), 0);
    for (int t = 0; t < 88 && !m.done; t++) {
      Frame h{};
      m.see(h);
      fast::begin(p, a, rand8(i, t, 7), STOP, h);
      m.act(h);
      lateral.insert(h.uy);
      fast::learn(p, a, STOP, h);
      if (h.cross && p.n == 1) {
        ++passes;
        break;
      }
    }
  }
  printf("one motor crossed %d of 64, %zu lateral outputs\n", passes,
         lateral.size());
  OK(passes == 64 && lateral.size() > 30,
     "continuous vector generalizes across gradients");
}

struct Tests {
  int hit[4], plate[4], wall[4], released[4], read[4], live[4], paths[4],
      tail[4], keep[4], blank[4], changed[4], opposed[4], clean[4], combos[4],
      tailplate[4];
  int pass[4]{}, planned[4]{};
  int min_gap = 999, min_delay = 999, min_b = 999, min_free = 999, rules[4]{};
};
Tests course(U salt, DNA a, int op = 0, bool verbose = false) {
  Pool p{};
  fast::birth(p);
  for (auto &arr : p.c[0].gain)
    for (auto gain : arr)
      if (gain)
        abort();
  if (p.n != 1 || p.edges)
    abort();
  Tests s{};
  for (int h = 0; h < 4; h++) {
    U k = rand8(salt, h, 14);
    Meadow check{};
    for (;; k = hash8(k + 1)) {
      check.open(Job{2200000250, 2}, k, (h % 2) * 24);
      if (!h || check.permutation != s.rules[h - 1])
        break;
    }
    s.rules[h] = check.permutation;
    for (int lap = 0; lap < 24; lap++) {
      Meadow m{};

      U noise = rand8(salt, h * 32 + lap, 60);
      // Randomized balanced signs. Keep all geometry, diameter, friction,
      // amplitude, signal phase and force law at their sampled physical values.
      int pair = (lap % 4) ^ int(rand8(salt, h * 8 + lap / 4, 36) % 4);
      // Draw physical inputs from the ordinary generator in this phase,
      // stratified by sign pair. Never inject an answer or edit an event, draw,
      // or trajectory.
      for (int n = 0;; n++) {
        if (n > 400)
          abort();
        int stamp = (h % 2) * 24 + (lap % 24) + 48 * (n + lap);
        m.open(Job{2200000250, 2}, k, stamp);
        m.servo = h != 0;
        if (int(m.bv > 0) + 2 * int(m.cv > 0) == pair)
          break;
      }
      int first = -1, far = -1, near = -1, last = -1, got = 0, action = 0,
          terminal = 0, blind = 0;
      int pulse = 0, pos = 0;
      int branch = 0, seen = 0, shadow = 0, wall = 0, coin = 0, cross = -1,
          learn = 0, was = 0, delta = 0;
      int lastcue = 0, fare = 0;
      for (int t = 0; t < Meadow::WIDTH; ++t) {
        Frame f{};
        if (p.cash > 0)
          m.see(f);
        fast::begin(p, a, rand8(noise, t, 30), op, f);
        if (f.a) {
          m.drive(f);
          fast::pay(p, f);
        }
        if (!f.a)
          continue;
        if (f.mark == 1) {
          if (first < 0)
            first = t;
          far = t;
          fare++;
          if (f.quietwrite)
            lastcue = p.age;
        }
        if (f.mark == 2) {
          if (near < 0)
            near = t;
          last = t;
          pulse = f.pulse[1];
          for (int j = 0; j < 4; j++) {
            if (!(f.mask >> j & 1))
              continue;
            auto &z = p.c[f.origin[j] - 1];
            if (!z.motor && lastcue && z.wrote >= first + p.age - t &&
                z.wrote <= far + p.age - t && valid(p, z))
              shadow |= f.ctx != 0;
          }
          seen |= f.quiet && f.ctx;
        }
        if (!f.mark && far >= 0 && (f.z[6] || f.z[7] || f.ctx))
          blind++;
        m.act(f);
        if (f.cross) {
          branch = f.right ? 1 : -1;
          cross = t;
          pos = m.y - m.center(m.x);
          s.min_free = std::min(s.min_free, cross - last - 1);
        }
        if (f.lot) {
          f.y = f.claim;
          f.h = FOOD;
        }
        f.home = m.done || t + 1 == Meadow::WIDTH;
        int before = p.c[0].gain[1][3];
        fast::learn(p, a, op, f);
        if (f.lot == 2 || f.stopwall) {
          if (f.ctx || f.z[6] || f.z[7] || last < 0)
            abort();
          if (f.stopwall && (f.h != HARM || (p.cash > 0 && f.goal >= 0) ||
                             f.y >= 0 || !f.stuck))
            abort();
          if (f.stopwall)
            wall = 1;
          got = f.lot == 2;
          terminal = t;
          s.min_delay = std::min(s.min_delay, t - last - 1);
          learn = f.credit;
          was = before;
          delta = f.paidtd;
          action = f.ux;
          if (f.stopwall && (learn & 2))
            s.opposed[h]++;
        }
        if (p.cash > 0 && f.home && p.tagged)
          abort();
      }
      if (p.cash > 0)
        s.live[h]++;
      if (near >= 0 && far >= 0) {
        s.min_gap = std::min(s.min_gap, near - far - 1);
        s.min_b = std::min(s.min_b, fare);
        s.paths[h]++;
      }
      s.hit[h] += branch == 1;
      s.plate[h] += got;
      s.wall[h] += wall;
      s.clean[h] += !blind;
      s.read[h] += seen;
      s.keep[h] += shadow;
      s.released[h] += terminal > last && terminal != 0 && (learn & 1);
      s.changed[h] += got && (learn & 2);
      if (lap >= 16) {
        s.pass[h] += branch != 0;
        s.planned[h]++;
        s.tail[h] += branch == 1;
        s.tailplate[h] += got;
        if (got)
          s.combos[h] |= 1 << pair;
      }
      if (verbose)
        printf("%d.%02d bc%d goal%d branch%d read%d delay%d cross%d pay%d "
               "wall%d tr%d delta%d "
               "gain %d>%d cash%d nx%d ux%d pos%d current%d\n",
               h, lap, pair, m.correct, branch, shadow, terminal - last - 1,
               cross, got, wall, learn, delta, was, p.c[0].gain[1][3],
               p.cash / CAL, p.n, action, pos, pulse);
    }
  }
  return s;
}
void contact_test() {
  Meadow m{};
  m.open(Job{2200000277, 4}, 27, 0);
  m.servo = 0;
  m.x = m.rail;
  m.y = m.center(m.x);
  m.opened = m.caught = 1;
  m.wind = 0;
  m.kick = 170;
  m.preload = 96;
  m.depth = 52;
  Meadow held = m;
  Frame j{};
  j.ux = 127;
  held.act(j);
  OK(!held.slid && held.caught && j.stuck && j.h == HARM,
     "axial pressure cannot release shear pawl");
  Frame l{};
  l.uy = -26;
  l.ux = 35;
  held.act(l);
  OK(!l.shear && held.caught, "wrong shear stays constrained");
  Frame inputs[4]{};
  for (int r = 0; r < 4; r++) {
    m.depth = (r & 1) ? 52 : 8;
    m.preload = (r & 2) ? 96 : -96;
    m.see(inputs[r]);
  }
  bool rectangle = true;
  for (int i = 0; i < 8; i++)
    rectangle &=
        inputs[0].z[i] + inputs[3].z[i] == inputs[1].z[i] + inputs[2].z[i];
  OK(rectangle, "affine invariant z00+z11=z01+z10 rules out required +,-,-,+");
  DNA a{};
  a.d[0] = 36;
  a.d[21] = 48;
  a.d[92] = 16;
  a.d[93] = 0;
  a.d[94] = a.d[96] = -48;
  a.d[95] = 48;
  a.d[38] = 20;
  a.d[106] = -48;
  a.d[104] = -48;
  a.d[88] = 48;
  a.d[136] = 48;
  a.d[8] = 2;
  a.d[137] = a.d[138] = -8;
  Pool p{};
  fast::birth(p);
  Meadow virgin = m;
  virgin.caught = 0;
  virgin.slid = 1;
  virgin.x = 0;
  virgin.y = 0;
  Frame init{};
  virgin.see(init);
  fast::begin(p, a, 127, 0, init);
  virgin.act(init);
  init.home = 1; // separate start, independent contact samples below
  fast::learn(p, a, 0, init);
  for (int i : {0, 2}) {
    Meadow q = m;
    q.depth = 8;
    q.preload = inputs[i].z[5];
    Frame f{};
    q.see(f);
    fast::begin(p, a, 0, 0, f);
    q.act(f);
    fast::learn(p, a, 0, f);
    OK(f.child && f.shear && f.ux > 0 && !f.y,
       "touch recruits a shear specialist by signed differentiation");
  }
  OK(p.n == 3 && p.c[1].motor && p.c[2].motor,
     "common DNA develops two distinct motor daughters");
  int wins = 0;
  U active = 0;
  for (int r = 0; r < 4; r++) {
    Meadow q = m;
    q.depth = (r & 1) ? 52 : 8;
    q.preload = (r & 2) ? 96 : -96;
    Frame z{};
    q.see(z);
    Pool life = p;
    fast::begin(life, a, 0, STOP | OFF, z);
    active |= 1 << z.work;
    q.act(z);
    wins += z.shear && q.slid && !q.caught && !z.y;
  }
  OK(wins == 4 && bits8(active) == 2,
     "same 3-cell pool solves all motor contact quadrants with no synaptic "
     "shortcut");
  m.x = m.fork_x() - 350;
  m.caught = 0;
  m.slid = 1;
  m.y = m.center(m.x) + 74;
  auto other = m;
  other.correct = -m.correct;
  Frame f{}, g{};
  m.see(f);
  other.see(g);
  OK(!memcmp(f.z, g.z, sizeof(f.z)),
     "inverse outcomes invisible before physically entering fork");
  m.x = m.fork_x() + 700;
  m.crossed = 1;
  m.branch = 1;
  m.y = m.center(m.x) + 140;
  m.vy = -220;
  f = {};
  f.uy = -125;
  m.act(f);
  OK(m.branch == 1 && f.impact > 0 && m.y >= m.center(m.x) + m.nose(m.x) &&
         m.vy > -200,
     "median prevents lateral branch swap");
  m.x = m.wallx() - 12;
  m.y = m.center(m.x) + 205;
  m.correct = -1;
  m.vx = 194;
  m.vy = 0;
  f = {};
  f.ux = 100;
  m.act(f);
  OK(m.done && f.stopwall && f.h == HARM && f.y <= -108 * CAL && f.stuck &&
         m.vx == 0 && !f.claim && f.fx < 0,
     "damped blind alley has real normal impulse");
  m.branch = 0;
  m.x = 600;
  m.y = m.center(m.x) + 46;
  m.done = 0;
  f = {};
  m.see(f);
  OK(f.z[1] == (m.span - 46) / 8 && f.z[2] == (m.span + 46) / 8,
     "two local half-space distances only");
}

void trace_test() {
  DNA a = probe();
  a.d[20] = 30;
  a.d[107] = 16;
  Pool p{};
  fast::birth(p);
  p.n = 2;
  p.alive = 3;
  Frame f{};
  f.a = f.work = 1;
  f.phi[0] = f.phi[1] = f.phi[2] = f.phi[3] = 64;
  f.innovation[1] = 32;
  f.effort[1] = 48;
  f.entered = 1;
  f.active = 64;
  f.pulse[1] = 48;
  fast::learn(p, a, 0, f);
  for (int t = 0; t < 12; t++) {
    Frame q{};
    q.work = 2;
    q.a = 1;
    fast::commit(p, a.d, 0, 0, q);
    fast::learn(p, a, 0, q);
  }
  OK(p.tagged == 1 && p.c[0].power > 1000 && p.c[0].effort[1] == 48 &&
         p.c[0].eta[1] == 32 && !p.priorctx[2],
     "12 blank ticks with driver handover preserve factored actor and critic "
     "traces");
  for (int op : {0, int(INSTANT), int(POOL_CTX)})
    for (int reward : {-108 * CAL, 384 * CAL, 0}) {
      Pool n = p;
      Frame fin{};
      fin.a = 1;
      fin.work = 2;
      fin.y = reward;
      fin.home = 1;
      fin.h = reward == 0 ? EMPTY : reward > 0 ? FOOD : HARM;
      fast::commit(n, a.d, op, 0, fin);
      fast::learn(n, a, op, fin);
      for (int j = 0; j < 4; j++) {
        if (!op && reward) {
          if (sign1(n.c[0].gain[1][j]) != sign1(reward) ||
              sign1(n.c[0].ctxv[j]) != sign1(reward) || (fin.credit & 31) != 31)
            abort();
        } else if (n.c[0].gain[1][j] || n.c[0].ctxv[j])
          abort();
      }
      OK(!n.tagged && !n.c[1].gain[1][0] && !n.c[0].power,
         "settlement on original cell, empty and cuts, terminal trace "
         "clearing");
    }
  Frame r{};
  r.seen = 121;
  r.z[7] = 105;
  fast::basis(a.d, REMOTE_CUT, r);
  OK(r.phi[0] == 64 && !r.phi[1] && r.phi[2] == 64 && !r.phi[3],
     "remote ablation keeps local receptor");
  for (int op : {0, int(NO_REFRACT)}) {
    Pool n{};
    fast::birth(n);
    int count = 0;
    for (int t = 0; t < 4; t++) {
      Frame v{};
      v.start = 1;
      v.z[6] = 121;
      fast::begin(n, a, 123456, op, v);
      count += v.suppressed;
    }
    OK(op ? n.n == 5 : n.n == 2 && count == 3,
       "recruitment refractory window and matched release");
  }
  Frame x{};
  x.start = 1;
  std::fill_n(x.z, 6, 127);
  Pool z{};
  fast::birth(z);
  std::fill_n(a.d + 16, 6, 48);
  fast::begin(z, a, 42, 0, x);
  OK(!x.signal && !x.active && !x.quietwrite && z.n == 1,
     "no locomotion leakage into either beacon projection");

  std::set<int> outcomes;
  for (int k = 0; k < 24; k++) {
    int sum = 0, coeff[4]{}, mask = 0;
    for (int i = 0; i < 4; i++) {
      int v = outlet(k, i), u = (i & 1) ? 1 : -1, w = (i & 2) ? 1 : -1;
      if (label4(k, i) != v)
        abort();
      int base[4] = {1, u, w, u * w};
      for (int j = 0; j < 4; j++)
        coeff[j] += base[j] * v;
      sum = 4 * sum + (v + 3) / 2;
      mask |= 1 << ((v + 3) / 2);
    }
    if (mask != 15)
      abort();
    outcomes.insert(sum);
    for (int i = 0; i < 4; i++) {
      int u = (i & 1) ? 1 : -1, w = (i & 2) ? 1 : -1;
      if (coeff[0] + coeff[1] * u + coeff[2] * w + coeff[3] * u * w !=
          4 * outlet(k, i))
        abort();
    }
  }
  OK(outcomes.size() == 24,
     "24 bijections and 96 exact four-term reconstructions");
}

static int codeat(const Cell &q, int d, int key) {
  int b = (key & 1) ? 1 : -1, c = (key & 2) ? 1 : -1;
  return fast::af(q, d, 0) + fast::af(q, d, 1) * b + fast::af(q, d, 2) * c +
         fast::af(q, d, 3) * b * c;
}
static int codevalue(const Cell &q, int key) {
  int b = (key & 1) ? 1 : -1, c = (key & 2) ? 1 : -1;
  return fast::cf(q, 0) + fast::cf(q, 1) * b + fast::cf(q, 2) * c +
         fast::cf(q, 3) * b * c;
}
static Cell signal4(int key, int u, int eta) {
  Cell q{};
  q.basis[0] = 64;
  q.basis[1] = key & 1 ? 64 : -64;
  q.basis[2] = key & 2 ? 64 : -64;
  q.basis[3] = q.basis[1] * q.basis[2] / 64;
  q.eta[1] = eta;
  q.effort[1] = u;
  q.power = 4096;
  q.ticks = 1;
  return q;
}
void principles() {
  DNA dna = probe();
  auto d = dna.d;
  bool sign = true, zero = true, mutual = true, stable = true, small = true;
  for (int a = -48; a <= 48; a += 8)
    for (int b = -48; b <= 48; b += 4)
      for (int k = -48; k <= 48; k += 12)
        for (int v = 1; v <= 704; v++) {
          auto plus = fast::reject(v, a, b, k),
               minus = fast::reject(-v, a, b, k);
          sign &= (plus > 0 && plus == -minus);
        }
  OK(sign && fast::reject(0, 48, 48, 48) == 0,
     "signed odd effort, no half-axis dead interval");
  for (int which = 0; which < 4; which++)
    for (int j = 1; j <= 127; j++)
      for (int error : {-4096, -9, -1, 1, 12, 4096}) {
        Cell a = signal4(which, j, j), b = signal4(which, -j, -j);
        Frame x{}, y{};
        fast::credit(a, d, error, 6, x);
        fast::credit(b, d, error, 6, y);
        for (int h = 0; h < 4; h++) {
          if (which != h)
            mutual &= !codeat(a, 1, h) && !codeat(b, 1, h) &&
                      !codevalue(a, h) && !codevalue(b, h);
          else {
            zero &= codeat(a, 1, h) == -codeat(b, 1, h) &&
                    sign1(codeat(a, 1, h)) == sign1(error);
            if (mag(error) == 1)
              small &= x.subchanged && (x.credit & 2) && (x.credit & 4);
          }
        }
      }
  OK(zero, "mirrored Q7 policy updates with both TD signs and residuals");
  OK(small, "unit TD sends actor and critic sub-LSB updates");
  OK(mutual, "single-sample actor and critic leave the other three outputs "
             "exactly fixed");
  for (int key = 0; key < 4; key++) {
    Cell s = signal4(key, 23, 23);
    Frame f{};
    fast::credit(s, d, 4096, 3, f);
    if (codeat(s, 1, key) != 23 * 128)
      abort();
    s.eta[1] = 0;
    for (int i = 0; i < 256; ++i)
      fast::credit(s, d, 5000, 7, f);
    stable &= codeat(s, 1, key) == 23 * 128;
    for (int i = 0; i < 4; i++)
      if (i != key)
        stable &= codeat(s, 1, i) == 0 && codevalue(s, i) == 0;
  }
  OK(stable, "one hit pulls mean to exploratory impulse, no subsequent "
             "positive overshoot");
  for (int sgn : {-1, 1}) {
    Cell z = signal4(2, 24 * sgn, 24 * sgn);
    Frame t{};
    fast::credit(z, d, 4096, 8, t);
    for (int i = 0; i < 96; i++) {
      z.eta[1] = 0;
      fast::credit(z, d, 2048, 3, t);
      int y = codeat(z, 1, 2) / 128;
      Meadow field{};
      field.open(Job{2200001234u, 2}, 357, 0);
      field.servo = 0;
      field.wind = field.bend = field.tilt = 0;
      field.x = field.late;
      field.y = 0;
      field.vx = 256;
      field.opened = field.slid = 1;
      for (int n = 0; n < 20 && !field.crossed; n++) {
        Frame u{};
        u.ux = 127;
        u.uy = field.cue() == 2 ? y : 0;
        field.act(u);
      }
      if (!field.crossed || field.branch != sgn)
        abort();
    }
    OK(true,
       "physical inner branch stays inner under repeated correct payments");
  }
  bool cancel = true;
  for (int key = 0; key < 4; key++) {
    Cell q = signal4(key, -11, 11);
    for (int i = 0; i < 128; ++i) {
      Frame t{};
      fast::credit(q, d, 2, 1, t);
    }
    cancel &= mag(q.gain[1][0]) >= 1 && mag(q.ctxv[0]) >= 1;
  }
  OK(cancel, "both policy and critic carry tiny steps to the next integer");
  Cell hard = signal4(2, 120, 120);
  hard.gain[1][0] = 126;
  hard.ctxv[0] = 14999;
  int old = codeat(hard, 1, 1), vold = codevalue(hard, 1);
  Frame a{};
  fast::credit(hard, d, 4096, 64, a);
  OK(codeat(hard, 1, 1) == old && codevalue(hard, 1) == vold,
     "symmetric headroom at physical saturation");
  Pool p{};
  fast::birth(p);
  dna.d[126] = -40;
  Frame f{};
  f.start = 1;
  f.z[7] = 100;
  fast::begin(p, dna, 0x7f40, STOP, f);
  int noise = f.innovation[1];
  bool agree = noise != 0 && f.entered;
  for (int j = 1; j < 6; ++j) {
    Frame next{};
    next.z[7] = 100;
    next.start = 1;
    fast::begin(p, dna, j << 8, STOP, next);
    agree &= next.innovation[1] == noise && !next.entered;
  }
  OK(agree, "one local band, one coherent draw");
  Pool copy = p;
  Frame outside{};
  outside.start = 1;
  fast::begin(p, dna, 35, STOP, outside);
  Frame fresh{};
  fresh.z[7] = 100;
  fresh.start = 1;
  fast::begin(p, dna, 0xff00, STOP, fresh);
  OK(fresh.entered && fresh.innovation[1] == -noise,
     "fall and rise resample sign");
  Frame white{};
  white.z[7] = 100;
  white.start = 1;
  fast::begin(copy, dna, 0xff00, STOP | WHITE, white);
  OK(!white.entered && white.innovation[1] == -noise,
     "white bypass resamples only disturbance");
  p.band = 0;
  p.c[0].bias = -800;
  p.c[0].ctxv[0] = 4000;
  p.c[0].stress = 255;
  copy = p;
  Frame calm{}, curious{};
  calm.start = curious.start = 1;
  calm.z[7] = curious.z[7] = 100;
  fast::begin(p, dna, 0x7f00, STOP, calm);
  fast::begin(copy, dna, 0x7f00, STOP | UNGATED, curious);
  OK(calm.satisfied && !calm.amp && curious.satisfied && curious.amp &&
         curious.innovation[1],
     "positive value gates effort even under stress");
  p = {};
  fast::birth(p);
  p.n = 1;
  for (int i = 0; i < 6; i++) {
    Frame x{};
    x.active = 64;
    x.entered = !i;
    x.work = 1;
    x.phi[0] = 64;
    x.effort[1] = i < 5 ? 37 : -40;
    x.innovation[1] = 7;
    fast::update_traces(p, d, 0, x);
  }
  OK(p.c[0].effort[1] == 145 && p.c[0].ticks == 6 && p.c[0].eta[1] == 7,
     "integrated efference survives last-frame reversal");
  for (int h : {int(HARM), int(BUMP)}) {
    Pool r{};
    fast::birth(r);
    Frame z{};
    z.start = 1;
    z.z[0] = 110;
    fast::begin(r, dna, 0, STOP, z);
    r.c[0].bias = 1000;
    z.stuck = 1;
    z.h = h;
    z.y = h == HARM ? -3000 : 0;
    Pool other = r;
    Frame y = z;
    fast::learn(r, dna, STOP, z);
    fast::learn(other, dna, STOP | UNBOUNDED, y);
    if (h == HARM) {
      if (!other.pending || y.braked || !z.braked || r.pending || z.goal >= 0)
        abort();
      Frame pay{};
      fast::commit(other, d, UNBOUNDED, 5841, pay);
      OK(pay.nextval == 5841 && pay.paidtd > 0 && pay.prev_injury,
         "nonterminal overload restores bootstrap despite coincident stall");
    } else {
      OK(!memcmp(&other, &r, sizeof(Pool)) && z.braked && y.braked &&
             !other.pending && r.c[0].brake[1] > 0 && !r.c[0].brake[0],
         "ordinary stuck retains direct closure");
    }
  }
  Frame event{};
  event.seen = 64;
  event.z[7] = 70;
  fast::basis(d, 0, event);
  Cell z = signal4(3, 24, 0);
  Frame pos{}, neg{};
  int prior = codeat(z, 1, 3);
  fast::credit(z, d, 4096, 1, pos);
  fast::credit(z, d, -1600, 8, neg);
  OK(!int(pos.credit & 2) && codeat(z, 1, 3) < prior && codevalue(z, 3) < 0,
     "unexpected loss unlearns even with zero innovation");
}

// A calibration jig with the same two transducers as the online controller.
// Only free-stroke velocities and the efference copy go back to the cell.
void gauge() {
  auto dna = probe();
  for (int kind : {0, 1, 2}) {
    Meadow m{};
    m.open(Job{2200000001, 0}, 123, 0);
    m.early = 24576;
    m.late = kind == 2 ? 56000 : 9000;
    m.drag = 200;
    m.kick = 170;
    m.servo = kind != 0;
    m.shiftX = -16;
    m.shiftY = 0;
    int location = kind == 2 ? 49152 : 0;
    Pool p{};
    fast::birth(p);
    for (int j = 0; j < 12; j++) {
      m.vx = m.vy = 0;
      m.x = location;
      m.y = 0;
      Frame start{}, end{};
      m.see(start);
      start.ux = 16;
      m.act(start);
      m.see(end);
      p.free_sample = start.h == ADVANCE;
      for (int i = 0; i < 2; i++) {
        p.command[i] = i ? 0 : start.ux;
        p.prior[3 + i] = start.z[3 + i];
      }
      fast::observer(p, end, dna.d);
    }
    int eq = p.c[0].balance[0] / 16;
    m.x = location;
    Frame f{};
    f.ux = 16;
    m.drive(f);
    int h = f.equilibrium[0], before = f.force[0];
    int raw = fast::unload(f.ux, 0, 72) - h;
    int normal = fast::unload(f.ux, eq, 72) - h;
    printf("gauge %d position=%d cmd=16 estimate=%d equilibrium=%d drive=%d "
           "net_braked=%d raw_braked=%d\n",
           kind, location, eq, h, before, normal, raw);
    OK(mag(eq - h) <= 3 && mag(normal) < mag(before) &&
           (kind == 2 ? mag(raw) > mag(before) : mag(raw) < mag(before)),
       "measured inverse unloads where raw shrink can increase drive");
    OK(sign1(before) == (kind == 2 ? -1 : 1),
       "two positions reverse the same command");
    auto q = signal4(3, 0, 0);
    q.effort[0] = 16 - eq;
    fast::credit(q, dna.d, -4096, 3, f);
    OK(sign1(codeat(q, 0, 3)) == -sign1(before),
       "rejection follows static effort");
  }
  bool ok = true;
  for (int origin = -96; origin <= 96; origin += 4)
    for (int du = -127; du <= 127; ++du)
      for (int k = 16; k <= 112; k += 4) {
        int c = fast::unload(du + origin, origin, k);
        ok &=
            c - origin == fast::unload(du, 0, k) && mag(c - origin) <= mag(du);
      }
  OK(ok, "translation covariance of actuator law at the same estimated error");
  Pool p{};
  fast::birth(p);
  Frame f{};
  f.start = 1;
  f.z[0] = 112;
  f.z[1] = 82;
  f.z[2] = 116;
  f.z[7] = 100;
  dna.d[27] = 0;
  dna.d[126] = -48;
  fast::begin(p, dna, 0, STOP, f);
  fast::update_traces(p, dna.d, STOP, f);
  int u = p.c[0].effort[1];
  OK(!f.steer[1] && u == f.uy && u < 0 && f.active,
     "zero modulation still carries the full lateral effort");
  fast::credit(p.c[0], dna.d, -4096, 5, f);
  OK(fast::af(p.c[0], 1, 0) > 0,
     "negative credit reaches the zero-steer blind spot");
  Frame a{}, b{};
  a.start = b.start = 1;
  a.z[0] = b.z[0] = 53;
  Pool orig{};
  fast::birth(orig);
  orig.c[0].balance[0] = -48 * 16;
  orig.c[0].brake[0] = 72;
  Pool raw = orig;
  fast::begin(orig, dna, 0, 0, a);
  fast::begin(raw, dna, 0, RAW_CMD, b);
  OK(a.plain[0] == b.plain[0] && a.estimate[0] == b.estimate[0] &&
         a.ux != b.ux && a.effort[0] == a.ux - a.estimate[0] &&
         b.effort[0] == b.ux,
     "counterfactual keeps inverse and changes only unloading and credit "
     "frame");
  Pool iso{};
  fast::birth(iso);
  Pool alt = iso;
  Frame left{}, right{};
  left.start = right.start = 1;
  left.z[0] = right.z[0] = 63;
  right.servo = 1;
  right.equilibrium[0] = 67;
  right.px = 495;
  right.right = 1;
  right.lane = -3;
  fast::begin(iso, dna, 1234, 0, left);
  fast::begin(alt, dna, 1234, 0, right);
  OK(!memcmp(&iso, &alt, sizeof(Pool)) && left.ux == right.ux &&
         left.uy == right.uy,
     "hidden origin, geometry and answer do not enter command");
}

// Engineering-only deployment. Not used by the breeding or calibration
// programs.
DNA fixture() {
  DNA g = probe();
  g.d[12] = -20;
  g.d[27] = 26;
  return g;
}
void c7_primitives() {
  auto a = probe();
  a.d[126] = 40;
  // Establish a reinforcement for one saturated combination through credit().
  Pool p{};
  fast::birth(p);
  Frame cold{};
  fast::setup(p, a.d, cold);
  p.n = 2;
  p.edges = 1;
  p.alive = 3;
  p.age = 2;
  p.c[0].e[0] = {2, 24, 0};
  p.c[1].hold = 24;
  p.c[1].wrote = 2;
  p.c[1].last = 2;
  p.c[1].code = 64;
  p.c[1].tag = p.c[0].rec;
  Cell rewarded = signal4(3, 24, 0);
  Frame log{};
  fast::credit(rewarded, a.d, 4096, 4, log);
  for (int j = 0; j < 4; j++) {
    p.c[0].ctxv[j] = rewarded.ctxv[j];
    p.c[0].carry[j] = rewarded.carry[j];
  }
  for (int k = 0; k < 4; k++) {
    for (int bias : {-800, 0, 4000}) {
      auto base = p;
      auto &z = base.c[0];
      z.bias = bias;
      z.v[1] = bias < 0 ? -100 : 90;
      base.c[1].code = k & 1 ? 64 : -64;
      Frame f{};
      f.start = 1;
      f.z[1] = 100;
      f.z[7] = k & 2 ? 100 : -100;
      fast::begin(base, a, 0x7f7f, STOP, f);
      if (!f.entered || !f.active || f.phi[1] != base.c[1].code ||
          f.satisfied != (k == 3) || f.amp != (k == 3 ? 0 : 88) ||
          f.innovation[1] != f.amp ||
          ((k == 3 && bias == -800) && f.value >= 0))
        abort();
    }
  }
  OK(true, "solved quadrant ignores shared bias -800 and wall motion, three "
           "orthogonal unseen quadrants explore");
  auto qneg = signal4(0, 3, 1);
  for (int j = 0; j < 4; j++) {
    qneg.ctxv[j] = rewarded.ctxv[j];
    qneg.carry[j] = rewarded.carry[j];
  }
  auto v = codevalue(qneg, 3);
  fast::credit(qneg, a.d, -4000, 32, log);
  OK(codevalue(qneg, 3) == v && codevalue(qneg, 0) < 0,
     "negative TD on a different quadrant cannot re-open solved context");
  for (int s : {1, -1}) {
    Pool u{};
    fast::birth(u);
    for (int t = 0; t < 3; t++) {
      Frame f{};
      f.active = 64;
      f.work = 1;
      f.entered = t == 0;
      for (auto &j : f.phi)
        j = 64;
      f.effort[1] = (t == 0 ? -s : t == 1 ? s : 0);
      f.effort[0] = -f.effort[1];
      fast::update_traces(u, a.d, 0, f);
    }
    auto &z = u.c[0];
    int dx = fast::signed_mean(z, 0), dy = fast::signed_mean(z, 1);
    fast::credit(z, a.d, -3000, 7, log);
    OK(!z.effort[1] && !z.effort[0] && dx == -s && dy == s &&
           sign1(codeat(z, 1, 3)) == -s && sign1(codeat(z, 0, 3)) == s,
       "cancelled net effort falls back to last nonzero sign, even after a "
       "zero sample");
    Frame fresh{};
    fresh.entered = 1;
    fresh.active = 64;
    fresh.work = 1;
    fast::update_traces(u, a.d, 0, fresh);
    OK(z.last_signs == 0 && !fast::signed_mean(z, 1),
       "zero movement in a fresh band never fabricates an eligibility");
  }
  // Real approach to a lip or a shear socket, same servo offset, no oracle to
  // the policy.
  for (int socket : {0, 1}) {
    Meadow m{};
    m.open(Job{2200000098, 4}, 23, 0);
    m.tilt = m.bend = m.wind = 0;
    m.drag = 200;
    m.kick = 170;
    m.servo = 1;
    m.shiftX = 45;
    m.shiftY = 0;
    m.depth = 52;
    m.preload = 96;
    m.opened = socket;
    m.x = (socket ? m.rail : m.lip) - 89;
    m.vx = 70;
    Pool u{};
    fast::birth(u);
    u.c[0].balance[0] = 16 * 48;
    DNA g{};
    g.d[1] = 32;
    g.d[13] = 16;
    g.d[112] = 32;
    g.d[148] = -36;
    g.d[106] = -48;
    g.d[104] = -48;
    Frame f{};
    m.see(f);
    fast::begin(u, g, 0, STOP, f);
    m.drive(f);
    fast::pay(u, f);
    m.act(f);
    fast::learn(u, g, STOP, f);
    OK(f.z[0] < 64 && f.h == TOUCH && !f.y && u.c[0].brake[0] == 96 &&
           u.c[0].brake[1] == 0,
       "front first tactile stroke selectively loads axial brake");
    Frame n{};
    m.see(n);
    fast::begin(u, g, 0, STOP, n);
    m.drive(n);
    fast::pay(u, n);
    m.act(n);
    OK(n.ux == 48 && mag(n.force[0]) < 52 && n.uy == n.plain[1] && n.y == 0 &&
           (socket ? (n.shear && n.force[1] > 0) : n.payload),
       "next stroke carries inertial load or opens shear, no preload injury");
  }
  for (int h : {TOUCH, BUMP}) {
    Pool u{};
    fast::birth(u);
    Frame f{};
    f.start = 1;
    f.z[0] = 116;
    f.z[1] = 2;
    f.z[2] = 127;
    a.d[148] = 11;
    fast::begin(u, a, 0, STOP, f);
    f.h = h;
    fast::learn(u, a, STOP, f);
    Frame now{};
    now.start = 1;
    now.z[0] = 116;
    fast::begin(u, a, 0, STOP, now);
    OK(!u.c[0].brake[0] && u.c[0].brake[1] == (h == BUMP ? 75 : 0) &&
           now.ux == now.plain[0],
       "open axial feeler, side graze preserves approach speed");
  }
  for (int sign : {1, -1}) {
    // ±92 to ∓92. Unknown free plant, observation only after applying the
    // command.
    Meadow m{};
    m.open(Job{2200000098, 0}, 134, 0);
    m.servo = 1;
    m.shiftX = -92 * sign;
    m.drag = 200;
    m.kick = 170;
    m.x = m.vx = 0;
    Pool u{};
    fast::birth(u);
    u.c[0].balance[0] = sign * 92 * 16;
    Frame f{}, n{};
    m.see(f);
    f.ux = 92 * sign;
    m.act(f);
    m.see(n);
    u.free_sample = f.h == ADVANCE;
    u.command[0] = f.ux;
    fast::observer(u, n, a.d);
    printf("shift %d -> %d velocity %d estimate %d\n", 92 * sign, -92 * sign,
           n.z[3], u.c[0].balance[0] / 16);
    OK(std::abs(u.c[0].balance[0] / 16 - m.shiftX) <= 2,
       "large origin shift tracks in one identifiable free response");
    int x = sign * 92 * 16;
    int hit = fast::innovate(x, sign * 208, 48 * sign, sign * 127, 0, 0, 127);
    OK(sign * hit < 0 && sign * hit >= -92 * 16,
       "clipped velocity gives a tighter one-sided bound toward new origin");
    int good = -sign * 92 * 16;
    OK(fast::innovate(good, sign * 208, 48 * sign, sign * 127, 0, 0, 127) ==
           good,
       "clipping cannot dislodge already compatible estimate");
  }
  int worst = 0;
  for (int i = 0; i < 1024; i++) {
    int x = 0;
    for (int j = 0; j < 100; j++) {
      int command = int(hash8(i * 117 + j) % 25) - 12;
      int sensed = command * 170 / 256 / 2;
      x = fast::innovate(x, command, 0, sensed, 0, 0, 127);
      worst = std::max(worst, mag(x / 16));
    }
  }
  OK(worst <= 1,
     "small unsaturated direct-drive fluctuations stay bounded at equilibrium");
  bool monotone = true;
  for (int slow : {-48, 0, 48})
    for (int rapid : {-48, 0, 48}) {
      int last = 0;
      for (int err = 0; err <= 2032; err++) {
        int gain = fast::innovate(-err, 0, 0, 0, slow, rapid, 127) + err;
        monotone &= gain >= last && gain <= err && (err < 256 || gain == err);
        last = gain;
      }
    }
  OK(monotone,
     "innovation gain monotone and bounded over the full register domain");
}

void refinement() {
  DNA a = probe();
  auto g = a.d;
  Frame f{};
  bool monotone = true;
  for (int s = -48; s <= 48; ++s)
    for (int c = -48; c <= 48; ++c) {
      int mid = 48 + c / 2, prev = -1000;
      for (int u = 1; u <= 127; ++u) {
        int state = clip8(2 * (u - mid), -32, 32);
        int sub = (48 + s) * state / 32;
        monotone &= mid >= 24 && mid <= 72 && sub >= prev &&
                    fast::reject(u, 0, s, c) == std::clamp(u - sub, 1, 127) &&
                    fast::reject(-u, 0, s, c) == -fast::reject(u, 0, s, c) &&
                    (s != -48 || fast::reject(u, 0, s, c) == u);
        prev = sub;
      }
    }
  OK(monotone, "all inherited slopes and centers have nonnegative inhibitory "
               "response slope");
  g[145] = 15;
  for (int sign : {-1, 1}) {
    Cell q = signal4(1, sign * 72, 0);
    q.gain[1][0] = sign * 72;
    fast::credit(q, g, -4096, 96, f);
    OK(codeat(q, 1, 1) == sign * 26 * 128,
       "outer miss steps into adjacent inner range without outer ping-pong");
  }
  // Exercises actual delayed trace with no contemporaneous sensory basis.
  for (int power : {4096, 3072}) {
    Cell q = signal4(1, 24, 0);
    q.power = power;
    int high = 0;
    for (int i = 0; i < 20; ++i) {
      fast::credit(q, g, 1900, 96, f);
      high = std::max(high, codevalue(q, 1) / 256);
    }
    int paid = codevalue(q, 1) / 256;
    fast::credit(q, g, -1900, 96, f);
    int lost = codevalue(q, 1) / 256;
    printf("self prediction power=%d rate=96 drive=1900 x20 value=%d then "
           "-1900 value=%d\n",
           power, paid, lost);
    OK(high <= 1900 && paid >= 1899 && !codevalue(q, 2) &&
           lost < fast::threshold(g),
       "delayed isolated critic tracks meal, one miss unlocks this quadrant");
  }
  // Bound at maximal drive, plus repeated payments with intervening blank
  // steps.
  for (int gap : {0, 8}) {
    Cell q = signal4(3, -24, 0);
    for (int lap = 0; lap < 20; ++lap) {
      for (int j = 0; j < gap; ++j)
        fast::credit(q, g, -4, 96, f);
      fast::credit(q, g, 4096, 96, f);
    }
    int paid = codevalue(q, 3) / 256;
    for (int j = 0; j < gap; ++j)
      fast::credit(q, g, -4, 96, f);
    fast::credit(q, g, -4096, 96, f);
    int lost = codevalue(q, 3) / 256;
    printf("clip bound gap=%d drive=4096 x20 value=%d then -4096 value=%d\n",
           gap, paid, lost);
    OK(paid > 0 && paid <= 4096 &&
           (gap ? lost < fast::threshold(g) : lost >= 1023),
       "continuous delayed trace and no-gap clipping boundary distinguished");
  }
  bool clearance = true, recovery = true;
  for (int op : {0, int(RAW_CMD), int(NO_HOLD)})
    for (int proximity : {10, 53, 63, 64, 116}) {
      Pool p{};
      fast::birth(p);
      p.c[0].balance[0] = 17 * 16;
      p.c[0].brake[0] = 96;
      p.c[0].brake[1] = 31;
      p.prior[0] = 10;
      Frame r{};
      r.start = 1;
      r.z[0] = proximity;
      r.z[1] = 80;
      r.z[2] = 60;
      fast::begin(p, a, 0, STOP | op, r);
      int eq = op ? 0 : 17;
      clearance &= r.plain[0] > eq && p.c[0].brake[1] == 31 &&
                   (proximity < 64 ? (r.ux == eq && p.c[0].brake[0] == 96)
                                   : (r.ux == r.plain[0] && !p.c[0].brake[0]));
      if (proximity < 64) {
        r.h = TOUCH;
        fast::learn(p, a, STOP | op, r);
        Frame s{};
        s.start = 1;
        s.z[0] = 116;
        recovery &= p.c[0].brake[0] > 0;
        fast::begin(p, a, 0, STOP | op, s);
        recovery &= s.ux == s.plain[0] && !p.c[0].brake[0] && s.ux > eq;
      }
    }
  OK(clearance,
     "10/53/63 unload, 64/116 release on first stroke in all frames");
  OK(recovery,
     "release after real stored contact brake restores full axial output");
  bool bound = true, sub = true;
  for (int side : {-1, 1})
    for (int now = 123; now <= 127; ++now) {
      int cmd = side * 100, previous = side * 120, v = now * side;
      int sample = 16 * cmd - (256 * v - 200 * previous) * 3 / 16;
      for (int clip : {124, 127}) {
        int x = sample - side * 64;
        int got = fast::innovate(x, cmd, previous, v, 0, 0, clip);
        bound &= got == x + ((now >= clip) ? 0 : 5 * side);
        x = sample + side * 64;
        got = fast::innovate(x, cmd, previous, v, 0, 0, clip);
        sub &= got == x - 5 * side && got != sample;
      }
    }
  OK(bound, "127 axial vs 124 transverse signed clipping thresholds");
  OK(sub, "binding clipped velocities use the continuous surprise step");
}
void switching(int first, int runs, bool gate) {
  for (int op : {0, int(MUTE), int(INSTANT)}) {
    int tails = 0, finals = 0, observed = 0, finalobs = 0, min_gap = 999,
        min_free = 999, min_delay = 999, total = 0, labels = 0;
    for (int seed = first; seed < first + runs; ++seed) {
      auto s = course(seed, fixture(), op, getenv("DETAIL") != nullptr && gate);
      for (int i = 0; i < 4; i++) {
        if (i && s.rules[i - 1] == s.rules[i])
          abort();
        labels |= 1 << s.rules[i];
        tails += s.tail[i];
        observed += s.pass[i];
        if (i == 3) {
          finals += s.tail[i];
          finalobs += s.pass[i];
        }
        total += s.hit[i];
        if (gate) {
          if (!op && (s.read[i] != 24 || s.keep[i] != 24 ||
                      s.plate[i] + s.wall[i] != 24 || s.released[i] != 24 ||
                      s.live[i] != 24))
            abort();
          if (s.clean[i] != 24 || s.planned[i] != 8)
            abort();
          printf("fixture seed%d op%d segment%d map%d hit%d paid%d injured%d "
                 "read%d settled%d tail%d/%d/8\n",
                 seed, op, i, s.rules[i], s.hit[i], s.plate[i], s.wall[i],
                 s.read[i], s.released[i], s.tail[i], s.pass[i]);
        }
      }
      min_gap = std::min(min_gap, s.min_gap);
      min_free = std::min(min_free, s.min_free);
      min_delay = std::min(min_delay, s.min_delay);
    }
    printf("aggregate first=%d seeds=%d op=%d correct=%d/%d tail=%d/%d "
           "observed=%d final=%d/%d observed=%d blank=%d free=%d delayed=%d "
           "unique=%d\n",
           first, runs, op, total, runs * 96, tails, runs * 32, observed,
           finals, runs * 8, finalobs, min_gap, min_free, min_delay,
           bits8(labels));
    if (gate) {
      OK(min_gap >= 38 && min_free >= 7 && min_delay >= 7,
         "real beacon-free movement before and after near beacon");
      OK(!op ? tails * 10 >= 9 * runs * 32 && finals * 10 >= 9 * runs * 8
             : 2 * tails <= observed && 2 * finals <= finalobs,
         "delayed learning and interventions on both denominators");
    }
  }
}
void kinetic() {
  auto dna = probe();
  const I *g = dna.d;
  Pool p{};
  fast::birth(p);
  auto &z = p.c[0];
  Frame f{};
  f.z[0] = 25;
  f.z[1] = f.z[2] = 110;
  f.z[3] = 127;
  for (int h : {-92, 0, 92}) {
    int q = fast::anticipate(p, z, g, f, 0, h + 94, h);
    OK(q < h && q - h == fast::anticipate(p, z, g, f, 0, 94, 0),
       "cross hold actively and preserve shifted drive");
    OK(fast::anticipate(p, z, g, f, 0, h - 110, h) == h - 110,
       "never accelerate an already stronger antagonist");
  }
  bool free = true, retreat = true;
  for (int i = -127; i <= 127; i++) {
    f.z[0] = 116;
    f.z[3] = i;
    free &= fast::anticipate(p, z, g, f, 0, 96, 60) == 96;
    f.z[0] = 12;
    if (i <= 73)
      retreat &= fast::anticipate(p, z, g, f, 0, 96, 60) == 96;
  }
  OK(free && retreat,
     "open sprint / safe / reversing => no anticipatory torque");
  f.z[3] = 127;
  f.z[0] = 60;
  OK(fast::anticipate(p, z, g, f, 0, 96, 0) == 96, "no distant engagement");
  f.z[5] = 90;
  OK(fast::anticipate(p, z, g, f, 0, 96, 0) < 0,
     "positive load rate advances engagement");
  f.z[0] = 116;
  f.z[4] = 120;
  f.z[1] = 10;
  int left = fast::anticipate(p, z, g, f, 1, 60, 0);
  f.z[4] = -120;
  OK(fast::anticipate(p, z, g, f, 1, -60, 0) == -60, "retreat from side wall");
  std::swap(f.z[1], f.z[2]);
  OK(left < 0 && fast::anticipate(p, z, g, f, 1, -60, 0) == -left,
     "lateral antagonist mirror");
  for (int mode :
       {0, int(RAW_CMD), int(NO_HOLD), int(UNBOUNDED), int(NO_PREBRAKE)}) {
    Pool a{};
    fast::birth(a);
    a.c[0].balance[0] = 16 * 55;
    Frame n{};
    n.start = 1;
    n.z[0] = 20;
    n.z[1] = n.z[2] = 90;
    n.z[3] = 127;
    fast::begin(a, dna, 0, mode | STOP, n);
    OK(n.estimate[0] == 55 &&
           (mode == NO_PREBRAKE ? n.ux == n.plain[0] : n.ux < n.plain[0]) &&
           n.ux - (mode & (RAW_CMD | NO_HOLD) ? 0 : 55) == n.effort[0],
       "isolated hold/prebrake/TD operations");
  }
  // Same realizable state before contact, same static unloading in both
  // histories.
  Meadow m{};
  m.open(Job{2200000070, 3}, 23, 0);
  m.servo = m.wind = m.tilt = m.bend = 0;
  m.kick = 170;
  m.drag = 199;
  m.x = m.lip - 171;
  m.vx = 256;
  Frame obs{};
  m.see(obs);
  Meadow fixed = m, damped = m;
  auto u = obs;
  u.ux = 0;
  fixed.act(u);
  auto v = obs;
  v.ux = fast::anticipate(p, z, g, obs, 0, 98, 0);
  damped.act(v);
  printf("capture static velocity=%d shock=%d active velocity=%d shock=%d\n",
         u.impact, u.shock, v.impact, v.shock);
  OK(u.h == HARM && u.shock && fixed.vx < 0 && damped.coupled && !v.shock &&
         v.ux < 0,
     "passive unloading cannot cancel momentum, first-impact active "
     "deceleration");
  for (int t = 0; t < 15 && !damped.opened; ++t) {
    Frame r{};
    r.ux = 24;
    damped.act(r);
    if (r.h == HARM)
      abort();
  }
  OK(damped.opened,
     "compliant powered glide reaches and releases stop without injury");
  m.x = m.lip + m.stroke() - 104;
  m.coupled = 1;
  m.vx = 170;
  auto hard = m, soft = m;
  Frame hit{}, touch{};
  hard.act(hit);
  touch.ux = -110;
  soft.act(touch);
  OK(hit.surface == 2 && hit.payload && hit.impact > m.limit() &&
         hit.y == -hit.shock && hit.h == HARM && hard.vx < 0 &&
         touch.surface == 2 && !touch.y && soft.compress,
     "coupled mass finite stop compares momentum at same position");
  Pool motor{};
  fast::birth(motor);
  motor.c[0].el[2] = 80;
  for (int t = 0; t < 3; t++) {
    Frame s{};
    s.start = 1;
    s.z[0] = t ? 116 : 65;
    s.z[3] = t ? 0 : 114;
    fast::begin(motor, dna, 7, STOP, s);
    if (t < 2) {
      s.h = ADVANCE;
      fast::learn(motor, dna, STOP, s);
    } else {
      s.h = HARM;
      s.y = -4000;
      auto ablated = motor;
      auto alt = s;
      fast::learn(ablated, dna, UNBOUNDED | STOP, alt);
      int was = motor.c[0].el[2];
      int w = motor.c[0].w[3];
      fast::learn(motor, dna, STOP, s);
      OK(motor.c[0].caution && s.teach && motor.c[0].w[3] == w &&
             !ablated.c[0].caution && !alt.pain_bound && s.pain_bound,
         "third-stroke carry to original effector, independent nociceptive "
         "cut");
      OK(was > 0 && motor.c[0].el[2] > 0,
         "do not erase pre-impact eligibility");
      int dec = motor.c[0].caution;
      Frame quiet{};
      quiet.h = TOUCH;
      fast::teach_impact(motor, motor.c[0], g, quiet, false);
      OK(motor.c[0].caution == dec - 1, "painless contact relaxation");
    }
  }
  f = {};
  f.z[3] = 105;
  f.z[0] = 19;
  z.caution = 15;
  int trained = fast::anticipate(p, z, g, f, 0, 95, 0);
  z.caution = 0;
  OK(trained < fast::anticipate(p, z, g, f, 0, 95, 0),
     "same senses after learning dissipate more");
  Frame tail{};
  tail.home = 1;
  fast::teach_impact(motor, motor.c[0], g, tail, false);
  OK(!motor.owners && !motor.approach[2][0], "reset across flights");
}

void selectivity() {
  auto a = probe();
  auto g = a.d;
  // Nonterminal impact vs irritant at home, no apparatus field distinction.
  for (int terminal : {0, 1}) {
    Pool p{};
    fast::birth(p);
    p.tagged = 1;
    p.c[0] = signal4(2, 33, 0);
    auto &z = p.c[0];
    z.el[3] = z.el[12] = 100;
    z.w[3] = 5;
    z.w[12] = -13;
    z.caution = 3;
    p.approach[0][0] = 112;
    p.approach[1][1] = -96;
    Frame u{};
    u.a = u.work = 1;
    u.y = -108 * CAL;
    u.h = HARM;
    u.home = terminal;
    u.z[3] = u.z[4] = 80;
    u.effort[0] = u.effort[1] = 55;
    g[104] = 48;
    g[113] = -48;
    g[154] = 48;
    auto q = p;
    Frame alt = u;
    fast::learn(p, a, STOP, u);
    fast::learn(q, a, STOP | UNBOUNDED, alt);
    OK(u.changed && u.paidtd < 0 && codeat(z, 1, 2) < 0 && codevalue(z, 2) < 0,
       "route remains plastic across delayed harm");
    if (terminal) {
      OK(!u.teach && z.caution == 3 && !u.pain_bound && !u.braked,
         "home negative feedback cannot train near-field caution");
      OK(z.w[3] == 5 && z.w[12] == -13 && !memcmp(&p, &q, sizeof p),
         "irritant does not teach cruise or distinguish the pain cut");
    } else {
      OK(u.teach > 0 && z.caution > 3 && u.pain_bound && !alt.teach &&
             !alt.pain_bound,
         "same nonterminal receipt enables mechanical teaching only");
    }
  }
  Pool p{};
  fast::birth(p);
  p.approach[1][0] = 127;
  p.approach[1][1] = 112;
  auto &z = p.c[0];
  z.w[3] = 10;
  z.w[12] = -10;
  Cell before = z;
  Frame u{};
  u.h = HARM;
  u.y = -1;
  fast::teach_impact(p, z, g, u, true);
  OK(u.teach > 0 && z.caution > 0, "qualifying impulse trains caution");
  before.caution = z.caution;
  OK(!memcmp(&z, &before, sizeof z), "teaching writes no global weight byte");

  bool no_drag = true, mirror = true, threshold = true;
  for (int caution : {0, 15})
    for (int sign : {-1, 1}) {
      z.caution = caution;
      Frame s{};
      s.z[0] = 116;
      for (int gap = 0; gap <= 127; ++gap)
        for (int v = 0; v <= 124; ++v) {
          s.z[1] = s.z[2] = gap;
          s.z[4] = v * sign;
          int out = fast::anticipate(p, z, g, s, 1, 90 * sign, 0);
          if (gap >= 12 || v < 84)
            no_drag &= out == 90 * sign;
          if (gap < 12 && v >= 86)
            threshold &= out * sign < 90;
          s.z[4] *= -1;
          mirror &= fast::anticipate(p, z, g, s, 1, -90 * sign, 0) == -out;
        }
    }
  OK(no_drag,
     "all 12..127 lateral ranges and slow approaches receive zero damping");
  OK(mirror && threshold,
     "very close high speed normal must be damped symmetrically");
  a = probe();
  z.caution = 0;
  bool proportional = true;
  for (int h : {-92, 0, 92}) {
    Frame s{};
    s.z[0] = 12;
    s.z[3] = 60;
    int out = h + 95;
    for (int f = 0; f <= 90; f++) {
      s.z[5] = -f;
      int v = fast::anticipate(p, z, a.d, s, 0, h + 95, h);
      proportional &=
          v <= out && v - h == fast::anticipate(p, z, a.d, s, 0, 95, 0);
      out = v;
    }
    proportional &= out < h;
  }
  OK(proportional,
     "load-dependent braking increases monotonically about shifted hold");
  Meadow train{};
  train.open(Job{2200000070, 3}, 23, 0);
  train.kick = 170;
  train.drag = 199;
  train.servo = train.tilt = train.bend = train.wind = 0;
  train.coupled = 1;
  train.x = train.lip + train.stroke() - 45;
  train.vx = 116;
  train.fx = -21;
  Frame read{};
  train.see(read);
  auto raw = train;
  auto absent = read;
  absent.z[5] = 0;
  read.ux = fast::anticipate(p, z, a.d, read, 0, 96, 0);
  absent.ux = fast::anticipate(p, z, a.d, absent, 0, 96, 0);
  train.act(read);
  raw.act(absent);
  printf("loaded stop reaction %d entry momentum %d vs masked %d\n", read.z[5],
         read.impact, absent.impact);
  OK(!read.y && read.surface == 2 && train.compress && absent.y < 0 &&
         absent.surface == 2,
     "tactile reaction under identical coupled physics avoids an overload");
  bool relief = true;
  for (int op : {0, int(RAW_CMD), int(NO_HOLD)})
    for (int free : {0, 1})
      for (int gap : {10, 16, 17, 53, 54, 59, 63, 64, 116}) {
        Pool b{};
        fast::birth(b);
        b.free_sample = free;
        b.c[0].brake[0] = 96;
        b.prior[0] = 12;
        Frame r{};
        r.start = 1;
        r.z[0] = gap;
        r.z[1] = r.z[2] = 110;
        fast::begin(b, a, 0, op | STOP, r);
        bool expect = gap >= 64 || (gap > 16 && free);
        relief &= !b.free_sample && r.plain[0] > 0 &&
                  b.c[0].brake[0] == (expect ? 0 : 96) &&
                  r.ux == (expect ? r.plain[0] : 0);
      }
  OK(relief, "remember free movement across observer consumption, same "
             "boundary in all reference cuts");
}

void hidden_impulses() {
  DNA dna = probe();
  auto g = dna.d;
  bool bill = true, hidden = true;
  int strata = 0, quiet = 0, noisy = 0, off = 0;
  for (int seed = 0; seed < 48; seed++) {
    for (int depth = 4; depth <= 170; depth += 6) {
      Meadow m{};
      m.open(Job{2200000345u, 4}, seed, seed);
      m.coupled = 1;
      m.shroud = 1;
      m.servo = m.tilt = m.bend = m.wind = 0;
      m.vx = 186;
      m.x = m.lip + m.stroke() - depth;
      Frame f{};
      m.see(f);
      auto alt = m;
      alt.runout += 50;
      Frame r{};
      alt.see(r);
      hidden &= !memcmp(f.z, r.z, sizeof(f.z)) && f.z[0] == 58;
      f.ux = 0;
      m.act(f);
      bill &= -f.y == std::max({f.sub0 + f.pressure0, f.sub1 + f.pressure1,
                                f.sub2 + f.pressure2});
      if (!f.shock)
        continue;
      strata |= 1 << f.peak_step;
      Frame end{};
      m.see(end);
      if (f.peak_step == 2 || end.z[5])
        continue;
      ++quiet;
      Pool b{};
      b.flags = 16;
      b.free_sample = 1;
      b.prior[0] = 58;
      b.prior[3] = 93;
      b.command[0] = 0;
      b.approach[0][0] = 93;
      Pool same = b;
      Pool cut = b;
      same.flags |= 128;
      Frame labeled = end, ablated = end;
      fast::impulse_response(b, end, g, 0);
      fast::impulse_response(same, labeled, g, 0);
      fast::impulse_response(cut, ablated, g, NO_IMPULSE);
      if (end.risk != labeled.risk || !end.risk || !end.shield ||
          b.free_sample || !labeled.sensitized || !labeled.phase ||
          end.sensitized || ablated.risk || !cut.free_sample || ablated.phase ||
          end.kin[0] < 50)
        ++off;
    }
    Meadow soft{};
    soft.open(Job{2200000345u, 4}, seed, seed);
    soft.coupled = soft.shroud = 1;
    soft.x = soft.lip + 50;
    soft.servo = soft.tilt = soft.bend = soft.wind = 0;
    soft.vx = 60;
    Frame j{};
    soft.see(j);
    j.ux = 19;
    soft.act(j);
    Frame h{};
    soft.see(h);
    Pool b{};
    b.prior[0] = 58;
    b.prior[3] = 30;
    b.command[0] = 19;
    b.flags = 16;
    b.learned = 16;
    fast::impulse_response(b, h, g, 0);
    noisy += !j.y && j.gliding && mag(h.z[5]) > 65 && h.kin[0] < 8 &&
             !h.phase && h.sensitized == 1;
  }
  printf("masked stop early impacts %d errors %d compliant %d\n", quiet, off,
         noisy);
  OK(SUBSTEPS == 3 && strata == 7 && bill,
     "three impact phases, charge one physical maximum");
  OK(hidden, "changing hidden stop depth does not alter forward sensor");
  OK(quiet >= 100 && !off, "early tool recoil at zero tactile, withheld pain "
                           "score, selective inverse shield and cut");
  OK(noisy == 48,
     "safe high preload permits relaxation without a danger latch");
  Pool b{};
  Frame current{};
  current.z[0] = 58;
  current.z[3] = 65;
  int x = fast::anticipate(b, b.c[0], g, current, 0, 100, 0);
  current.phase = 3;
  current.sensitized = 12;
  int y = fast::anticipate(b, b.c[0], g, current, 0, 100, 0);
  OK(x == 100 && y < x &&
         fast::anticipate(b, b.c[0], g, current, 0, 36, -64) == y - 64,
     "internal risk regulates coupled advance relative to equilibrium");
  current.z[0] = 116;
  OK(fast::anticipate(b, b.c[0], g, current, 0, 100, 0) == 100,
     "phase cannot affect open sprint");
  Frame neutral{};
  neutral.start = 1;
  neutral.z[0] = 58;
  neutral.z[3] = 35;
  Pool prior{};
  fast::birth(prior);
  prior.prior[0] = 58;
  prior.prior[3] = 110;
  prior.flags = 16;
  prior.command[0] = 90;
  auto other = prior;
  auto fake = neutral;
  fake.shock = 99999;
  fake.surface = 4;
  fake.pressure1 = 984;
  fake.concealed = 1;
  fake.sub0 = 555;
  fake.peak_step = 2;
  fake.equilibrium[0] = -55;
  fast::begin(prior, dna, 11, STOP, neutral);
  fast::begin(other, dna, 11, STOP, fake);
  OK(!memcmp(&prior, &other, sizeof(Pool)) && neutral.ux == fake.ux &&
         neutral.uy == fake.uy && neutral.risk == fake.risk,
     "apparatus counters excluded from predecision");
}

#ifndef HARNESS_ONLY
int main(int argc, char **) {
  setbuf(stdout, nullptr);
  hidden_impulses();
  selectivity();
  kinetic();
  elementary();
  physics();
  trace_test();
  contact_test();
  principles();
  gauge();
  c7_primitives();
  refinement();
  switching(8801, 4, true);
  if (argc > 1)
    switching(98001, 256, false);
  printf("%d tests passed\n", nb);
}
#endif
