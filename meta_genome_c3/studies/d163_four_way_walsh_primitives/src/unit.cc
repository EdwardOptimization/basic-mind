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
  g[12] = -18;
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
  g[20] = -48;
  g[17] = -12;
  g[19] = 32;
  g[27] = 24;
  g[126] = -6;
  for (int j = 108; j < 112; j++)
    g[j] = 32;
  g[112] = 48;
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
  OK(sizeof(Pool) == 1964 && sizeof(Cell) == 120 && sizeof(DNA) == 144,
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
  m.open(Job{1500000000, 1}, 21, 0);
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
  OK(f.soft && m.opened && f.y == 0, "compliant guard opens");
  m.x = m.lip - 10;
  m.opened = 0;
  m.vx = 226;
  f = {};
  f.ux = 126;
  m.act(f);
  OK(m.vx < 0 && f.h == HARM && f.y < 0 && !m.opened && f.fx < 0,
     "overload barrier damage and rebound");
  int cost = f.y;
  m.x = 200;
  m.vy = -230;
  m.y = m.center(m.x) - m.span;
  m.vx = 0;
  f = {};
  f.uy = -126;
  m.act(f);
  OK(f.wall && f.impact > 180 && f.fy > 0 && f.y < 0,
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
  int prior = p.c[0].w[0];
  Pool u = p;
  Frame j = q;
  fast::learn(p, a, 0, q);
  fast::learn(u, a, UNBOUNDED, j);
  fast::commit(u, a.d, UNBOUNDED, 5841, j);
  OK(q.pain_bound && q.goal < 0 && q.nextval == 0 && q.paidtd < 0 &&
         p.c[0].bias < 4245 && p.c[0].w[0] < prior && p.c[0].brake[0] < 0,
     "negative pain credit even with optimistic successor");
  OK(j.nextval == 5841 && j.goal > 0 && cost < 0,
     "unbounded intervention restores credit");
  p = {};
  fast::birth(p);
  a.d[0] = -18;
  m.open(Job{1500000001, 2}, 2, 0);
  m.wind = m.bend = m.tilt = 0;
  int escape = 0;
  for (int t = 0; t < 8; t++) {
    Frame h{};
    m.see(h);
    fast::begin(p, a, 0, STOP, h);
    m.act(h);
    fast::learn(p, a, STOP, h);
    if (m.x > 0) {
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
    m.open(Job{1500000002, 2}, key8(1500000002 + i), 0);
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
      check.open(Job{1500000250, 2}, k, (h % 2) * 24);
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
        m.open(Job{1500000250, 2}, k, stamp);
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
        int before = p.c[0].gain[1][2];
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
      s.released[h] += terminal > last && terminal != 0 && (learn & 16);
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
               cross, got, wall, learn, delta, was, p.c[0].gain[1][2],
               p.cash / CAL, p.n, action, pos, pulse);
    }
  }
  return s;
}
void contact_test() {
  Meadow m{};
  m.open(Job{1500000277, 4}, 27, 0);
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
  OK(!held.slid && held.caught && j.stuck && j.h == BUMP,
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
  a.d[21] = 32;
  a.d[92] = 16;
  a.d[93] = 0;
  a.d[94] = a.d[96] = -48;
  a.d[95] = 48;
  a.d[38] = 20;
  a.d[106] = -48;
  a.d[104] = -48;
  a.d[88] = 48;
  a.d[136] = 48;
  a.d[137] = a.d[138] = -7;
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
  OK(m.branch == 1 && f.wall && m.y >= m.center(m.x) + m.nose(m.x) && f.fy > 0,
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
  f.phi[0] = f.phi[1] = f.phi[2] = 64;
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
  OK(p.tagged == 1 && p.c[0].tr[1][2] > 1000 && p.c[0].ctx_el[0] > 1000 &&
         !p.priorctx[2],
     "12 blank ticks with driver handover preserve int16 actor and critic "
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
      for (int j = 0; j < 3; j++) {
        if (!op && reward) {
          if (sign1(n.c[0].gain[1][j]) != sign1(reward) ||
              sign1(n.c[0].ctxv[j]) != sign1(reward) || (fin.credit & 31) != 31)
            abort();
        } else if (n.c[0].gain[1][j] || n.c[0].ctxv[j])
          abort();
      }
      OK(!n.tagged && !n.c[1].gain[1][0] && !n.c[0].tr[1][2],
         "settlement on original cell, empty and cuts, terminal trace "
         "clearing");
    }
  Frame r{};
  r.seen = 121;
  r.z[7] = 105;
  fast::basis(a.d, REMOTE_CUT, r);
  OK(!r.phi[0] && !r.phi[2] && r.phi[1] == 64,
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
void switching(int first, int runs, bool gate) {
  for (int op : {0, int(MUTE), int(INSTANT)}) {
    int tails = 0, finals = 0, observed = 0, finalobs = 0, min_gap = 999,
        min_free = 999, min_delay = 999, total = 0, labels = 0;
    for (int seed = first; seed < first + runs; ++seed) {
      auto s = course(seed, probe(), op, getenv("DETAIL") != nullptr && gate);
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
#ifndef HARNESS_ONLY
int main(int argc, char **) {
  setbuf(stdout, nullptr);
  elementary();
  physics();
  trace_test();
  contact_test();
  switching(8301, 4, true);
  if (argc > 1)
    switching(91001, 256, false);
  printf("%d tests passed\n", nb);
}
#endif
