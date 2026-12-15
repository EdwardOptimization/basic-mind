#pragma once
#include "wire.h"
// Factoradic decoding lives entirely in the apparatus. Outputs are signed
// channel centers.
FN int outlet(int map, int pair) {
  int a = map / 6, b = (map / 2) % 3;
  b += b >= a;
  int low = (a != 0 && b != 0) ? 0 : (a != 1 && b != 1) ? 1 : 2;
  int high = 6 - a - b - low;
  int d = pair == 0 ? a : pair == 1 ? b : ((pair - 2) ^ (map & 1)) ? high : low;
  return 2 * d - 3;
}
// Coordinates, velocity and geometry in 1/256. The generic integrator knows
// surfaces and impulses. Only local range/tactile transducers reach the body.
template <class Land> struct Motion {
  // Stroke microgeometry and a shield over the internal stop. These are
  // apparatus state. The cuff is loaded only on the forward glide.
  int runout, shroud, cuff, glide;
  FN void mechanics(U rnd) {
    runout = int(rnd % 79) - 39;
    shroud = int((rnd >> 9) & 1);
    cuff = 156 + int((rnd >> 10) & 63);
  }
  int servo, shiftX, shiftY, compress, coupled;
  // Effective mass rises from 1 to 3/2 on capturing the moving shoe.
  FN int stroke() const {
    return 384 + runout + 32 * (static_cast<const Land *>(this)->kick & 3);
  }
  FN int limit() const {
    return 150 + 4 * (static_cast<const Land *>(this)->drag & 7);
  }
  int x, y, vx, vy, fx, fy, done, fed, opened, crossed, branch, caught, slid;
  FN int fork_x() const { return static_cast<const Land *>(this)->late + 3328; }
  FN int nose(int p) const { return clip8((p - fork_x()) / 8 + 6, 6, 26); }
  FN void reset() {
    runout = shroud = glide = 0;
    cuff = 160;
    servo = shiftX = shiftY = compress = coupled = 0;
    x = y = vx = vy = fx = fy = done = fed = opened = crossed = branch =
        caught = slid = 0;
  }
  FN int cue() const {
    const auto &e = *static_cast<const Land *>(this);
    if (!e.onset)
      return 0;
    return x >= e.onset && x < e.onset + e.band
               ? 1
               : (x >= e.late && x < e.late + 1280 ? 2 : 0);
  }
  FN bool disk(int cx, int cy, int r) const {
    int a = x - cx, b = y - cy;
    return a * a + b * b <= r * r;
  }
  FN void see(Frame &f) const {
    const Land &e = *static_cast<const Land *>(this);
    f.start = 1 - done;
    if (done)
      return;
    f.mark = cue();
    f.price = e.zone(x);
    int off = y - e.center(x), half = e.radius(x);
    int hi = half, lo = -half;
    int clear = 116;
    if (e.lip && !opened)
      clear = coupled && shroud
                  ? 58
                  : clip8((e.lip + (coupled ? stroke() : 0) - x) / 7, 10, 116);
    else if (e.rail && !slid)
      clear = clip8((e.rail - x) / 7, 10, 116);
    if (branch) {
      lo = (branch - 1) * e.offset + nose(x);
      hi = (branch + 1) * e.offset - nose(x);
      // A stop is observable only locally, long after commitment to a lane.
      if (branch != e.correct && e.wallx() - x < 192)
        clear = clip8((e.wallx() - x) / 2, 8, 116);
    }
    // The axial feeler bottoms out at one of two depths on a sliding socket.
    // The independent transverse feeler measures signed preload while caught.
    f.z[0] = caught ? e.depth : clear;
    f.z[1] = clip8((hi - off) / 8, 0, 127);
    f.z[2] = clip8((off - lo) / 8, 0, 127);
    f.z[3] = sat(vx / 2);
    f.z[4] = sat(vy / 2);
    f.z[5] = caught ? e.preload : sat((fx + fy - (glide ? cuff : 0)) / 2);
    int a = f.mark == 1 ? e.bv : f.mark == 2 ? e.cv : 0;
    f.z[6] = (a * (f.mark == 2 ? -e.sina : e.cosa)) / 128;
    f.z[7] = (a * (f.mark == 2 ? e.cosa : e.sina)) / 128;
  }
  // Static equilibrium H=(q-q0)/s. Viscous load is integrated separately.
  // Only aggregate expenditures flow to the learner. The zero-brake comparison
  // is a passive instrument with both velocity and position held fixed.
  FN void drive(Frame &f) const {
    f.servo = servo;
    f.equilibrium[0] = servo ? shiftX + x / 1024 : 0;
    f.equilibrium[1] = servo ? shiftY + y / 256 : 0;
    f.excess = f.wrong = f.trials = 0;
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      int cmd = d ? f.uy : f.ux;
      int active = f.force[d] = cmd - f.equilibrium[d];
      if (servo && cmd != f.plain[d]) {
        ++f.trials;
        int rise = mag(active) - mag(f.plain[d] - f.equilibrium[d]);
        if (rise > 0) {
          ++f.wrong;
          f.excess += rise;
        }
      }
    }
    f.traction = (mag(f.force[0]) + mag(f.force[1]) + 1) / 2;
  }
  FN void act(Frame &f) {
    drive(f);
    const Land &e = *static_cast<const Land *>(this);
    const bool may_open = compress, may_slide = caught;
    const int ox = x, oy = y;
    int rvx = 0, rvy = 0, rx = 0, ry = 0;
    f.concealed = shroud;
    int peak = -1, strongest = -1;
    // Three equal subframes per command. 704 approximates the third-root
    // damping split about drag=192. Carry signed Q remainders for this tick.
#pragma unroll 1
    for (int sub = 0; sub < SUBSTEPS; ++sub) {
      if (done)
        break;
      const int ax = f.ux - (servo ? shiftX + x / 1024 : 0);
      const int ay = f.uy - (servo ? shiftY + y / 256 : 0);
      int push = ax * e.kick;
      int sx = rvx + (e.drag - 256) * vx + (coupled ? 2 * push / 3 : push) -
               (coupled ? 6 * vx : 0);
      int sy = rvy + (e.drag - 256) * vy + ay * e.kick + 256 * e.drift(x);
      vx = clip8(vx + sx / 704, -256, 256);
      vy = clip8(vy + sy / 704, -248, 248);
      rvx = sx % 704;
      rvy = sy % 704;
      rx += vx;
      ry += vy;
      x += rx / 3;
      y += ry / 3;
      rx %= 3;
      ry %= 3;
      int wall = 0, surface = 0, load = 0, transverse = 0;
      fx = fy = glide = 0;
      if (x < -384) {
        load = -vx;
        x = -384;
        fx = -vx - vx / 4;
        vx += fx;
        wall = 1;
      }
      int pressure = 0;
      int shock = 0;
      // Compression after a completed stroke. No release until the drive drops.
      if (compress) {
        pressure = clip8(ax - 52, 0, 512);
        fx = -vx;
        vx = 0;
        x = e.lip + stroke();
        wall = 1;
        if (!pressure && may_open) {
          opened = f.soft = 1;
          coupled = compress = 0;
        }
      } else if (coupled) {
        f.payload = 1;
        wall = 1;
        if (x >= e.lip + stroke()) {
          surface = 2;
          load = 3 * vx / 2;
          shock = clip8(load - limit(), 0, 512);
          x = e.lip + stroke() - (shock > 0);
          // The workpiece stop is outside the taxel. Mechanical
          // recoil is retained, not converted into a cutaneous pulse.
          fx = 0;
          vx = shock ? -vx / 4 : 0;
          compress = !shock;
        } else if (x < e.lip) {
          x = e.lip;
          fx = -vx;
          vx = 0;
        } else {
          // Differential reaction against the extra load, sensed next stroke.
          // Payload motion in the free part of the slide is not a hard stop.
          // Inertia changes, the spindle feels the load, a new collision is
          // reported only at a boundary.
          wall = 0;
          glide = vx > 0;
          fx = -(ax * e.kick) / 768;
        }
      } else if (e.lip && !opened && x >= e.lip) {
        load = vx;
        surface = 1;
        shock = clip8(load - limit(), 0, 512);
        wall = 1;
        if (shock) {
          x = e.lip - 1;
          fx = -vx - vx / 3;
        } else {
          // Perfectly inelastic capture. Integrate the fractional post-impact
          // displacement with the same mass ratio as the incoming velocity.
          x = e.lip + 2 * (x - e.lip) / 3;
          fx = 2 * vx / 3 - vx;
          coupled = 1;
        }
        vx += fx;
      }
      if (e.rail && !slid && !caught && x >= e.rail && vx > limit()) {
        surface = 3;
        load = vx;
        shock = load - limit();
        x = e.rail - 1;
        fx = -vx - vx / 3;
        vx += fx;
        wall = 1;
      } else if (e.rail && !slid && (caught || x >= e.rail)) {
        int direction = sign1(e.preload) * sign1(e.depth - 30);
        int slip = vy * direction;
        if (caught)
          pressure = clip8(ax - 84, 0, 512);
        bool release = may_slide && caught && mag(ax) <= 84 && slip >= 6 &&
                       slip <= 132 && direction * ay > 0;
        if (!caught) {
          surface = 3;
          load = vx;
        }
        x = e.rail;
        fx = -vx;
        vx = 0;
        if (release) {
          slid = 1;
          caught = 0;
          f.shear = 1;
        } else {
          wall = 1;
          f.ridge = 1;
          caught = 1;
          fy = 5 * vy / 8 - vy;
          vy += fy;
        }
      }
      if (e.onset && x >= fork_x()) {
        if (!branch) {
          int across = y - e.center(x);
          int level = mag(across) - 2 * e.offset;
          branch = sign1(across) * (level == 0 ? 0 : level < 0 ? 1 : 3);
          if (!branch) {
            // Direct central impact on the splitter tip.
            x = fork_x() - 1;
            load = mag(vx);
            fx = -vx;
            vx = 0;
            wall = 1;
          } else if (!crossed) {
            crossed = 1;
            f.cross = 1;
            f.right = branch == e.correct;
          }
        }
        if (branch && branch != e.correct && x >= e.wallx()) {
          x = e.wallx();
          fx = -vx;
          vx = 0;
          fy = -vy;
          vy = 0;
          wall = f.stopwall = done = 1;
        }
      } else
        branch = 0;
      f.lane = branch;
      int middle = e.center(x), span = e.radius(x), lo = -span, hi = span;
      if (branch) {
        lo = (branch - 1) * e.offset + nose(x);
        hi = (branch + 1) * e.offset - nose(x);
      }
      int off = y - middle;
      if (off > hi || off < lo) {
        int s = off > hi ? 1 : -1;
        int m = e.slope(x);
        if (branch && nose(x) < 26)
          m -= 32 * s;
        int normal = s * (vy - m * vx / 256);
        y = middle + (s > 0 ? hi : lo);
        if (normal > 0) {
          if (normal > load)
            load = normal;
          transverse = normal;
          int impulse = (normal + normal / 4) * 65536 / (65536 + m * m);
          int df = -s * impulse, along = -df * m / 256;
          fy += df;
          fx += along;
          vx = clip8(vx + along, -256, 256);
          vy = clip8(vy + df, -256, 256);
        }
        wall = 1;
      }

      if (wall) {
        rx = ry = rvx = rvy = 0;
      }
      // Resolve a coincident side hit by its larger mechanical bill.
      int side =
          clip8((transverse > load || !surface ? load : transverse) - 180, 0,
                512) *
          60;
      int slam = 144 * shock;
      if (side > slam) {
        slam = side;
        surface = 4;
      }
      int tax = 32 * pressure;
      if (!sub) {
        f.sub0 = slam;
        f.pressure0 = tax;
      }
      if (sub == 1) {
        f.sub1 = slam;
        f.pressure1 = tax;
      }
      if (sub == 2) {
        f.sub2 = slam;
        f.pressure2 = tax;
      }
      if (slam && (sub < 2 || surface == 2))
        f.rebound = 1;
      // One peak physical loss per command, never three independent bills.
      // At a tie select larger normal load, then earliest substep.
      if (slam + tax > peak || (slam + tax == peak && load > strongest)) {
        peak = slam + tax;
        strongest = load;
        f.shock = slam;
        f.press_cost = tax;
        f.impact = load;
        f.surface = surface;
        f.peak_step = sub;
      }
      f.wall = wall;
    }
    f.gliding = glide;
    f.dx = x - ox;
    f.dy = y - oy;
    f.stuck = f.stopwall || (f.wall && mag(f.dx) + mag(f.dy) < 40 &&
                             mag(f.force[0]) + mag(f.force[1]) > 16);
    f.h = f.stuck                         ? BUMP
          : (f.wall || f.soft || f.shear) ? TOUCH
          : (f.dx || f.dy)                ? ADVANCE
                                          : STALL;
    if (f.stopwall) {
      // Irritant coating plus dissipated normal momentum. Paid even at slow
      // contact.
      f.h = HARM;
      f.impact = mag(fx);
      f.y = -(108 * CAL + f.impact * f.impact / 12);
      f.shock = f.press_cost = 0;
    } else if (f.shock + f.press_cost) {
      f.h = HARM;
      f.y = -(f.shock + f.press_cost);
    }
    if (!done && f.h != HARM) {
      if (!fed && disk(e.early, e.center(e.early), 330)) {
        fed = 1;
        f.lot = 1;
        f.claim = e.ration * CAL;
      }
      int end = e.foodx();
      if ((!e.onset || branch == e.correct) &&
          disk(end, e.center(end) + e.correct * e.offset, e.pan)) {
        f.lot = 2;
        f.claim = e.meal * CAL;
        done = 1;
      }
    }
    if (x > e.foodx() + e.pan)
      done = 1;
    if (f.h == BUMP)
      f.friction = (f.force[0] * f.force[0] + f.force[1] * f.force[1]) / 4;
    f.px = x;
    f.py = y;
    f.vx = vx;
    f.vy = vy;
    f.fx = fx;
    f.fy = fy;
  }
};
