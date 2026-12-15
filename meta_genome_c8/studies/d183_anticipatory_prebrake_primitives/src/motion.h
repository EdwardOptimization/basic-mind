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
  int servo, shiftX, shiftY, compress, coupled;
  // Effective mass rises from 1 to 3/2 on capturing the moving shoe.
  FN int stroke() const {
    return 384 + 32 * (static_cast<const Land *>(this)->kick & 3);
  }
  FN int limit() const {
    return 150 + 4 * (static_cast<const Land *>(this)->drag & 7);
  }
  int x, y, vx, vy, fx, fy, done, fed, opened, crossed, branch, caught, slid;
  FN int fork_x() const { return static_cast<const Land *>(this)->late + 3328; }
  FN int nose(int p) const { return clip8((p - fork_x()) / 8 + 6, 6, 26); }
  FN void reset() {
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
      clear = clip8((e.lip + (coupled ? stroke() : 0) - x) / 7, 10, 116);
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
    f.z[5] = caught ? e.preload : sat((fx + fy) / 2);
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
    int ox = x, oy = y, load = 0;
    vx = clip8((vx * e.drag +
                (coupled ? 2 * f.force[0] * e.kick / 3 : f.force[0] * e.kick)) /
                   256,
               -256, 256);
    vy = clip8((vy * e.drag + f.force[1] * e.kick) / 256 + e.drift(x), -248,
               248);
    fx = fy = 0;
    x += vx;
    y += vy;
    if (x < -384) {
      load = -vx;
      x = -384;
      fx = -vx - vx / 4;
      vx += fx;
      f.wall = 1;
    }
    int pressure = 0;
    int shock = 0;
    // Compression after a completed stroke. No release until the drive drops.
    if (compress) {
      pressure = clip8(f.force[0] - 52, 0, 512);
      fx = -vx;
      vx = 0;
      x = e.lip + stroke();
      f.wall = 1;
      if (!pressure) {
        opened = f.soft = 1;
        coupled = compress = 0;
      }
    } else if (coupled) {
      f.payload = 1;
      f.wall = 1;
      if (x >= e.lip + stroke()) {
        f.surface = 2;
        load = 3 * vx / 2;
        shock = clip8(load - limit(), 0, 512);
        x = e.lip + stroke() - (shock > 0);
        fx = -vx - (shock ? vx / 4 : 0);
        vx += fx;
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
        f.wall = 0;
        fx = -(f.force[0] * e.kick) / 768;
      }
    } else if (e.lip && !opened && x >= e.lip) {
      load = vx;
      f.surface = 1;
      shock = clip8(load - limit(), 0, 512);
      f.wall = 1;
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
      f.surface = 3;
      load = vx;
      shock = load - limit();
      x = e.rail - 1;
      fx = -vx - vx / 3;
      vx += fx;
      f.wall = 1;
    } else if (e.rail && !slid && (caught || x >= e.rail)) {
      int direction = sign1(e.preload) * sign1(e.depth - 30);
      int slip = vy * direction;
      if (caught)
        pressure = clip8(f.force[0] - 84, 0, 512);
      bool release = caught && mag(f.force[0]) <= 84 && slip >= 6 &&
                     slip <= 132 && direction * f.force[1] > 0;
      if (!caught) {
        f.surface = 3;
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
        f.wall = 1;
        f.ridge = 1;
        caught = 1;
        fy = vy / 4 - vy;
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
          f.wall = 1;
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
        f.wall = f.stopwall = done = 1;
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
        int impulse = (normal + normal / 4) * 65536 / (65536 + m * m);
        int df = -s * impulse, along = -df * m / 256;
        fy += df;
        fx += along;
        vx = clip8(vx + along, -256, 256);
        vy = clip8(vy + df, -256, 256);
      }
      f.wall = 1;
    }
    if (load > 180 && !f.surface)
      f.surface = 4;
    f.shock = shock * 144 + (shock ? 0 : clip8(load - 180, 0, 512) * 60);
    f.press_cost = pressure * 32;
    f.dx = x - ox;
    f.dy = y - oy;
    f.impact = load;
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
