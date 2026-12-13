#pragma once
#include "surface.h"
namespace v3 {
struct Contract {
    Setting w;
    int actor, cut, easy, seat;
};
static_assert(sizeof(Contract) == 48);
struct Latch {
    int reject, keys[3], spin;
    V3 void set(U k, int p) {
        reject = 1 + int(roll(k, p, 507) % 5);
        spin = int(roll(k, p, 511) % 5);
        int a[4];
        for (int j = 0; j < 4; j++)
            a[j] = 1 + (reject + j) % 5;
        for (int j = 0; j < 3; j++) {
            int z = int(roll(k, p, 508 + j) % (4 - j));
            keys[j] = a[z];
            for (int h = z; h < 3 - j; h++)
                a[h] = a[h + 1];
        }
    }
};
V3 int priority(U k, int pair, int seat) {
    int id = int(roll(k, pair, 517) % 720), den = 120, used = 0;
    for (int r = 0; r < 6; r++) {
        int select = id / den;
        id %= den;
        int free = 63 ^ used;
        while (select-- > 0)
            free &= free - 1;
        int bit = free & -free;
        if (bit == (1 << seat))
            return r + 1;
        used |= bit;
        if (r < 5)
            den /= (5 - r);
    }
    return -1;
}
struct Field {
    Latch device[6];
    U damage;
    int borders[6], count, base, stride;
    int epoch, law, room, at, face, u, locks, tag;
    V3 void install(const Setting &w) {
        for (int p = 0; p < 6; p++) {
            device[p].set(w.key, p);
            borders[p] = 192 * (p + 1) + int(roll(w.key, p + 1, 505) % 32);
        }
        assert(borders[0] == int(w.pad));
        count = w.kind == 6 ? 1 : w.kind % 3 == 1 ? 6 : 2;
        base = int(roll(w.key, 0, 512) % 5);
        stride = 1 + int(roll(w.key, 0, 513) % 4);
        damage = broken(w.key, w.damage, 0);
    }
    V3 Contact sense(const Contract &c, int t) {
        const Setting &w = c.w;
        if (t % 6 == 0) {
            epoch = 0;
            for (int i = 0; i < count; i++)
                epoch += int(t / 6 >= borders[i]);
            law = w.kind == 6 ? (c.easy && epoch ? 3 : 0) : w.kind % 3 == 2 ? epoch : epoch % 2;
            room = at = int(roll(w.key, t / 6, 506) % 2);
            face = u = locks = tag = 0;
        }
        return tactile(w, t, at, face, damage);
    }
    V3 int stock(int segment) const {
        bool tight = law == 1 || law == 2;
        if (!segment)
            return tight ? 32 : 48;
        if (segment == 1)
            return tight ? 20 : 32;
        return tight ? 48 : 72;
    }
    V3 int apply(U seed, int t, int m, Event &out) {
        const int segment = t % 6 / 2;
        auto &gate = device[at];
        auto *log = out.w;
        log[39] = 1 + t / 6;
        log[40] = words(epoch, law, segment, room);
        log[41] = words(at, face, u, locks);
        int y = 0;
        if (!(t & 1)) {
            u = m;
            face = m ? 1 + (m - 1 + gate.spin) % 5 : 6;
        } else {
            bool both = u && m;
            const int z = (m - 1 + base + stride * (face - 1) + at / 2 + 5) % 5;
            bool ok = segment == 0
                          ? u == gate.keys[law % 3]
                          : (u == gate.keys[0] || u == gate.keys[1] || (segment == 1 && u == gate.keys[2]));
            bool local = both && z < 3 && ok;
            bool hurt = both && u == gate.reject && z < 2 && law != 3;
            if (hurt)
                y = roll(seed, t / 2, 514) % 16 ? -48 : -192;
            else if (law == 3 ? both : (local && (segment < 2 || locks == 3)))
                y = stock(segment);
            log[43] = words(both, local, hurt, y > 0);
            if (segment < 2 && local)
                locks |= 1 << segment;
            if (segment == 0) {
                tag = (room + u * m) & 1;
                at = 2 + int((room + u + m + roll(seed, room, 515)) & 1u);
            } else if (segment == 1)
                at = 4 + int((tag + at + u + m + roll(seed, at, 516)) & 1u);
            u = face = 0;
        }
        log[42] = words(at, face, tag, locks);
        return y;
    }
};
} // namespace v3
