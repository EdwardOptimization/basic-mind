#pragma once
#include "wire.h"
struct Pasture {
    static constexpr int WIDTH = 32;
    int node, hints, period, fastend, faraway, remain;
    void open(const Job &j, U seed, int outing) {
        hints = rand7(seed, outing, 9) % 8;
        remain = 0;
        node = hints % 2;
        fastend = j.mode == 0 || (j.mode == 4 && outing >= 6) ? 0 : j.mode == 1 ? 2 : 3;
        period = fastend ? ((outing + int(seed & 1)) / 4) % (j.mode == 3 ? 3 : 2) : 0;
        faraway = fastend < 3 ? -1 : 1 + int(seed % 2);
    }
    int flag() const { return hints + 8 * period + 64 * remain; }
    int skin(U seed) const { return node == -1 ? -1 : int((seed / 131072 + node * (seed | 1u)) % 256); }
    void act(const Job &, U key, int a, Frame &r) {
        auto pay = [&](int n, int calories) {
            r.lot = n;
            r.claim = calories * 240;
        };
        if (a == 0) {
            r.h = STALL;
            return;
        }
        if (!fastend) {
            node = -1;
            pay(1, 96);
            return;
        }
        int where = node / 10, slot = node - 10 * where, hint = (hints >> where) % 2;
        auto tunnel = [&]() {
            node = where * 10 + 3;
            if (remain)
                node += 2 + int(rand7(key, remain, 48) & 3);
        };
        if (slot >= 5) {
            if (remain == 5 && a - 1 == int(rand7(key, slot, 45) % 5))
                pay(9, 24);
            else
                r.h = ADVANCE;
            --remain;
            tunnel();
            return;
        }
        if (slot == 2) {
            ++node;
            r.h = ADVANCE;
            return;
        }
        if (slot == 4) {
            node = where * 10 + hint;
            r.h = REBOUND;
            return;
        }
        U draw = rand7(key, where, slot < 2 ? 5 : 8);
        int z = (int(draw % 5) + (a - 1) * (1 + int(draw / 256 % 4))) % 5;
        if (z == 4) {
            node = where * 10 + hint;
            r.h = HARM;
            r.y = -240 * 12 * (2 + int(key % 3));
            return;
        }
        if (slot == 3) {
            if (z != (period + hint * 2) % 4) {
                r.h = BUMP;
                return;
            }
            pay(1 + 2 * where, (period == 1 ? 68 : 104) * (faraway == where ? 4 : where + 1));
            ++where;
            node = where == fastend ? -1 : where * 10 + ((hints >> where) & 1);
            return;
        }
        if (z == (period + 2) % 4) {
            node = -1;
            pay(2 * where + 2, period ? 9 : 16);
        } else if (z == (period + 3) % 4)
            r.h = BUMP;
        else {
            r.h = ADVANCE;
            if (z != period)
                node = where * 10 + 4;
            else if (where == faraway) {
                remain = 12 + (key / 512) % 13;
                tunnel();
            } else
                node = where * 10 + 2;
        }
    }
};
