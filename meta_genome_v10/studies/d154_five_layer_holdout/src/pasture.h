#pragma once
#include "wire.h"
struct Pasture {
    static constexpr int WIDTH = 48;
    int node, law, outing, farbit, nearbit, remain;
    bool detour;
    int gate(U seed, int level) const { return 4 * level + int(rand8(seed, outing, level + 10) % 4); }
    void open(const Job &j, U seed, int lap) {
        outing = lap;
        node = gate(seed, 0);
        law = j.mode ? (j.mode == 3 ? lap / 16 : lap / 24) : 0;
        U v = rand8(seed, lap, 32);
        farbit = v % 2;
        nearbit = (v / 2) % 2;
        remain = 0;
        detour = false;
    }
    int skin(U seed) const { return node == -1 ? -1 : int((seed / 131072 + (seed | 1u) * node) % 256); }
    int flag() const { return farbit + 2 * nearbit + 4 * law + 16 * remain + 1024 * detour; }
    void act(const Job &j, U seed, int direction, Frame &r) {
        auto pay = [&](int plate, int cal) {
            r.h = NIL;
            r.lot = plate;
            r.claim = cal * 240;
        };
        auto move = [&]() {
            int count = 8 + rand8(seed, 0, 66) % 13;
            node = remain ? 17 + int(rand8(seed, 64 * outing + remain, 20) % count) : 37 + nearbit;
        };
        if (!direction) {
            r.h = STALL;
            return;
        }
        r.h = ADVANCE;
        if (node <= 11) {
            int bank = node / 4;
            U w = rand8(seed, node + 16 * law, 7);
            int opt = w % 5;
            for (int i = 1; i < direction; i++)
                opt = (opt + 1 + w / 65536 % 4) % 5;
            switch (opt) {
            case 0:
            case 1:
                if (opt == 0)
                    pay(3 + bank, 12 * (bank + 3));
                node = bank == 2 ? farbit + 15 : gate(seed, bank + 1);
                break;
            case 2:
                node = 12 + bank;
                break;
            case 3:
                r.h = BUMP;
                break;
            default:
                if (bank == 0) {
                    pay(2, 16);
                    node = -1;
                } else {
                    r.y = -2400;
                    r.h = HARM;
                    node = gate(seed, 0);
                }
            }
        } else if (node <= 14) {
            r.h = REBOUND;
            node = gate(seed, node - 12);
        } else if (node <= 16) {
            remain = j.mode < 2 ? 2 : 20 + int(rand8(seed, outing, 81) & 15);
            move();
        } else if (node <= 36) {
            --remain;
            move();
        } else if (node <= 38) {
            node = 39;
        } else {
            U p = rand8(seed, law, 29);
            int keys[5] = {0, 1, 2, 3, 4};
            for (int i = 4; i >= 1; --i) {
                int n = p % (i + 1);
                p /= i + 1;
                int x = keys[i];
                keys[i] = keys[n];
                keys[n] = x;
            }
            int key = 0;
            while (keys[key] != direction - 1)
                ++key;
            bool side = false;
            if (j.mode == 1)
                side = nearbit;
            if (j.mode == 4)
                side = nearbit && farbit;
            if (j.mode == 2 || j.mode == 3)
                side = nearbit != farbit;
            if (key == int(side)) {
                pay(1, j.mode <= 1 ? 216 : law == 1 ? 336 : 456);
                node = -1;
            } else {
                r.h = REBOUND;
                if (key == 2) {
                    r.y = -4320;
                    r.h = HARM;
                }
                remain = j.mode < 2 ? 1 : 6;
                detour = true;
                move();
            }
        }
    }
};
