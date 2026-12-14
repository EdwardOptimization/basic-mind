#pragma once
#include "wire.h"
struct Pasture {
    static constexpr int WIDTH = 40;
    int node, law, outing, farbit, nearbit, remain;
    bool detour;
    void open(const Job &j, U seed, int lap) {
        node = j.mode ? 0 : 12;
        law = j.mode ? (j.mode == 3 ? lap / 16 : lap / 24) : 0;
        U v = rand8(seed, lap, 32);
        farbit = v % 2;
        nearbit = (v / 2) % 2;
        outing = lap;
        remain = 0;
        detour = false;
    }
    int skin(U seed) const { return node == -1 ? -1 : int((seed / 131072 + (seed | 1u) * node) % 256); }
    int flag() const { return farbit + 2 * nearbit + 4 * law + 16 * remain + 1024 * detour; }
    void act(const Job &j, U seed, int direction, Frame &r) {
        auto feed = [&](int plate, int cal) {
            r.lot = plate;
            r.claim = cal * 240;
            node = -1;
        };
        auto move = [&]() {
            node = remain ? 4 + int(rand8(seed, 64 * outing + remain, 20) % 3) : 7 + nearbit;
        };
        if (!direction) {
            r.h = STALL;
            return;
        }
        r.h = ADVANCE;
        switch (node) {
        case 12:
            r.h = 0;
            feed(1, 112);
            break;
        case 10:
            node = 0;
            r.h = REBOUND;
            break;
        case 0: {
            U h = rand8(seed, law, 7);
            int turn = h % 5;
            for (int i = 1; i < direction; i++)
                turn = (turn + 1 + h / 65536 % 4) % 5;
            switch (turn) {
            case 4:
                r.h = BUMP;
                break;
            case 3:
                r.h = 0;
                feed(2, 16);
                break;
            case 2:
                node = 10;
                break;
            default:
                node = 2 + farbit;
            }
            break;
        }
        case 2:
        case 3:
            remain = j.mode == 1 ? 2 : 12 + int(rand8(seed, outing, 81) % 13);
            move();
            break;
        case 4:
        case 5:
        case 6:
            if (remain == 4 && !detour && int(rand8(seed, node, 44) % 5) == direction - 1) {
                r.h = 0;
                r.lot = 3;
                r.claim = 5760;
            }
            --remain;
            move();
            break;
        case 7:
        case 8:
            node = 9;
            break;
        case 9: {
            U p = rand8(seed, law, 29);
            int keys[5] = {0, 1, 2, 3, 4};
            for (int i = 4; i >= 1; --i) {
                int n = p % (i + 1);
                p = p / (i + 1);
                int x = keys[i];
                keys[i] = keys[n];
                keys[n] = x;
            }
            int key = 0;
            while (keys[key] != direction - 1)
                ++key;
            bool side = nearbit;
            if (j.mode == 4)
                side = nearbit && farbit;
            else if (j.mode != 1)
                side = nearbit != farbit;
            if (key == int(side)) {
                r.h = 0;
                feed(1, j.mode == 1 ? 216 : law == 1 ? 336 : 456);
            } else {
                r.h = REBOUND;
                if (key == 2) {
                    r.y = -4320;
                    r.h = HARM;
                }
                remain = j.mode == 1 ? 1 : 6;
                detour = true;
                move();
            }
            break;
        }
        }
    }
};
