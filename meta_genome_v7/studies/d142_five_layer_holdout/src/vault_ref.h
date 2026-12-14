#pragma once
#include "wire.h"
// Independently decoded ordinal route. No implementation imports from the accelerator maze.
struct Interior {
    static constexpr int WIDTH = 56;
    int node, day, hinge[5], farbit, nextdoor, cycle, law, bolt[5], distance;
    bool easy;
    int door(int zone) const { return zone * 8 + hinge[zone]; }
    void open(const Job &j, U seed, int lap) {
        day = lap;
        distance = cycle = 0;
        int mode = j.mode % 256;
        U x = rand7(seed, day, 84);
        for (int i = 0; i < 5; i++) {
            hinge[i] = x % 2;
            x /= 2;
            bolt[i] = 0;
        }
        farbit = x % 2;
        nextdoor = 2 + ((x / 2) % 2);
        easy = (mode == 3 && day > 47) || mode == 5;
        int end = mode == 1 ? 6 : 2;
        while (cycle < end && day >= 20 * (cycle + 1) + int(rand7(seed, cycle + 1, 71) % 3))
            ++cycle;
        law = cycle % (mode == 2 ? 3 : 2);
        node = easy ? 48 : door(0);
    }
    int flag() const {
        int a = 65536 * distance + 32768 * int(easy) + 128 * cycle + 64 * (nextdoor - 2) + 32 * farbit;
        for (int j = 0; j < 5; j++)
            a += (hinge[j] + 1024 * bolt[j]) * (1 << j);
        return a;
    }
    int skin(U seed) const {
        if (node == -1)
            return -1;
        return int(((uint64_t(seed) + !(seed % 2)) * node + seed / 131072) % 256);
    }
    void enter(U seed, int section) {
        if (!distance) {
            node = door(section ? 5 - nextdoor : nextdoor);
            return;
        }
        int site = int(rand7(seed, day * 32 + distance, 51 + section) % 3);
        node = 42 + section * 3 + site;
    }
    void act(const Job &, U seed, int direction, Frame &r) {
        auto grant = [&](int bin, int value) {
            r.lot = bin;
            r.claim = 240 * value;
        };
        if (direction == 0) {
            r.h = STALL;
            return;
        }
        if (node == 48) {
            node = -1;
            grant(1, 144);
            return;
        }
        if (node >= 42) {
            int leg = (node - 42) / 3;
            if (distance == 5 && direction - 1 == int(rand7(seed, node, 99) % 5))
                grant(11 + leg, law == 1 ? 16 : 24);
            else
                r.h = ADVANCE;
            distance--;
            enter(seed, leg);
            return;
        }
        if (node == 40 || node == 41) {
            distance = 10 + int(rand7(seed, day, 60) % 3);
            r.h = ADVANCE;
            enter(seed, 0);
            return;
        }
        const int room = node / 8, at = node % 8;
        if (at == 5) {
            node = door(room);
            r.h = REBOUND;
            return;
        }
        if (at == 2 || at == 3) {
            r.h = ADVANCE;
            ++node;
            return;
        }
        U q = rand7(seed, room, 62 + (at == 4));
        int colour = int(q % 5);
        for (int i = 1; i < direction; i++)
            colour = (colour + 1 + int(q / 4096 % 4)) % 5;
        if (colour == 4) {
            node = door(room);
            r.h = HARM;
            r.y = -2880 * (2 + int(rand7(seed, 0, 72) % 3));
            return;
        }
        if (at == 4) {
            bool left = hinge[room] != (room == 4 && farbit);
            if (colour != (law + (left ? 2 : 0)) % 4) {
                r.h = BUMP;
                return;
            }
            if (room == 4 && !(bolt[0] && bolt[2])) {
                node = -1;
                r.h = ADVANCE;
                return;
            }
            bolt[room] = 1;
            int prize[] = {108, 216, 324, 432, 480};
            grant(2 * room + 1, law == 1 ? prize[room] * 2 / 3 : prize[room]);
        } else {
            const int primary = (2 * hinge[room] + law) % 4;
            if (colour == primary) {
                int position[] = {4, 2, 3, 2, 4};
                node = 8 * room + position[room];
                r.h = ADVANCE;
                return;
            }
            if (colour == (primary + 1) % 4) {
                node = 8 * room + 5;
                r.h = ADVANCE;
                return;
            }
            if (colour != (primary + 2) % 4) {
                r.h = BUMP;
                return;
            }
            grant(2 * room + 2, law == 1 ? 8 : 12);
        }
        if (!room)
            node = door(1);
        else if (room == 1)
            node = 40 + farbit;
        else if (room == 4)
            node = -1;
        else if (room != nextdoor)
            node = door(4);
        else {
            distance = 10 + int(rand7(seed, day, 61) % 3);
            enter(seed, 1);
        }
    }
};
