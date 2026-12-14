#pragma once
#include <cuda_runtime.h>
#include "clockwork.h"
namespace mg5 {
// A warp packs eight four-way races or four padded six-way races. Inactive and
// dead seats never bid. Occupancy is committed at the end of each physical tick.
template <class Map, int SLOTS, bool Record>
__global__ void race(const DNA *bank, const Short *ids, const World *worlds, const Change *mods, int groups,
                     int seats, int span, Summary *results, Frame *frames, Tissue *snapshots, int every) {
    int lane = int(blockIdx.x * blockDim.x + threadIdx.x);
    int group = lane / SLOTS;
    if (group >= groups)
        return;
    int seat = lane % SLOTS;
    bool valid = seat < seats;
    int row = group * seats + (valid ? seat : 0);
    int offset = (threadIdx.x & 31) & (~(SLOTS - 1));
    U mask = ((1u << SLOTS) - 1) << offset;
    World w = worlds[group];
    U key = seed(w.id);
    Change ch = mods[group];
    int cut = ch.role < 0 || ch.role == seat ? ch.cut : 0;
    // Bits 8..13 independently lock individual seats to a single cell, even
    // before interventions on other actors. Bit 0 still means private meals.
    U flags = U(ch.individual) >> seat;
    int fixed = (flags & 256u ? STOP_SPLIT : 0) | (flags & 16384u ? NO_EDGE : 0) |
                (flags & (1u << 20) ? NO_PLAN : 0) | (flags & (1u << 26) ? FLAT : 0);
    const DNA &g = bank[ids[row]];
    Tissue b{};
    if (valid)
        conceive(b, cut & NO_YOLK);
    Map area{};
    Summary st{};
    int empty = 0;
    for (int t = 0; t < span; t++) {
        if (!Record && !__any_sync(mask, b.energy > 0))
            break;
        int part = t % Map::WIDTH;
        if (!part) {
            empty = 0;
            area.open(w, key, t / Map::WIDTH);
        }
        Frame packet{};
        int op = fixed | (t >= ch.when ? cut : 0);
        advance(b, area, g, w, key, seat, t, op, packet.a);
        int lot = packet.a[LOT], occupied = 0, count = 0;
        if (ch.individual & 1) {
            count = lot != 0;
        } else if (__any_sync(mask, lot)) {
#pragma unroll
            for (int j = 0; j < SLOTS; j++) {
                int contact = __shfl_sync(mask, lot, j, SLOTS);
                occupied |= (1 << contact) >> 1;
                count += contact == lot;
            }
        }
        settle(b, area, empty, occupied, count, t, op, key, packet.a);
        empty |= occupied;
        tally(st.a, packet.a, t, part);
        if (Record && valid) {
            size_t ix = size_t(t) * groups * seats + row;
            frames[ix] = packet;
            if (snapshots && (every == 1 || (t + 1) % every == 0))
                snapshots[size_t(t / every) * groups * seats + row] = b;
        }
    }
    if (valid) {
        finish(b, st.a);
        results[row] = st;
    }
}
struct Storage {
    DNA *g;
    Short *i;
    World *w;
    Change *c;
    Summary *s;
    Frame *f;
    Tissue *b;
    size_t ng, ni, nw, nc, ns, nf, nb;
};
static Storage v{};
template <class T> int space(T *&dest, size_t &old, size_t n) {
    if (n <= old)
        return 0;
    int rc = int(cudaFree(dest));
    if (rc)
        return rc;
    dest = nullptr;
    old = 0;
    rc = int(cudaMalloc(&dest, sizeof(T) * n));
    if (rc)
        return rc;
    old = n;
    return 0;
}
#define CUDA5(stmt)                                                                                        \
    do {                                                                                                   \
        int err = int(stmt);                                                                               \
        if (err)                                                                                           \
            return err;                                                                                    \
    } while (false)
#define ARG5 v.g, v.i, v.w, v.c, groups, seats, span, v.s, v.f, (snapshots ? v.b : nullptr), every
#define LAUNCH5(width, detail) race<Landscape, width, detail><<<(groups * width + 127) / 128, 128>>>(ARG5)
extern "C" int play(const DNA *bank, const Short *ids, const World *worlds, const Change *ch, int genes,
                    int groups, int seats, int span, Summary *results, Frame *events, Tissue *snapshots,
                    int every) {
    size_t m = size_t(groups) * seats;
    CUDA5(space(v.g, v.ng, genes));
    CUDA5(space(v.w, v.nw, groups));
    CUDA5(space(v.c, v.nc, groups));
    CUDA5(space(v.i, v.ni, m));
    CUDA5(space(v.s, v.ns, m));
    if (events)
        CUDA5(space(v.f, v.nf, m * span));
    if (snapshots)
        CUDA5(space(v.b, v.nb, m * (span / every)));
    CUDA5(cudaMemcpy(v.g, bank, genes * sizeof(DNA), cudaMemcpyHostToDevice));
    CUDA5(cudaMemcpy(v.w, worlds, groups * sizeof(World), cudaMemcpyHostToDevice));
    CUDA5(cudaMemcpy(v.c, ch, groups * sizeof(Change), cudaMemcpyHostToDevice));
    CUDA5(cudaMemcpy(v.i, ids, m * sizeof(Short), cudaMemcpyHostToDevice));
    if (events) {
        if (seats == 1) {
            LAUNCH5(1, true);
        } else if (seats == 4) {
            LAUNCH5(4, true);
        } else {
            LAUNCH5(8, true);
        }
    } else {
        if (seats == 1) {
            LAUNCH5(1, false);
        } else if (seats == 4) {
            LAUNCH5(4, false);
        } else {
            LAUNCH5(8, false);
        }
    }
    CUDA5(cudaGetLastError());
    CUDA5(cudaMemcpy(results, v.s, m * sizeof(Summary), cudaMemcpyDeviceToHost));
    if (events)
        CUDA5(cudaMemcpy(events, v.f, m * span * sizeof(Frame), cudaMemcpyDeviceToHost));
    if (snapshots)
        CUDA5(cudaMemcpy(snapshots, v.b, m * (span / every) * sizeof(Tissue), cudaMemcpyDeviceToHost));
    return 0;
}
} // namespace mg5
