#pragma once
#include <cstdint>
#include <cstddef>
using I = int8_t;
using B = uint8_t;
using H = uint16_t;
using U = uint32_t;
constexpr int CAP = 20, FAN = 4, GENES = 120, CAL = 240, YOLK = 3840, START = 320 * CAL;
enum Op {
    STOP = 1,
    OFF = 2,
    NODIFF = 4,
    ONE = 8,
    FLAT = 16,
    MEAN = 32,
    FREEZE = 64,
    SHUFFLE = 128,
    LONE = 256,
    MUTE = 512,
    POOL_CTX = 1024,
    NO_BOOT = 8192,
    KEEP_CELL = 2048,
    KEEP_EDGE = 4096,
    ECHO = 16384,
    UNHOLD = 32768,
    NO_RELAX = 65536,
    UNBOUNDED = 131072,
    ALL_NEAR = 262144,
    UNSTABLE = 524288
};
enum Hit { NIL, ADVANCE, REBOUND, BUMP, STALL, FOOD, HARM, EMPTY };
struct DNA {
    I d[GENES];
};
struct Link {
    B id, w, idle;
};
struct Cell {
    H last, wrote;
    I r[6];
    B skin, sense, hold, motor, write, tag, rec, stress, visits, code;
    Link e[4];
    B tries_base, pad;
    int16_t q_base[6], dq[4][6]; // 60 bytes, each four-residual column sums to zero.
};
struct Pool {
    int cash;
    U alive;
    H yolk, age;
    B n, edges, driver, cursor, folded, ready;
    B pending, prior_ctx;
    int delta;
    B prior_a, discount, prior_x, probe;
    B via, door, bank, surface;
    int before, debit; // two-step local return trace, confirmed only by observed surface
    Cell c[CAP];
};
static_assert(sizeof(Link) == 3 && sizeof(Cell) == 94 && sizeof(Pool) == 1920 && sizeof(DNA) == 120);
struct Job {
    U id;
    int mode, priv, when, cut, focus;
};
struct Frame {
    int t, x, coin, a, h, y, lot, claim, start, finish, pre, post, died, cost, base, build, milk, wire,
        move, work, child, removed, snip, bound, mask, seen, dual, quiet, quietwrite, changed, goal,
        empty, tie, old, edges, price;
    int origin[4], signals[4], ctx, home, nextval, paidtd, loop, residual, broad, protected_latch;
    int guarded, uncovered, relaxed, pain_bound;
};
static_assert(sizeof(Frame) == 224);
enum Meter {
    R,
    TIME,
    ACT,
    EAT,
    PAIN,
    BILL,
    DEAD,
    NEW,
    EDGE,
    READS,
    MULTI,
    SILENT,
    QWRITE,
    CTX_USED,
    BOOT_USED,
    NMET
};
struct Sum {
    int a[NMET];
};
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#else
#define FN inline
#endif
FN U hash8(U x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
FN U key8(U id) { return id * 2654435761u + 0x57a81cbd; }
FN U rand8(U k, int t, int r) { return hash8(k + U(t) * 0x9e3779b9u + U(r) * 0x5a992d31u); }
FN int clip8(int x, int a, int b) { return x < a ? a : x > b ? b : x; }
FN int bits8(U x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}
FN int lowbit(U b) {
#ifdef __CUDA_ARCH__
    return __ffs(b) - 1;
#else
    return __builtin_ctz(b);
#endif
}
FN int mode8(const Job &j, int seat, int t, U code) {
    return int(code >> 16) | ((t >= j.when && (j.focus < 0 || seat == j.focus)) ? j.cut : 0);
}
