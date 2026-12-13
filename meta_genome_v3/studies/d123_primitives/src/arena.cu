#include <cuda_runtime.h>
#include "basin.h"
#include "account.h"
namespace v3 {
// Four neighboring lanes implement a common pool. Even dead lanes supply
// a zero bid at the barrier. Rank and stock are not exposed to the actor.
template <bool Detail>
__global__ void arena4(const Gene *pop, const H *ids, const Setting *worlds, int rows, int seats, int length,
                       int personal, int cut, int branch, Stats *out, Event *tape) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows)
        return;
    const Gene &g = pop[ids[i]];
    Setting w = worlds[i / seats];
    int seat = i & 3;
    U mask = 15u << (i & 28), h = 123;
    Brain b{};
    b.fuel = START;
    Stats st{};
    Basin field{};
    for (int t = 0; t < length; t++) {
        if (!__any_sync(mask, b.fuel > 0))
            break;
        bool alive = b.fuel > 0;
        Step p{};
        int op = t < branch ? 0 : cut;
        if (alive) {
            p.begin(b);
            if (!p.death) {
                if (!(t & 1))
                    field.open(w, t / 2);
                p.choose(b, g, field.feel(w, t), roll(w.dice, t, 130 + seat), op);
                if (p.order) {
                    if (t & 1)
                        p.want = field.desire(w, p.d.motor);
                    else
                        field.go(w, p.d.motor);
                }
            }
        }
        if (t & 1) {
            int first = (seat + 4 - order4(w, t, seat)) & 3;
            int used = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int bid = __shfl_sync(mask, p.want, k, 4);
                if (((k + 4 - first) & 3) < ((seat + 4 - first) & 3))
                    used += max2(bid, 0);
            }
            if (p.order) {
                p.stock = field.stock;
                p.rank = (seat + 4 - first) & 3;
                p.used = personal ? 0 : min2(p.stock, used);
                p.take(b, g, op, ration(p.want, p.used, p.stock));
            }
        }
        if (alive)
            p.post<Detail>(b, t, st, h, Detail ? tape + size_t(i) * length : nullptr);
    }
    finish(b, length, st, h);
    out[i] = st;
}
struct Buffers {
    Gene *g;
    H *ix;
    Setting *w;
    Stats *s;
    Event *t;
    size_t gg, ii, ww, ss, tt;
};
static Buffers arena{};
template <class T> int ensure(T *&at, size_t &old, size_t need) {
    if (old >= need)
        return 0;
    cudaError_t rc = cudaFree(at);
    if (rc)
        return int(rc);
    old = 0;
    rc = cudaMalloc(&at, need * sizeof(T));
    if (rc)
        return int(rc);
    old = need;
    return 0;
}
extern "C" int play(const Gene *g, const H *ids, const Setting *w, int programs, int worlds, int seats,
                    int length, int personal, int cut, int branch, Stats *result, Event *history) {
    size_t m = size_t(worlds) * seats;
    auto &x = arena;
#define RUN(expr)                                                                                              \
    do {                                                                                                       \
        int code = int(expr);                                                                                  \
        if (code)                                                                                              \
            return code;                                                                                       \
    } while (0)
    RUN(ensure(x.g, x.gg, programs));
    RUN(ensure(x.ix, x.ii, m));
    RUN(ensure(x.w, x.ww, worlds));
    RUN(ensure(x.s, x.ss, m));
    if (history) {
        RUN(ensure(x.t, x.tt, m * length));
        RUN(cudaMemset(x.t, 0, m * length * sizeof(Event)));
    }
    RUN(cudaMemcpy(x.g, g, programs * sizeof(Gene), cudaMemcpyHostToDevice));
    RUN(cudaMemcpy(x.ix, ids, m * sizeof(H), cudaMemcpyHostToDevice));
    RUN(cudaMemcpy(x.w, w, worlds * sizeof(Setting), cudaMemcpyHostToDevice));
#define ARGS x.g, x.ix, x.w, int(m), seats, length, personal, cut, branch, x.s
    if (history)
        arena4<true><<<(m + 127) / 128, 128>>>(ARGS, x.t);
    else
        arena4<false><<<(m + 127) / 128, 128>>>(ARGS, nullptr);
    RUN(cudaGetLastError());
    RUN(cudaMemcpy(result, x.s, m * sizeof(Stats), cudaMemcpyDeviceToHost));
    if (history)
        RUN(cudaMemcpy(history, x.t, m * length * sizeof(Event), cudaMemcpyDeviceToHost));
    return 0;
}
} // namespace v3
