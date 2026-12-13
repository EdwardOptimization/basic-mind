#include <cuda_runtime.h>
#include <new>
#include "latch.h"
#include "heritage.h"
namespace v3 {
struct Programs {
    Gene recent[10];
    v2::Gene middle;
    d118::Policy earliest;
};
union Living {
    Brain a;
    Second b;
    First c;
};
static_assert(sizeof(Living) == 964);
#define APPLY(method)                                                                                          \
    do {                                                                                                       \
        if (id == 2) {                                                                                         \
            auto &individual = life.b;                                                                         \
            [[maybe_unused]] const auto &program = pop->middle;                                                \
            method;                                                                                            \
        } else if (id == 3) {                                                                                  \
            auto &individual = life.c;                                                                         \
            [[maybe_unused]] const auto &program = pop->earliest;                                              \
            method;                                                                                            \
        } else {                                                                                               \
            auto &individual = life.a;                                                                         \
            [[maybe_unused]] const auto &program = pop->recent[id];                                            \
            method;                                                                                            \
        }                                                                                                      \
    } while (0)
template <bool MULTI>
__global__ void testbank(const Programs *pop, const Contract *schedule, int n, int length, Stats *out,
                         Event *trace, Capture *photos) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int seat = MULTI ? (tid & 7) : 0;
    int leader = MULTI ? (tid / 8) * 6 : tid;
    if (leader >= n)
        return;
    int i = leader + (seat < 6 ? seat : 0);
    U mask = 0xffu << (tid & 24);
    const auto contract = schedule[i];
    const int id = contract.actor;
    Living life;
    if (id == 2)
        new (&life.b) Second{};
    else if (id == 3)
        new (&life.c) First{};
    else
        new (&life.a) Brain{};
    Field f{};
    f.install(contract.w);
    Stats st{};
    U h = 123;
    Event *events = trace + size_t(i) * length;
    const int cutoff = int(contract.w.pad) * 6;
    bool live = seat < 6;
    APPLY(individual.fuel = START);
    for (int t = 0; t < length; t++) {
        if (MULTI) {
            if (!__any_sync(mask, live))
                break;
        } else if (!live)
            break;
        Step p{};
        Event field_log{};
        int op = t >= cutoff ? contract.cut : 0;
        if (live) {
            if (t == cutoff) {
                APPLY(snapshot(individual, photos + i));
            }
            APPLY(p.begin(individual));
            if (!p.death) {
                auto x = f.sense(contract, t);
                U die = roll(contract.w.dice, t, 530 + seat);
                APPLY(p.choose(individual, program, x, die, op));
                if (p.order)
                    p.want = f.apply(contract.w.key, t, p.d.motor, field_log);
            }
        }
        if (t & 1) {
            int r = MULTI ? priority(contract.w.key, t / 2, seat) : 1;
            bool denied = false;
            if (MULTI) {
                int bid = p.want > 0 ? r : 100;
#pragma unroll
                for (int j = 0; j < 6; j++) {
                    int previous = __shfl_sync(mask, bid, j, 8);
                    denied = denied || (previous < r);
                }
            }
            if (p.order) {
                p.rank = r;
                p.stock = f.stock(t % 6 / 2);
                p.used = denied ? p.stock : 0;
                int award = p.want > 0 ? (p.stock - p.used) : p.want;
                APPLY(p.take(individual, program, op, award));
            }
        }
        if (live) {
            APPLY(p.post<true>(individual, t, st, h, events));
            // D123 reserves and clears words 39-47. Append the physical witness last.
            for (int j = 39; j <= 43; j++)
                events[t].w[j] = field_log.w[j];
            live = !p.death;
        }
    }
    if (seat < 6) {
        APPLY(finish(individual, length, st, h));
        out[i] = st;
    }
}
#undef APPLY
struct Device {
    Programs *a;
    Contract *w;
    Stats *s;
    Event *e;
    Capture *c;
    size_t np, nw, ns, ne, nc;
};
static Device store{};
template <class T> int reserve(T *&ptr, size_t &old, size_t need) {
    if (old >= need)
        return 0;
    cudaError_t r = cudaFree(ptr);
    if (r)
        return int(r);
    ptr = nullptr;
    old = 0;
    r = cudaMalloc(&ptr, need * sizeof(T));
    if (!r)
        old = need;
    return int(r);
}
#define CALL(x)                                                                                                \
    do {                                                                                                       \
        int zcode = int(x);                                                                                    \
        if (zcode)                                                                                             \
            return zcode;                                                                                      \
    } while (0)
extern "C" int replay(const int8_t *rows, const Contract *s, int n, int group, int ticks, Stats *output,
                      Event *tape, Capture *shots) {
    Programs ps{};
    for (int i = 0; i < 10; i++) {
        if (i == 3) {
            memcpy(ps.earliest.data, rows + i * 304, 200);
            ps.earliest.mode = 3;
        } else if (i == 2)
            memcpy(&ps.middle, rows + i * 304, 304);
        else
            memcpy(&ps.recent[i], rows + i * 304, 284);
    }
    auto &d = store;
    size_t total = size_t(n) * ticks;
    CALL(reserve(d.a, d.np, 1));
    CALL(reserve(d.w, d.nw, n));
    CALL(reserve(d.s, d.ns, n));
    CALL(reserve(d.e, d.ne, total));
    CALL(reserve(d.c, d.nc, n));
    CALL(cudaMemset(d.e, 0, total * sizeof(Event)));
    CALL(cudaMemset(d.c, 0, size_t(n) * sizeof(Capture)));
    CALL(cudaMemcpy(d.a, &ps, sizeof(ps), cudaMemcpyHostToDevice));
    CALL(cudaMemcpy(d.w, s, n * sizeof(Contract), cudaMemcpyHostToDevice));
    int threads = group == 6 ? 8 * (n / 6) : n;
    dim3 grid((threads + 127) / 128);
    if (group == 6)
        testbank<true><<<grid, 128>>>(d.a, d.w, n, ticks, d.s, d.e, d.c);
    else
        testbank<false><<<grid, 128>>>(d.a, d.w, n, ticks, d.s, d.e, d.c);
    CALL(cudaGetLastError());
    CALL(cudaMemcpy(output, d.s, n * sizeof(Stats), cudaMemcpyDeviceToHost));
    CALL(cudaMemcpy(shots, d.c, n * sizeof(Capture), cudaMemcpyDeviceToHost));
    CALL(cudaMemcpy(tape, d.e, total * sizeof(Event), cudaMemcpyDeviceToHost));
    return 0;
}
} // namespace v3
