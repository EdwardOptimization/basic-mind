#include "brain.h"
#include <cuda_runtime.h>
#ifdef DEEP
#include "vault.h"
#include "meters.h"
using Map = Vault;
#else
#include "meadow.h"
#include "stats.h"
using Map = Meadow;
#endif
// One explicit device pool per live lane. Padding lanes do not alias real individuals.
struct Arena {
    Pool body;
#ifdef DEEP
    Study meter; // explicit external counters, never passed to the controller
#endif
    // Avoid a 2048-byte power-of-two stride between adjacent private pools.
};
template <int S, bool TRACE>
__global__ void run(const DNA *pop, const Job *jobs, const U *ids, int groups, int seats, int length,
                    int *result, Frame *events, Pool *states, Arena *scratch) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    int h = lane / S, r = lane % S;
    if (h >= groups)
        return;
    U active = ((1u << S) - 1) << (threadIdx.x % 32 - r);
    int row = h * seats + (r < seats ? r : 0);
    auto job = jobs[h];
    U id = ids[row], key = key8(job.id);
    Pool &b = scratch[lane].body;
    if (r < seats)
        fast::birth(b);
#ifdef DEEP
    Study &m = scratch[lane].meter;
#else
    Study m{};
#endif
    Map land{};
    int stock = 0;
    for (int t = 0; t < length; t++) {
        if (!TRACE && !__any_sync(active, b.cash > 0))
            break;
        if (!(t % Map::WIDTH)) {
            stock = 0;
            land.open(job, key, t / Map::WIDTH);
        }
        Frame short_row{};
        // Trace kernels write the entire audit record to explicit device
        // workspace. Padding lanes have their own slot and never emit a row.
        Frame &f = TRACE ? reinterpret_cast<Frame *>(scratch + groups*S)[lane] : short_row;
        if constexpr (TRACE) f=Frame{};
#ifdef DEEP
        if (b.cash > 0)
            m.before(b, land.x, t, job.mode, mode8(job, r, t, id));
#endif
        if (b.cash > 0)
            land.see(f);
        int op = mode8(job, r, t, id);
        fast::begin(b, pop[id & 65535], rand8(key, t, 30 + r), op, f);
        if(f.a){ land.drive(f); fast::pay(b,f); }
#ifdef DEEP
        if (f.a && t >= (job.mode >> 8))
            m.preview(b, f, pop[id & 65535]);
#endif
        if (f.a)
            land.act(f);
        int count = 0, claims = 0;
        if (job.priv || S == 1) {
            count = f.lot != 0;
            claims = (1 << f.lot) >> 1;
        } else if (__any_sync(active, f.lot != 0)) {
#pragma unroll
            for (int i = 0; i < S; i++) {
                int lot = __shfl_sync(active, f.lot, i, S);
                count += lot == f.lot;
                claims |= (1 << lot) >> 1;
            }
        }
        if (f.lot) {
            f.tie = count;
            if (stock & (1 << (f.lot - 1)))
                f.h = EMPTY;
            else {
                f.h = FOOD;
                f.y = f.claim / count;
            }
        }
        stock |= claims;
        f.home = f.a && (land.done || (t + 1) % Map::WIDTH == 0);
        fast::learn(b, pop[id & 65535], op, f);
        if (f.t) {
            f.empty = stock;
            f.finish = !land.done;
            f.post = b.cash;
        }
#ifdef DEEP
        m.tally(b, f, t, job.when, job.mode, key, pop[id & 65535]);
#else
        m.tally(b, f, t, job.when, job.mode);
#endif
        if (TRACE && r < seats) {
            size_t q = size_t(t) * groups * seats + row;
            events[q] = f;
            states[q] = b;
        }
    }
    if (r < seats)
        m.close(b, result + size_t(row) * STRIDE);
}
struct Storage {
    void *v[7];
    size_t len[7];
};
static Storage cache{};
#define CU(x)                                                                                          \
    do {                                                                                               \
        int e = (int)(x);                                                                              \
        if (e)                                                                                         \
            return e;                                                                                  \
    } while (0)
#define LAUNCH(N, T)                                                                                   \
    run<N, T><<<(groups * N + 127) / 128, 128>>>(                                                      \
        static_cast<DNA *>(v[0]), static_cast<Job *>(v[1]), static_cast<U *>(v[2]), groups, seats,     \
        len, static_cast<int *>(v[3]), static_cast<Frame *>(v[4]), static_cast<Pool *>(v[5]),          \
        static_cast<Arena *>(v[6]))
extern "C" int play(const DNA *p, const Job *j, const U *i, int num, int groups, int seats, int len,
                    int *out, Frame *f, Pool *b) {
    size_t n = size_t(groups) * seats;
    size_t lanes = size_t(groups) * (seats == 6 ? 8 : seats);
    size_t bytes[] = {sizeof(DNA) * num,
                      sizeof(Job) * groups,
                      sizeof(U) * n,
                      n * STRIDE * 4,
                      f ? n * len * sizeof(Frame) : 0,
                      b ? n * len * sizeof(Pool) : 0,
                      lanes * (sizeof(Arena)+(f?sizeof(Frame):0))};
    void **v = cache.v;
    for (int a = 0; a < 7; a++)
        if (bytes[a] > cache.len[a]) {
            CU(cudaFree(v[a]));
            CU(cudaMalloc(&v[a], bytes[a]));
            cache.len[a] = bytes[a];
        }
    CU(cudaMemset(v[6], 0, bytes[6]));
    CU(cudaMemcpy(v[0], p, bytes[0], cudaMemcpyHostToDevice));
    CU(cudaMemcpy(v[1], j, bytes[1], cudaMemcpyHostToDevice));
    CU(cudaMemcpy(v[2], i, bytes[2], cudaMemcpyHostToDevice));
    if (f) {
        if (seats == 1)
            LAUNCH(1, true);
        else if (seats == 4)
            LAUNCH(4, true);
        else
            LAUNCH(8, true);
    } else {
        if (seats == 1)
            LAUNCH(1, false);
        else if (seats == 4)
            LAUNCH(4, false);
        else
            LAUNCH(8, false);
    }
    CU(cudaGetLastError());
    CU(cudaMemcpy(out, v[3], bytes[3], cudaMemcpyDeviceToHost));
    if (f) {
        CU(cudaMemcpy(f, v[4], bytes[4], cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(b, v[5], bytes[5], cudaMemcpyDeviceToHost));
    }
    return 0;
}
