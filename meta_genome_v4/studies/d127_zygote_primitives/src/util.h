#pragma once
#include "format.h"
#ifdef __CUDACC__
#define M4 __device__ __forceinline__
#else
#define M4 inline
#endif
namespace mg4 {
M4 int low(int a, int b) {
    return a < b ? a : b;
}
M4 int high(int a, int b) {
    return a > b ? a : b;
}
M4 int bound(int a, int b, int c) {
    return low(c, high(a, b));
}
M4 int mag(int v) {
    return v < 0 ? -v : v;
}
M4 U mix(U x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
M4 U seed(U id) {
    return id * 2654435761u + 0x46926b71u;
}
M4 U noise(U start, int t, int stream) {
    return mix(start + U(t) * 0x9e3779b9u + U(stream) * 0x5a992d31u);
}
M4 int pop(U x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}
M4 int first(Bits x) {
#ifdef __CUDA_ARCH__
    return __ffsll((long long)x);
#else
    return __builtin_ffsll((long long)x);
#endif
}
M4 U code(int a, int b, int c, int d) {
    return Byte(a) + 256u * Byte(b) + 65536u * Byte(c) + (U(Byte(d)) << 24);
}
M4 int dot(U a, U b, int sum) {
#ifdef __CUDA_ARCH__
    return __dp4a(int(a), int(b), sum);
#else
    for (int j = 0; j < 4; j++)
        sum += Signed(a >> (8 * j)) * int(Signed(b >> (8 * j)));
    return sum;
#endif
}
M4 U four(const Signed *p) {
#ifdef __CUDA_ARCH__
    return *reinterpret_cast<const U *>(p);
#else
    return code(p[0], p[1], p[2], p[3]);
#endif
}
} // namespace mg4
