// Standalone sanitized synthetic scalar and read-only ledger round trip.
#include "stage126_ref.cc"
#include "ledger126.cc"
#include "receipts126.cc"
#include <memory>
#include <cstdio>
int main() {
    using namespace check3;
    constexpr int n = 108;
    std::array<Schedule, n> s{};
    std::array<int8_t, 304 * 10> g{};
    I seed = 90279;
    for (auto &v : g) {
        seed = perm(seed + 1);
        v = int(seed % 61) - 30;
    }
    constexpr int end = 8448;
    for (int i = 0; i < n; i++) {
        auto &a = s[i];
        int origin = (i % 6 + 6 - i / 18) % 6;
        a.w = {seed, 4, end / 6, 4, 1, 0, 77129, 192 + random(seed, 1, 505) % 32};
        a.role = origin;
        a.place = i % 6;
        a.cut = origin ? 0 : i / 6 % 3;
    }
    std::array<Book, n> rows{};
    std::array<Photo, n> images{};
    std::array<receipts::Record, n> output{};
    std::array<decode126::Counters, n> review{};
    auto events = std::make_unique<Frame[]>(size_t(end) * n);
    assert(!replay(g.data(), s.data(), n, 6, end, rows.data(), events.get(), images.data()));
    int error[3]{};
    auto *stream = reinterpret_cast<const receipts::Tick *>(events.get());
    assert(!receipts::inspect(reinterpret_cast<const receipts::Card *>(s.data()), 1, n, 6, end,
                              reinterpret_cast<const receipts::Birth *>(rows.data()), stream,
                              reinterpret_cast<const receipts::Cut *>(images.data()), output.data(), error));
    auto packed = std::make_unique<I[]>(size_t(n) * end * 2);
    receipts::archive_moves(stream, n, end, packed.get());
    assert(
        !decode126::decode(packed.get(), reinterpret_cast<const I *>(s.data()), n, end, review.data(), error));
    for (int i = 0; i < n; i++)
        assert(review[i].dividend == rows[i].z[1]);
    std::printf("PASS 108 sanitized artificial full-length rows, scalar/ledger/receipts, omp=%d\n",
                actual_threads());
}
