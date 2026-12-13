#pragma once
// Independent encoding of scalar body into the compact v3 checkpoint ABI.
// Derived from field definitions, never reads the CUDA object.
#include "check.h"
namespace check3 {
using State = std::array<uint8_t, 964>;
inline State encode(const Individual &a) {
    State z{};
    auto field = [&](int at, I x, int width = 4) {
        for (int i = 0; i < width; i++) {
            z.at(at + i) = uint8_t(x);
            x >>= 8;
        }
    };
    for (int i = 0; i < 4; i++)
        field(4 * i, a.bad[i]);
    for (int i = 0; i < 8; i++)
        field(16 + 4 * i, a.altered[i]);
    field(48, a.last);
    field(52, a.clock);
    for (int j = 0; j < 2; j++) {
        int start = 56 + j * 100;
        auto &m = a.area[j];
        for (int i = 0; i < m.used; i++) {
            auto &c = m.area[i];
            int p = start + 12 * i;
            field(p, c.centroid, 2);
            field(p + 2, c.prior, 2);
            for (int r = 0; r < 6; r++) {
                z[p + 4 + r] = uint8_t(c.weight[r]);
                if (c.known[r])
                    z[p + 10] |= uint8_t(1 << r);
            }
        }
        field(start + 96, m.used);
    }
    for (int i = 0; i < a.number; i++) {
        int p = 256 + i * 28;
        auto &c = a.cells[i];
        field(p, c.stamp, 2);
        z[p + 2] = c.address;
        z[p + 3] = c.hit + 8 * c.sleeping;
        for (int m = 0; m < 6; m++) {
            z[p + 4 + m] = uint8_t(c.reward[m]);
            z[p + 10 + m / 2] |= uint8_t(c.use[m] << (4 * (m % 2)));
            if (c.damaged[m])
                z[p + 13] |= uint8_t(1 << m);
            if (c.slot)
                z[720 - c.slot * 6 + m] = uint8_t(c.rem[m]);
            if (m) {
                z[p + 15 + m] = c.forecast(m);
                z[p + 20 + m] = c.threat[m];
            }
        }
        z[p + 14] = c.age;
        z[p + 15] = c.slot;
        z[p + 26] = c.pressure;
        z[p + 27] = c.success;
    }
    field(720, a.number);
    field(724, a.underway);
    field(728, a.asleep());
    for (int k = 0; k < 64; k++) {
        int marks = a.context[k];
        for (int j = 5; j > 0; j--)
            marks = 4 * marks + a.risk[k][j];
        field(732 + 2 * k, marks, 2);
        z[860 + k] = uint8_t(a.expected[k]);
    }
    for (int i = 0; i < 2; i++) {
        const auto &t = a.queue[i];
        field(924 + 8 * i, join(t.i, t.state, t.cmd, t.rise));
        field(928 + 8 * i, join(t.fall, t.q, t.newborn));
    }
    field(940, a.count);
    field(944, a.energy);
    field(948, a.impulse);
    field(952, a.shock);
    field(956, a.hurt);
    field(960, a.mean);
    return z;
}
} // namespace check3
