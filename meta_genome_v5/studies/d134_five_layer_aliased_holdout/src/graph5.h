#pragma once
#include "format.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

// Third path. No cell kernel, scalar policy, environment or RNG. The directed
// graph starts empty. It is reconstructed from event receipts, not read from
// the snapshot. Every input slot (including unoccupied slots) must then agree.
namespace mg5::graph {
struct Trace {
    Byte wiring[33][3][10]{}, ligand[33]{}, receptor[33]{}, carrier[33]{}, depth[33]{};
    U live = 1;
    bool touched = false, terminal = false;
    int n = 1, m = 0;
    int additions = 0, prunings = 0, incident = 0, delivered = 0, cascades = 0;
    static void need(bool ok, const char *reason) {
        if (!ok)
            throw std::logic_error(reason);
    }
    static int affinity(int a, int b) {
        int same = 0;
        for (int mask = 1; mask < 256; mask *= 2)
            same += ((a & mask) == (b & mask));
        return same;
    }
    bool active(int i) const { return i >= 1 && i <= 32 && ((live >> (i - 1)) & 1u); }
    static const Byte *cell(const Byte *image, int i) { return image + 288 + 70 * (i - 1); }
    void clear(Byte *r) {
        need(r[0] > 0 && m > 0, "dropping absent bond");
        std::memset(r, 0, 10);
        --m;
    }
    void check(const Byte *image) const {
        U mask = 0;
        std::memcpy(&mask, image + 8, 4);
        need(live == mask && image[16] == n && image[24] == m, "state budget");
        need(active(image[17]) && (!image[18] || active(image[18])), "dangling cursor");
        for (int i = 1; i <= 32; ++i) {
            auto z = cell(image, i);
            need(!std::memcmp(z + 40, wiring[i], 30), "directed synapse image");
            need(z[29] == ligand[i] && z[30] == receptor[i] && z[31] == carrier[i] && z[35] == depth[i],
                 "chemical state");
        }
    }
    void step(const int *f, const Byte *image, int policy = 0) {
        if (!f[TIME]) {
            need(terminal, "silent live tick");
            check(image);
            return;
        }
        need(!terminal && f[COUNT0] == n && f[EDGES0] == m, "opening stock");
        int i = f[HARVEST], removed = f[RECYCLE], key = f[ACTIVE];
        int lost = 0, trim = 0, fade = 0;
        if (removed) {
            need(i == removed && active(i) && n > 1 && !(policy & (LONE | NO_DEATH | NO_PRUNE)),
                 "cell retirement");
            --n;
            live &= ~(1u << (i - 1));
            ligand[i] = receptor[i] = carrier[i] = depth[i] = 0;
            for (int t = 1; t <= 32; ++t)
                for (auto &r : wiring[t]) {
                    if (r[0] && (t == i || r[0] == i)) {
                        clear(r);
                        ++lost;
                    }
                }
        } else if (i) {
            need(active(i) && !(policy & LONE) && f[SNIP] >= 0 && f[SNIP] < 8, "maintenance address");
            for (int j = 0; j < 3; ++j) {
                Byte *r = wiring[i][j];
                bool cut = f[SNIP] & (1 << j);
                need(r[0] || !cut, "pruned vacancy");
                if (!r[0])
                    continue;
                if (r[3]) {
                    int decrement = std::min(int(r[2]) - 1, 1 + r[3] / 4);
                    fade += decrement;
                    r[2] -= decrement;
                }
                if (r[3] < 255)
                    ++r[3];
                if (cut) {
                    need(!(policy & (LONE | NO_PRUNE | NO_TRIM)) && r[3] > 1, "pruning lock");
                    clear(r);
                    ++trim;
                }
            }
        }
        need(lost == f[DROPPED] && trim == f[TRIMMED], "turnover receipts");
        incident += lost;
        prunings += trim;
        int baby = f[BABY];
        if (baby) {
            need(!(policy & (LONE | STOP_SPLIT)) && baby > 0 && baby <= 32 && !active(baby) && baby == key,
                 "mitosis");
            ++n;
            live |= 1u << (baby - 1);
        }
        if (key) {
            need(active(key), "focus cell");
            if (!touched || baby) {
                // The daughter's intrinsic expression is an input to this audit.
                // No source, binding motif, strength or synaptic Q is imported.
                const Byte *z = cell(image, key);
                ligand[key] = z[29];
                receptor[key] = f[ORIGIN] ? f[RECEPTOR] : z[30];
                touched = true;
            }
        }
        int src = f[ORIGIN], contact = f[CONTACT], open = f[HOOK], received = f[SPINE], rise = 0;
        if (src) {
            need(!(policy & (NO_EDGE | LONE)) && active(src) && src != key && src == f[PRE] && active(key),
                 "address");
            int donor = src;
            if (policy & SCRAMBLE) {
                do {
                    donor = donor % 32 + 1;
                } while (!active(donor));
            }
            int code = ligand[donor] ^ carrier[src];
            need(f[DONOR] == donor && f[TRUE_TAG] == (ligand[src] ^ carrier[src]) && f[TAG] == code,
                 "emission");
            need(f[RECEPTOR] == receptor[key], "receptor");
            int quality = policy & FLAT ? 4 : affinity(receptor[key], code);
            need(f[AFFINITY] == quality, "free chemistry");
            int expected = 0, match = 6, space = 0, initial = 0;
            for (int j = 0; j < 3; j++) {
                auto &r = wiring[key][j];
                initial += r[0] != 0;
                if (!space && !r[0])
                    space = j + 1;
                if (r[0] == src) {
                    int fit = policy & FLAT ? 8 : affinity(code, r[1]);
                    if (fit > match) {
                        match = fit;
                        expected = j + 1;
                    }
                }
            }
            need(f[INBOUND] == initial, "incoming inventory");
            if (open) {
                need(open == space && !expected && f[GROW] > 0, "occupancy");
                Byte *r = wiring[key][open - 1];
                r[0] = src;
                r[1] = code;
                r[2] = 8 + quality;
                expected = open;
                match = 8;
                ++m;
                ++additions;
            }
            need(contact == expected && received == ((policy & SILENT) ? 0 : expected), "binding");
            if (contact) {
                Byte *r = wiring[key][contact - 1];
                need(r[2] == f[POWER], "initial strength");
                rise = std::min(32 - int(r[2]), match - 6);
                r[2] += rise;
                r[3] = 0;
            }
        } else
            need(!open && !contact && !received, "fabricated synapse");
        need(f[POTENT] == rise && f[BINDCOST] == 60 * (f[GROW] > 0), "bond accounting");
        need(f[GROW] <= 0 || open || f[DIED] == 2, "unpaid vacancy");
        if (received) {
            ++delivered;
            int height = std::min(255, 1 + int(depth[src]));
            need(f[HEIGHT] == height, "path depth");
            cascades += height > 1;
            if (f[TARGET]) {
                int dir = f[ACT] - 1;
                need(dir >= 0 && dir < 6, "chemical update without action");
                Byte *r = wiring[key][received - 1];
                int q = Signed(r[4 + dir]);
                int target = f[TARGET], delta = target - q;
                int step = (std::abs(delta) * f[AFTER] + 15) / 16;
                int add = (delta < 0 ? -step : step);
                need(f[MEMORY] == q && add == f[SYNDELTA], "synaptic action update");
                r[4 + dir] = Byte(q + add);
                if (target > 0 && f[PLASTIC]) {
                    for (int mask = 1; mask < 256; mask <<= 1) {
                        if ((f[TAG] ^ receptor[key]) & mask) {
                            receptor[key] ^= mask;
                            break;
                        }
                    }
                }
                if (target < 0 && q > 0) {
                    int penalty = std::min(5, int(r[2]) - 1);
                    fade += penalty;
                    r[2] -= penalty;
                }
            } else
                need(!f[SYNDELTA], "unobserved write");
        } else
            need(!f[TRACEBACK] && !f[REDIRECT] && !f[SYNDELTA] && !f[HEIGHT] && !f[CASCADE],
                 "unconnected read");
        if (f[OUT] == SHIFT) {
            need(active(key), "absent sending cell");
            carrier[key] = f[CASCADE] ? f[TAG] : 0;
            depth[key] = f[CASCADE] ? f[HEIGHT] : 0;
            need(f[RELEASE] == (ligand[key] ^ carrier[key]) && f[REWIRED] == depth[key], "relay");
        }
        need(f[WEAK] == fade && f[EDGES1] == m && f[COUNT1] == n, "closing inventory");
        need(f[END] == f[CASH] - 96 - 4 * f[COUNT0] - f[EDGES0] - f[CHARGE] - f[BINDCOST] - f[BURDEN] -
                           f[DRIVE] + f[NET],
             "physical payment");
        need(f[BURDEN] == 8 * f[READS] && !(f[READSET] & ~f[POSSIBLE]), "invalid forecast charge");
        need(f[OUT] != EMPTY || (!f[INTEGER] && !f[TARGET] && !f[TRACEBACK] && !f[SYNDELTA] && !f[NET]),
             "empty write");
        terminal = f[DIED] != 0;
        need(terminal == (f[END] <= 0), "lethal boundary");
        check(image);
    }
};
} // namespace mg5::graph
