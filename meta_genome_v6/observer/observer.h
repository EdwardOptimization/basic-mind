#pragma once
#include "graph6.h"
#include "mirror.h"
#include <stdexcept>
namespace mg6::shadow {
// Offline recipient of an external contact record. No landscape, oracle or seat table.
struct Observer {
    DNA program;
    audit::Animal mind;
    Frame event{};
    graph::Trace check;
    bool open = false;
    explicit Observer(const DNA &d) : program(d) {}
    // Zero means no issued action. Values 1..6 represent actual directions 0..5.
    int decide(bool home, int touch, U random) {
        if (open || (home && (touch || random)) || touch < 0 || touch > 255 || mind.time >= 16384)
            throw std::invalid_argument("decision order or texture");
        open = true;
        event = Frame{};
        int *f = event.a;
        if (mind.money <= 0 && (home || touch || random))
            throw std::invalid_argument("posthumous observation");
        if (mind.money > 0 && mind.clock(f)) {
            mind.fold(program, 0, f);
            if (home)
                f[NAP] = 1;
            else
                mind.sense(program, touch, random, 0, f);
        }
        return f[ACT];
    }
    void settle(int contact, int netTicks, int nextTouch) {
        if (!open)
            throw std::logic_error("receipt without a decision");
        int *f = event.a;
        if (f[ACT]) {
            if ((f[ACT] == 1 && contact != STALL) || contact < SHIFT || contact > SETTLE ||
                netTicks > 1000000 || netTicks < -1000000 || ((contact == MEAL) != (netTicks > 0)) ||
                ((contact == HARM) != (netTicks < 0)) || nextTouch < -1 || nextTouch > 255 ||
                (contact == SHIFT && nextTouch < 0))
                throw std::invalid_argument("unphysical receipt");
            if (netTicks > 0 && mind.money > 2147483647 - netTicks)
                throw std::overflow_error("energy outside arena bounds");
            mind.hear(contact, netTicks, nextTouch, 0, f);
        } else if (contact || netTicks || nextTouch != -1)
            throw std::invalid_argument("unsolicited outcome");
        if (f[TIME])
            mind.conclude(false, f);
        mind.check();
        Byte receipt[sizeof(Tissue)];
        mind.dump(receipt);
        check.step(program, f, receipt);
        open = false;
    }
    void snapshot(Byte *where) const {
        if (open)
            throw std::logic_error("uncommitted snapshot");
        mind.dump(where);
    }
};
} // namespace mg6::shadow
