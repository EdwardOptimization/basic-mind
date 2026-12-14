#pragma once
#include "wire.h"
struct Study {
    Sum m;
    FN void tally(const Pool &, const Frame &f, int, int, int) {
        int *s = m.a;
        s[TIME] += f.t != 0;
        s[ACT] += f.a != 0;
        s[EAT] += f.y > 0 ? f.y : 0;
        s[PAIN] += f.y < 0 ? -f.y : 0;
        s[BILL] += f.cost;
        s[DEAD] += f.died != 0;
        s[NEW] += f.child != 0;
        s[EDGE] += f.bound != 0;
        s[READS] += f.mask != 0;
        s[MULTI] += f.dual;
        s[SILENT] += f.quiet != 0;
        s[QWRITE] += f.quietwrite;
        s[CTX_USED] += f.ctx && f.a;
        s[BOOT_USED] += f.nextval != 0;
    }
    FN void close(const Pool &b, int *to) {
        m.a[R] = b.cash > START ? b.cash - START : 0;
        for (int i = 0; i < NMET; i++)
            to[i] = m.a[i];
    }
};
constexpr int STRIDE = NMET;
