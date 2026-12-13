#pragma once
#include <cstdint>
#include <cstddef>
// The reference and accelerator share only these wire declarations and constants.
namespace mg4 {
using U = uint32_t;
using Bits = uint64_t;
using Byte = uint8_t;
using Signed = int8_t;
using Short = uint16_t;
constexpr int CAL = 60, START = 720 * CAL, YOLK = 960, TERM = 128, BASE = 24, TAX = 120, READ = 2;
constexpr int GENES = 304, LIMIT = 2048;
struct alignas(4) DNA {
    Signed w[GENES];
};
struct Cell {
    Signed q[6];
    Byte fear[6], to[6], conf[6], attempts[6];
    Byte skin, peer, wire, strain, visits;
    Signed asym, pulse, yield;
    Short touched;
};
constexpr int HEADER = 24, DIRECTORY = 256, CAP = (LIMIT - HEADER - DIRECTORY) / sizeof(Cell);
struct Tissue {
    int energy;
    Short age, yolk;
    Bits live;
    Byte size, last, trace, move, ache;
    Signed mood;
    Byte cursor, ready;
    Byte root[DIRECTORY]; // Derived address cache. No logits, tags, or allocation per role.
    Cell pool[CAP];
};
static_assert(sizeof(Cell) == 40 && offsetof(Tissue, root) == HEADER && sizeof(Tissue) == 2040);
static_assert(sizeof(Tissue) <= LIMIT && sizeof(DNA) <= 320 && CAP <= 63);
enum Event { NONE, SHIFT, STALL, REBOUND, HARM, MEAL, EMPTY, SETTLE };
enum Intervention {
    KEEP = 0,
    STOP_SPLIT = 1,
    UNWIRE = 2,
    LONE = 4,
    NO_PLAN = 8,
    BILL_ONLY = 16,
    NO_PRUNE = 32,
    MASK = 64,
    NO_YOLK = 128
};
struct Change {
    int when, cut, role, individual;
};
struct World {
    U id, mode, rooms, phases, weather, danger, texture, offset;
};
struct Sensation {
    int texture;
    U coin;
};
struct Outcome {
    int type, net, next;
}; // Next skin or -1. No hidden room index.
enum Field {
    TIME,
    CASH,
    THEN,
    Y0,
    COUNT0,
    NAP,
    DIED,
    TOKEN,
    COIN,
    BEFORE,
    ACT,
    ACTIVE,
    BABY,
    MOTHER,
    RECYCLE,
    WOKE,
    HOOK,
    PRE,
    PULSE,
    NEWVOTE,
    TRIMVOTE,
    MESSAGE,
    GUIDE,
    READSET,
    POSSIBLE,
    FORWARD,
    HIT,
    READS,
    AIM,
    BET,
    ADJ,
    BURDEN,
    CHARGE,
    DRIVE,
    EMBRYO,
    EFFECT,
    TARGET,
    AFTER,
    TENSION,
    SPREAD,
    NEWSCORE,
    NEWFEAR,
    TRACEBACK,
    OUT,
    NEXT,
    NET,
    COUNT1,
    END,
    Y1,
    TRAIL,
    STARTNODE,
    STOPNODE,
    FLAG0,
    FLAG1,
    NATIVE,
    AVAILABLE,
    LOT,
    CLAIM,
    STOCK,
    TIES,
    LATE,
    SEALED,
    INTEGER,
    LASTCODE,
    FIELDS
};
struct Frame {
    int a[FIELDS];
};
enum Metric {
    ENERGY,
    SURPLUS,
    TICKS,
    STEPS,
    SLEEP,
    BASAL,
    RENT,
    MOTION,
    THINK,
    BUILD,
    PAID,
    SUBSIDY,
    FOOD,
    PAIN,
    WOUNDS,
    MEALS,
    PLATES,
    DEPLETED,
    DEAD,
    FINALCOUNT,
    MAXCOUNT,
    MITOSIS,
    PRUNED,
    SISTERS,
    WAKEN,
    JOIN,
    CALLS,
    PASS,
    PREVIEWS,
    QUERIES,
    REVISE,
    FUTURE,
    EXACT,
    ZERO,
    ATTACH,
    CROWD,
    LAG,
    BONUS,
    UNUSED,
    DIGEST,
    BAD,
    LATEWRITE,
    RICH,
    WAIT,
    METRICS
};
struct Summary {
    int a[METRICS];
};
static_assert(FIELDS == 64 && METRICS == 44);
} // namespace mg4
