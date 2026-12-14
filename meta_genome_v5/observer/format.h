#pragma once
#include <cstdint>
#include <cstddef>
// The reference and accelerator share only these wire declarations and constants.
namespace mg5 {
using U = uint32_t;
using Bits = uint64_t;
using Byte = uint8_t;
using Signed = int8_t;
using Short = uint16_t;
constexpr int CAL = 240, START = 1200 * CAL, YOLK = 3840, TERM = 128, BASE = 96, TAX = 480, BOND = 60,
              READ = 8;
constexpr int GENES = 384, LIMIT = 2560, FAN = 3;
struct alignas(4) DNA {
    Signed w[GENES];
};
struct Edge {
    Byte source, lock, strength, idle;
    Signed q[6];
};
struct Cell {
    Signed q[6];
    Byte fear[6], to[6], conf[6];
    Byte skin, peer, strain, visits, tried, ligand, receptor, carry;
    Signed asym, pulse, yield;
    Byte hops;
    Short touched, born;
    Edge syn[FAN];
};
constexpr int HEADER = 32, DIRECTORY = 256, CAP = (LIMIT - HEADER - DIRECTORY) / sizeof(Cell);
struct Tissue {
    int energy;
    Short age, yolk;
    Bits live;
    Byte size, last, trace, move, ache;
    Signed mood;
    Byte cursor, ready;
    int axons, sent;
    Byte root[DIRECTORY]; // cache to the head of same-texture lists
    Cell pool[CAP];
};
static_assert(sizeof(Edge) == 10 && sizeof(Cell) == 70 && offsetof(Cell, syn) == 40);
static_assert(offsetof(Tissue, root) == HEADER && offsetof(Tissue, pool) == 288 && sizeof(Tissue) == 2528);
static_assert(sizeof(Tissue) <= LIMIT && sizeof(DNA) <= 384 && CAP == 32);
enum Event { NONE, SHIFT, STALL, REBOUND, HARM, MEAL, EMPTY, SETTLE };
enum Intervention {
    KEEP = 0,
    STOP_SPLIT = 1,
    SILENT = 2,
    LONE = 4,
    NO_PLAN = 8,
    SCRAMBLE = 16,
    NO_PRUNE = 32,
    MASK = 64,
    NO_YOLK = 128,
    NO_EDGE = 256,
    NO_TRIM = 512,
    NO_DEATH = 1024,
    FLAT = 2048,
    NO_RELAY = 4096,
    BILL_ONLY = 8192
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
    EDGES0,
    EDGES1,
    BINDCOST,
    SNIP,
    DROPPED,
    TRIMMED,
    HARVEST,
    CONTACT,
    ORIGIN,
    TAG,
    TRUE_TAG,
    DONOR,
    AFFINITY,
    GROW,
    SPINE,
    POWER,
    GAIN,
    CASCADE,
    HEIGHT,
    RECEPTOR,
    RELEASE,
    BLEND,
    PLASTIC,
    REDIRECT,
    SYNDELTA,
    POTENT,
    WEAK,
    DENDRITE,
    MEMORY,
    FIRSTPICK,
    REWIRED,
    INBOUND,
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
    LASTEDGES,
    MAXEDGES,
    LEASE,
    INSTALL,
    SEVER,
    INCIDENT,
    RX,
    MOVED,
    HOPS,
    DEPTH,
    MATCHES,
    BOUND,
    MULTI,
    PUMP,
    FADE,
    MODIFIED,
    SWAPS,
    INFLUENCE,
    RETURNED,
    HASGROW,
    METRICS
};
struct Summary {
    int a[METRICS];
};
static_assert(FIELDS == 96 && METRICS == 64);
} // namespace mg5
