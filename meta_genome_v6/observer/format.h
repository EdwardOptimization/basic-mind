#pragma once
#include <cstddef>
#include <cstdint>
// The reference and accelerator share only these wire declarations and constants.
namespace mg6 {
using U = uint32_t;
using Bits = uint64_t;
using Byte = uint8_t;
using Signed = int8_t;
using Short = uint16_t;
constexpr int CAL = 240, START = 1200 * CAL, YOLK = 3840, TERM = 128, BASE = 96, TAX = 480, BOND = 60,
              READ = 8;
constexpr int GENES = 512, LIMIT = 3072, FAN = 5;
struct alignas(4) DNA {
    Signed w[GENES];
};
struct Edge {
    Byte source, lock, strength, idle;
    Signed q[6];
};
struct Cell {
    Signed q[6];                                     // 0
    Byte fear[6];                                    // 6
    Signed gene[6];                                  // 12 intracellular state
    Byte input, hold, motor, gate, ligand, receptor; // 18..23 expressed from DNA and gene
    Byte skin, visits, tried, strain;                // 24
    Short touched, born, stamp, origin;              // 28
    Byte signal, hops, move, burst;                  // 36
    Signed pulse, value;                             // 40
    Byte regulation, tuned;                          // 42
    Edge syn[FAN];                                   // 44
};
constexpr int HEADER = 32, CAP = (LIMIT - HEADER) / sizeof(Cell);
struct Tissue {
    int energy;
    Short age, yolk;
    Bits live;
    Byte size, last, cursor, ready, ache;
    Signed mood;
    Byte folded, rest;
    int axons, writes;
    Cell pool[CAP];
};
static_assert(sizeof(Edge) == 10 && sizeof(Cell) == 94 && offsetof(Cell, syn) == 44);
static_assert(offsetof(Tissue, pool) == HEADER && sizeof(Tissue) == 3040 && sizeof(Tissue) <= LIMIT);
static_assert(sizeof(DNA) == 512 && CAP == 32);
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
    NODIFF = 4096,
    BILL_ONLY = 8192,
    FLATTEN = 16384,
    FREEZE = 32768,
    SHORT8 = 65536,
    NO_BACKGROUND = 131072,
    PERMUTE = 262144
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
    EXISTING,
    UNSHIFTED,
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
    REGULATED,
    MUTED,
    CLAMPED,
    AFF_INPUT,
    TAU,
    EFFERENT,
    REWRITE,
    SOURCE_GAP,
    INPUT_GAP,
    EMITTED,
    INGRESS,
    BACKGROUND,
    RELAY_SRC,
    RELAY_PIN,
    RELAY_AGE,
    RELAY_CODE,
    VIRTUAL,
    EXTRA,
    VIRTUAL_SOURCE,
    RESIDUE,
    LOCAL_DIFF,
    STAMP,
    CARRIER_AGE,
    VOLTAGE,
    WRITTEN,
    OLD_FATE,
    NEW_FATE,
    INPUT_FIT,
    AGE_MAX,
    HYPOTHESIS,
    POST_DIRECT,
    REFRACT,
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
    HADLINK,
    NATURALFIT,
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
    ALTERED,
    RECODE,
    HELD20,
    DELAY20,
    BG_WRITES,
    BG_DELAY,
    LATCH,
    OUTWARD,
    DEVELOPMENT,
    FACET,
    DRIFT,
    NEAR,
    OLDLINK,
    CHEMFAIL,
    OVERTURN,
    TOTALCODE,
    METRICS
};
struct Summary {
    int a[METRICS];
};
static_assert(FIELDS == 128 && METRICS == 80);
} // namespace mg6
