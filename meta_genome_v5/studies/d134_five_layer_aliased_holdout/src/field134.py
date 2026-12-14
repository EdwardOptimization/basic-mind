"""No candidate scoring. Verify time, stock, hidden state, body growth and reception history per life."""

from docket134 import *
from audit5 import H, audit_binary, recalc
from receipts5 import COLUMNS, compile_readers, recover, receipt_totals
from kinship5 import K, build_kin, analyze


def schema(tag):
    body = re.search(r"enum " + tag + r"\s*\{([^}]+)\}", (SRC / "referee134.cc").read_text()).group(1)
    return {v.strip().lower(): j for j, v in enumerate(body.split(",")[:-1])}


Y = schema("Counter")
L = schema("Terrain")
LABELS = dict(
    summary=METRIC, graph=list(H), post=list(Y), terrain=list(L), ancestry=list(K), sensory=COLUMNS
)
ORDERED = list(LABELS)


def compiler(tmp):
    out = Path(tmp).resolve() / "referee.so"
    assert not out.exists()
    subprocess.run(
        [
            "g++",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c++17",
            "-O3",
            "-fopenmp",
            "-fPIC",
            "-shared",
            str(SRC / "referee134.cc"),
            "-o",
            str(out),
        ],
        check=True,
    )
    return out


def suites(tmp):
    return audit_binary(tmp), compile_readers(tmp), compiler(tmp), build_kin(tmp)


@functools.lru_cache(None)
def court(path):
    fun = ct.CDLL(str(Path(path).resolve())).territory
    fun.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3 + [ct.c_void_p] * 2 + [ct.c_int] * 2
    fun.restype = ct.c_int
    return fun


def verify_world(path, w, f, cut, score):
    ticks, n, p, k = f.shape
    assert f.dtype == "i4" and k == 96 and w.shape == (n, 8) and w.dtype == "u4"
    assert cut.shape == (n,) and cut.dtype == "i4" and score.shape == (n, p, 64)
    assert all(v.flags.c_contiguous for v in (w, f, cut))
    post = np.empty((n, p, len(Y)), "i4")
    terrain = np.empty((n, p, 7, 5, len(L)), "i4")
    bad = court(path)(
        w.ctypes.data,
        f.ctypes.data,
        cut.ctypes.data,
        n,
        p,
        ticks,
        post.ctypes.data,
        terrain.ctypes.data,
        len(Y),
        7 * 5 * len(L),
    )
    if bad:
        raise ValueError(("terrain", bad))
    s = lambda k: score[..., M[k]]
    z = lambda k: post[..., Y[k]]
    a = lambda k: terrain[..., L[k]]
    field = lambda k: a(k).sum((2, 3), dtype="i8")
    eq(z("whole"), s("ticks"))
    eq(z("post_n"), np.maximum(0, s("ticks") - cut[:, None]))
    eq(z("end_n"), np.maximum(0, s("ticks") - (ticks - 1024)))
    eq(z("pre_n"), np.minimum(512, np.maximum(0, s("ticks") - 1536)))
    eq(z("end_lock"), z("end_c") * 4 + z("end_e"))
    eq(z("end_paid"), z("end_cell") + z("end_bind"))
    eq(z("claimed"), field("full"))
    eq(z("last_needs"), field("blocked"))
    eq(z("outside") + field("food_rich") + field("food_small"), s("food"))
    eq(field("burn"), s("pain"))
    eq(field("toxic"), s("wounds"))
    eq(field("shared"), s("crowd"))
    eq(field("late_rich") + field("late_small"), s("depleted"))
    assert np.all(z("post_1") <= z("post_first"))
    assert np.all(z("claimed") <= z("eligible")) and np.all(z("claimed") <= z("all_latch"))
    assert np.all(z("top_five") <= z("claimed"))
    assert np.all(a("strike") <= a("gate_visit")) and np.all(a("gate_visit") <= a("enter"))
    assert np.all(a("open_first") <= a("open")) and np.all(a("open") <= a("strike"))
    assert np.all(a("open") + a("bypass") + a("blocked") <= a("enter"))
    assert np.all(a("enter")[..., 1:] <= (a("open") + a("bypass"))[..., :4])
    if (w[:, 1] < 3).all():
        eq(a("open_first")[:, :, 1:, 0].sum(-1), z("post_1"))
        eq(a("strike")[:, :, 1:, 0].sum(-1), z("post_first"))
        eq(a("first_edge")[:, :, 1:, 0].sum(-1), z("post_hit"))
        eq(field("open"), s("rich"))
        eq(field("open") + field("bypass"), s("plates"))
    return post, terrain


def evidence(paths, bank, ids, w, ch, boundary, summary, f, b):
    graph, receipts, field, kin = paths
    receipt_totals(receipts, f, ch, 32, summary)
    audit = recalc(graph, summary, f, b, ch)
    post, terrain = verify_world(field, w, f, boundary, summary)
    family = analyze(kin, f, boundary, summary)
    eq(family[..., K["lj"]], audit[..., H["link_other"]])
    for x, y in (("a", "motor"), ("z", "motor_old")):
        eq(family[..., [K[i + x] for i in "fbl"]].sum(-1), audit[..., H[y]])
    # A sealed observer does not receive any interventions or deployment locks.
    # Also test all other unrestricted roles, including reacting opponents.
    masked = np.isin(ids % 10, [2, 3, 5, 7])
    seat = np.arange(ids.shape[1])
    masked |= (ch[:, 1:2] != 0) & (ch[:, 2:3] == seat)
    obs = recover(receipts, f, b, bank[ids], 32, summary, ~masked)
    eq(obs[..., 0] != 0, ~masked)
    if ids.shape[1] == 6:
        assert np.all(obs[:, :, 0].astype(bool).sum(1) == 4 - (ch[:, 1] != 0))
    return dict(summary=summary, graph=audit, post=post, terrain=terrain, ancestry=family, sensory=obs)
