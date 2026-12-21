"""Open-loop brain comparison. Synthetic and native sensor tapes never use a GPU rollout."""

import runtime
import numpy as np
import warp as wp
from native import build, ptr
from protocol import streams
from warp_brain import Brain, A, S, T, change, decode


@wp.kernel
def feed(t: int, xs: T, ns: T, x: A, eps: A):
    j, i = wp.tid()
    x[j, i] = xs[t, j, i]
    if j < eps.shape[0]:
        eps[j, i] = ns[t, j, i]


@wp.kernel
def save(t: int, syn: S, action: A, out: T, history: T):
    j, k, i = wp.tid()
    if k == 0:
        out[t, j, i] = action[j, i]
    if i == 0:
        for p in range(5):
            history[t, j, k * 5 + p] = syn[p, j, k, i]


@wp.kernel
def symmetry(b: A, z: A, out: A):
    i = wp.tid()
    a = change(b, 0, z[i, 0], z[i, 1], z[i, 2], z[i, 3], z[i, 4], z[i, 5])
    for j in range(3):
        out[i, j] = a[j]


def sequence(lib, g, n, real, rng):
    T = 500
    D = 3 * n + 14
    if real:
        tape, goals = streams(8001, n)
        x = np.zeros((T, D), "f")
        row = np.zeros(10)
        lib.evaluate(
            0 if n == 8 else 3,
            0,
            0,
            ptr(g),
            ptr(tape[0]),
            ptr(goals[0]),
            ptr(row),
            ptr(x),
        )
        eps = tape[0, :T, 41 : 41 + n].copy()
    else:
        x = rng.normal(0, 0.18, (T, D)).astype("f")
        x[:, 3 * n] += 1
        x[:, -3:-1] = np.column_stack(
            [np.cos(np.arange(T) * 0.02), np.sin(np.arange(T) * 0.02)]
        )
        eps = rng.standard_normal((T, n))
    ref = np.empty((T, n))
    syn = np.empty((T, n, 105))
    lib.trace(n, T, ptr(g), ptr(x), ptr(eps), ptr(ref), ptr(syn))
    perms = [np.arange(n)]
    while len(perms) < 49:
        p = rng.permutation(n)
        if not any(np.array_equal(p, k) for k in perms):
            perms.append(p)
    batch = np.stack(
        [x[:, np.r_[p, p + n, p + 2 * n, np.arange(3 * n, D)]] for p in perms], axis=-1
    )
    xs = wp.array(np.ascontiguousarray(batch), dtype=float)
    ns = wp.array(
        np.ascontiguousarray(np.stack([eps[:, p] for p in perms], axis=-1), "f"),
        dtype=float,
    )
    b = Brain(49, n, "A")
    b.birth(np.tile(g, (49, 1)))
    assert not b.syn.numpy().any()
    b.flags.fill_(1)
    out = wp.empty((T, n, 49))
    history = wp.empty((T, n, 105))
    for t in range(T):
        wp.launch(feed, (D, 49), [t, xs, ns, b.x, b.eps])
        b.tick()
        wp.launch(save, (n, 21, 49), [t, b.syn, b.out, out, history])
    u = out.numpy()
    err = np.abs(history.numpy() - syn).reshape(T, n, 21, 5).max((0, 1, 2))
    return dict(
        action=float(np.max(abs(u[:, :, 0] - ref))),
        synapse=err.tolist(),
        perm=float(
            max(
                np.max(abs(u[:, :, i] - u[:, p, 0])) for i, p in enumerate(perms[1:], 1)
            )
        ),
    )


def check(lib):
    g = np.load(runtime.B2 / "raw/infant_streamdna.npz")["g"]
    rng = np.random.default_rng(71234)
    results = {}
    for n in (8, 6):
        for real in (False, True):
            key = f"{n}_{'real' if real else 'synthetic'}"
            results[key] = sequence(lib, g, n, real, rng)
            print(key, results[key], flush=True)
    z = rng.normal(size=(100000, 6)).astype("f")
    z[:, 4:] = np.abs(z[:, 4:])
    # Same compiled expression for all three evaluations. Pairing two
    # expressions in one thread can change CUDA FMA contraction asymmetrically.
    tests = np.tile(z, (3, 1))
    tests[len(z) : 2 * len(z), :4] *= -1
    tests[2 * len(z) :, :4] = 0
    out = wp.empty((len(tests), 3))
    wp.launch(
        symmetry,
        len(tests),
        [
            wp.array(decode(g[None], "A"), dtype=float),
            wp.array(tests, dtype=float),
            out,
        ],
    )
    a, m, q = out.numpy().reshape(3, -1, 3)
    residual = np.array([np.abs(a + m).max(), np.abs(q).max()])
    b = Brain(9, 8, "A")
    b.birth(np.tile(g, (9, 1)))
    x = np.zeros((38, 9), "f")
    x[[24, 35]] = 1
    for k, idx in enumerate((25, 26, 28, 29)):
        x[idx, 2 * k : 2 * k + 2] = [0.25, -0.25]
    b.x.assign(x)
    b.tick()
    v = b.f.numpy()[16:]
    mirror = np.abs(v[:, :8:2] + v[:, 1:8:2]).max()
    axes = np.diag(v[:4, :8:2])
    print("symmetry", axes, mirror, v[:, -1], residual)
    assert (
        (axes > 0).all() and mirror == 0 and not v[:, -1].any() and not residual.any()
    )
    return dict(
        streams=results,
        permutations=48,
        ticks=500,
        cases=len(z),
        odd=float(residual[0]),
        drift=float(residual[1]),
        posture=axes.tolist(),
        mirror=float(mirror),
    )


if __name__ == "__main__":
    from gpu_engine import init
    import json

    init()
    audit = check(build())
    open("results/math.json", "w").write(json.dumps(audit, indent=2))
