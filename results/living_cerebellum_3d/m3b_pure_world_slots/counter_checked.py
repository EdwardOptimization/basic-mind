from run_m3b import *
import inspect, ast


@t.no_grad()
def counter():
    assert list(inspect.signature(SlotBank.observe).parameters) == [
        "self",
        "errors",
        "work",
    ]
    tree = ast.parse(inspect.getsource(SlotBank))
    assert {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    } <= set(
        "self np deque int float len min max writable errors work sq v h loss k key blocks best w distance tuple".split()
    )
    net = init(1)
    rng = np.random.default_rng(888)
    total = changes = writes = 0
    for name in NAMES:
        d = np.load(f"dev/1_{name}.npz")
        bodies = [World(name, 1, j, "A") for j in range(4)]
        A = T(np.stack([b.A for b in bodies]))

        def sense(items):
            return [T(np.stack(x)) for x in zip(*items)]

        s, R = sense([b.obs() for b in bodies])
        pairs = [(Causal(s, net), [SlotBank(True) for b in bodies]) for _ in range(2)]
        for i, u in enumerate(d["motor"][:, :4]):
            if i and i % L == 0:
                for b in bodies:
                    b.switch(SEQ[i // L])
            z, Q = sense([b.step(v) for b, v in zip(bodies, u)])
            evidence_bytes = []
            for variant, (c, banks) in enumerate(pairs):
                x, y = s.clone(), z.clone()
                if variant:
                    for a in (x, y):
                        a[..., 12] = T(rng.normal(0, 1000, a.shape[:-1]))
                err = evidence(
                    c, x, T(u), A, R, banks, [v.cpu().numpy() for v in c.state()]
                )
                err -= y.cpu().numpy()[None, ..., :11]
                c.update(x, T(u), A, R, y, i, 4)
                st = [v.cpu().numpy() for v in c.state()]
                act = []
                for j, b in enumerate(banks):
                    prev = b.active
                    act.append(
                        b.observe(err[: len(b.slots) + 2, j], [v[j] for v in st])
                    )
                    if variant:
                        changes += int(prev != b.active)
                evidence_bytes.append(
                    [v.tobytes() for v in [err, *st]]
                    + [act, [len(b.slots) for b in banks]]
                )
            assert evidence_bytes[0] == evidence_bytes[1]
            total += 4
            s, R = z, Q
        writes += sum(len(b.slots) for b in pairs[0][1])
    assert changes and writes
    return dict(
        noisy_transitions=total, switches=changes, writes=writes, byte_mismatches=0
    )


if __name__ == "__main__":
    print(counter())
