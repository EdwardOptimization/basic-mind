from run_u1 import jobs, Driver, np, json, Path, time, sense
import tracemalloc, sys


def memory(o, seen):
    if id(o) in seen:
        return 0
    seen.add(id(o))
    total = sys.getsizeof(o)
    if isinstance(o, np.ndarray):
        if o.base is not None:
            total += memory(o.base, seen)
    elif isinstance(o, dict):
        total += sum(memory(k, seen) + memory(v, seen) for k, v in o.items())
    elif isinstance(o, (list, tuple)):
        total += sum(memory(x, seen) for x in o)
    elif isinstance(o, np.random.Generator):
        total += memory(o.bit_generator, seen) + memory(o.bit_generator.state, seen)
    elif hasattr(o, "__dict__"):
        total += memory(vars(o), seen)
    return total


def measure():
    stats = (
        np.array(
            [json.load(open("raw/" + k + str(s) + ".json"))["ms"] for k, s, _ in jobs]
        )
        / 1e6
    )
    report = dict(
        formal_mean_ms=stats[:, 0].mean(),
        worst_machine_p99_ms=stats[:, 3].max(),
        formal_max_ms=stats[:, 4].max(),
        profiles={},
    )
    for key in ["Rand1001", "Hex122101"]:
        data = np.load("raw/" + key + ".npz")
        a = data["learn"]
        n = (a.shape[1] - 13) // 3
        sizes = {}
        trace = np.vstack([a, data["full"]])
        timings = []
        for test in range(2):
            if test:
                tracemalloc.start()
            c = Driver(n)
            for i, r in enumerate(trace):
                if i == 2670:
                    c.finish_learning(
                        r[13 : 13 + n], r[5], sense(a[-1, :3], r[:3], r[3:5])[:3]
                    )
                t = time.perf_counter_ns()
                u = c.step(
                    r[13 : 13 + n].copy(),
                    r[13 + n : 13 + 2 * n].copy(),
                    r[5],
                    r[6:9],
                    r[9:11],
                )
                if not test:
                    timings.append((time.perf_counter_ns() - t) / 1e6)
                    if i in (149, 150, 2350, 2600, 3000, 4169):
                        sizes[i] = memory(c, set()) / 1024
                assert np.array_equal(u, r[-n:])
            if test:
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
        report["profiles"][key] = dict(
            resident_KiB=sizes,
            base_KiB=memory(c.base, set()) / 1024,
            traced_peak_KiB=peak / 1024,
            nav_ms=np.percentile(timings[2670:], [50, 95, 99, 100]).tolist(),
        )
    Path("results/latency_memory.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    measure()
