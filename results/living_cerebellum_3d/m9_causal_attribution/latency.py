from run_m9 import *


@t.no_grad()
def measure():
    result = {}
    for a in [1, 2, 3]:
        net = network([101], a)
        for arm in range(1, 7):
            b = Batch([("Mantis7", 101, 1, 0)])
            grid = (classic if arm < 4 else neural)[
                json.loads(Path("dev/grid.json").read_text())[
                    f"{a}_{1 if arm < 4 else 4}"
                ]["chosen"]
            ]
            c = Controller([101], a, [arm], [grid], b, net if arm >= 4 else None)
            refs = targets(b, 1)
            rng = np.random.default_rng(101)
            s, l = b.step(a=a)
            old = b.mask * 0
            bias = rng.uniform(-0.08, 0.08, old.shape)
            ms = []
            wall = []
            for i in range(120):
                z = rng.normal(size=(1, 3, 8)).astype("f")
                noise = np.concatenate([z[:, :1] * 0, z, -z], 1)
                x = sense(s, a, rng, bias, old)
                if a == 2:
                    old = s[..., 12]
                t.cuda.synchronize()
                base = t.cuda.memory_allocated()
                t.cuda.reset_peak_memory_stats()
                start = time.perf_counter_ns()
                u = (
                    c.act(i, T(x), T(refs[i : i + 5].transpose(1, 0, 2)), T(noise))
                    .cpu()
                    .numpy()
                )
                end = time.perf_counter_ns()
                s, l = b.step(c.u.cpu().numpy(), a)
                if i >= 20:
                    ms.append((end - start) / 1e6)
                    wall.append((time.perf_counter_ns() - start) / 1e6)
                    if i == 20:
                        temp = []
                    temp.append(t.cuda.max_memory_allocated() - base)
            mem = {}
            seen = set()
            for k, x in vars(c).items():
                if t.is_tensor(x) and x.untyped_storage().data_ptr() not in seen:
                    mem[k] = x.untyped_storage().nbytes()
                    seen.add(x.untyped_storage().data_ptr())
            mem["weights"] = (
                sum(
                    v.numel() * 4
                    for v in t.load(f"raw/101_A{a}.pt", weights_only=True).values()
                )
                if arm >= 4
                else 0
            )
            mem["delay_queue"] = 32 if a == 3 else 0
            mem["current_queue"] = 32 if a == 2 else 0
            mem["ref_and_candidates"] = 32 * 12
            result[f"A{a}C{arm}"] = dict(
                mean=np.mean(ms),
                p95=np.percentile(ms, 95),
                with_step=np.mean(wall),
                bytes=mem,
                total=sum(mem.values()),
                extra_peak=max(temp),
                samples=ms,
            )
    Path("results/latency_memory.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    measure()
