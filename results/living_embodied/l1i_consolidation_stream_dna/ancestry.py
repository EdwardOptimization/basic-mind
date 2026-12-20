"""Check all candidate genomes without loading validation records."""

from lab import *
import ast


def replay_selection(run, gens):
    path = Path(f"raw/v{run}") if run < 3 else Path(".")
    tree = ast.parse((path / "lab.py").read_text())
    arrays = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("initial", "scale")
        ):
            arrays[node.targets[0].id] = torch.tensor(
                ast.literal_eval(node.value.args[0]), dtype=torch.float32, device="cuda"
            )
    root = arrays["initial"]
    pool = [root[None, :], root[None, :]]
    random = [
        torch.Generator(device="cuda").manual_seed(72000 + 100 * run + a)
        for a in [0, 1]
    ]
    for gen in range(gens + 1):
        with np.load(f"raw/run{run}_gen{gen}.npz") as record:
            population = record["dna"].reshape(2, -1, len(root))
            for arm in [0, 1]:
                previous = pool[arm]
                if gen == 0:
                    p = previous
                else:
                    rng = random[arm]
                    ix = torch.randint(
                        len(previous), (10,), device="cuda", generator=rng
                    )
                    mutation = torch.randn(
                        (10, len(root)), device="cuda", generator=rng
                    )
                    p = previous[ix] + arrays["scale"] * mutation * (
                        1 - 0.65 * (gen - 1) / gens
                    )
                    p[0] = previous[0]
                assert np.array_equal(population[arm], p.cpu().numpy()), (run, gen, arm)
                rank = torch.tensor(record["score"][arm], device="cuda").argsort(
                    descending=True
                )
                pool[arm] = p[rank[:3]]


if __name__ == "__main__":
    for i, g in enumerate((10, 12), 1):
        replay_selection(i, g)
