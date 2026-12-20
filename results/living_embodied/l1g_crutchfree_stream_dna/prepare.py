from verify import *
import shutil

shutil.copyfile("raw/d20.npz", "raw/stream_dna.npz")
shutil.copyfile("results/evolution_d.csv", "results/evolution.csv")
shutil.copyfile("results/dev_d20.csv", "results/summary.csv")
rows = []
for v in records("results/summary.csv"):
    rows.append(
        {
            k: (
                x
                if k == "arm"
                else int(x)
                if k in ["seed", "storm", "fallen", "lag", "forget"]
                else float(x)
            )
            for k, x in v.items()
        }
    )
write_csv("contrasts", contrasts(rows))
write_csv("unseen_rear_summary", [], list(rows[0]))
print(evaluate(rows, records("results/evolution.csv")))
