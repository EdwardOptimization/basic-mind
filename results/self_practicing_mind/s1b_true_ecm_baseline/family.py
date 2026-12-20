"""Post-lock correction of family size. Preserve every locked comparison."""
from analysis import tables, holm


def requested_family(full):
    result = full[full.test != "recruit"].copy()
    assert len(result) == 20
    for col in ("p", "w"):
        result[col + "_holm"] = holm(result[col])
    return result


if __name__ == "__main__":
    data = tables()
    data["locked_22"] = data["contrasts"]
    data["contrasts"] = requested_family(data["locked_22"])
    for key, frame in data.items():
        frame.to_csv(f"results/{key}.csv", index=False)
