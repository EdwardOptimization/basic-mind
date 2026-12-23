from formal import *
import csv, itertools, io, math

columns = "K,silent_u_rms,ood_silence_rate,ood_u_rms,U_life,cos,strict,silent_u_max,veto_max,pred_r2_fam,pred_r2_ood,surprise_fam,surprise_ood,error,Xp,Xm,Yp,Ym,Yawp,Yawm".split(
    ","
)


def table(fields, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(fields)
    w.writerows(rows)
    return buf.getvalue()


def read():
    return {
        (b, c): np.load(f"raw/{b}_{c}.npz")["metrics"]
        for b in all_bodies
        for c in cases
    }


def profiles():
    full = []
    summary = []
    for j, d in enumerate(champions()):
        r = np.zeros(92)
        lib.profile(p(d), j // 3, p(r))
        a = r[:64]
        direction = (
            "flat" if a[0] == a[-1] else ("L_slow" if a[0] < a[-1] else "R_slow")
        )
        summary.append(
            [
                names[j],
                min(a),
                max(a),
                max(a) / min(a),
                direction,
                a[0],
                a[-1],
                r[64],
                int(np.argmin(a)),
                int(np.argmax(a)),
                math.log1p(-max(a)) / math.log1p(-min(a)),
            ]
        )
        for args, z in zip(
            itertools.product([0, 0.25, 0.5], [-1, 0, 1], [-1, 0, 1]), r[65:]
        ):
            full.append([names[j], *args, z])
    return {
        "morphogen.csv": table(
            "name,min,max,ratio_1overAlpha,endpoint,alpha_L,alpha_R,g_shunt,imin,imax,ratio_discrete".split(
                ","
            ),
            summary,
        ),
        "synapse.csv": table(
            ["name", "normalized_pre", "post", "pred", "pred_lr_times_cell_at_w0"], full
        ),
    }


def contrasts(data):
    def val(b, c, i, j=0):
        x = data[b, c][i * 3 : i * 3 + 3]
        return (x[:, :, j] if j >= 0 else x[:, :, 12] - x[:, :, 11]).mean(0)

    for b in all_bodies:
        for i, j in itertools.combinations(range(3), 2):
            for ix in [0, 5, 6, 1, 2, 3, 4, -1, 20]:
                case = "long" if ix == 20 else "N64"
                k = 0 if ix == 20 else ix
                yield (
                    (
                        b,
                        "ABC"[i] + "-" + "ABC"[j],
                        ("surprise_gap" if ix == -1 else columns[k]) + "_" + case,
                    ),
                    val(b, case, i, k) - val(b, case, j, k),
                )
        for i in range(3):
            for x, y in [
                ("N64", "N32"),
                ("N128", "N64"),
                ("N128", "N32"),
                ("N64", "long"),
            ]:
                yield (b, "ABC"[i], "K_" + x + "-" + y), val(b, x, i) - val(b, y, i)
        for ctrl in controls:
            yield (b, "A", "K_normal-" + ctrl), val(b, "N64", 0) - val(b, ctrl, 0)
    for i in range(3):
        yield (
            ("transfer", "ABC"[i], "K_train-hex"),
            (val("quad", "N64", i) + val("crawler", "N64", i)) / 2
            - val("hex", "N64", i),
        )


def exact(d):
    v = d[d != 0]
    a = np.abs(v)
    ranks = [int((a < x).sum() + (a <= x).sum() + 1) for x in a]
    positive = sum(t for t, z in zip(ranks, v) if z > 0)
    tail = min(positive, sum(ranks) - positive)
    counts = [1] + [0] * tail
    for t in ranks:
        for j in range(tail, t - 1, -1):
            counts[j] += counts[j - t]
    return len(v), positive / 2, min(1.0, 2 * sum(counts) / 2 ** len(v))


def outputs():
    data = read()
    out = profiles()
    rows = []
    for (b, c), a in data.items():
        for n, z in zip(names, a):
            avg = z.mean(0)
            avg[7:9] = z[:, 7:9].max(0)
            rows.append([b, c, n, *avg])
    out["summary.csv"] = table(["body", "case", "champion"] + columns, rows)
    rows = [[*key, float(d.mean()), *exact(d)] for key, d in contrasts(data)]
    assert len(rows) == 129
    level = 0
    for i, row in enumerate(sorted(rows, key=lambda r: r[6])):
        level = max(level, min(1, row[6] * (len(rows) - i)))
        row.extend([level, int(level <= 0.05)])
    out["paired_holm.csv"] = table(
        "body,contrast,metric,mean_diff,n_nonzero,Wplus,p,holm,reject".split(","), rows
    )
    return out


if __name__ == "__main__":
    checklocks("exam.sha256")
    for f, text in outputs().items():
        Path("results/" + f).write_text(text)
