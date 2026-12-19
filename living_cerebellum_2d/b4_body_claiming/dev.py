from blind_wrapper import *
from claimer import claim, excite
import itertools


@t.no_grad()
def calibrate():
    rows = []
    for amp, block in itertools.product([0.28, 0.36], [80, 125]):
        trials = []
        for seed, n in itertools.product([1, 2], [3, 4]):
            body = BlindBodyWrapper(seed, n, 1)
            u = excite(n, B, amp, block)
            trials.append((body, u, body.start(u)))
        for hp in itertools.product([0, 1], [0, 1], [-1, 0, 1]):
            values = []
            for body, u, x in trials:
                p, s, a, k = claim(u, x, hp)
                values.append(scores(p, s, a, body))
            m = t.cat(values).mean(0).tolist()
            rows.append((4 * m[0] + m[1] + sum(m[2:]), [amp, block, *hp], m))
        print(amp, block, max(rows), flush=True)
    check_mode()
    Path("dev.json").write_text(
        json.dumps(dict(rows=rows, best=max(rows)[1], calls=calls), indent=2)
    )


if __name__ == "__main__":
    calibrate()
