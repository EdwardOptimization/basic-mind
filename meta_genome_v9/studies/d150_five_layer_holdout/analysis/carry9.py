"""Describe the frozen observation sample, without world dynamics or new actions.
Invert the public 8-bit surface encoding just for the report. Hall legs share a code.
Classify a trace by the writer at the exact moment of its write, not by later phenotype.
"""

import numpy as np
from design150 import basekey
from score150 import write_csv
from lab9 import put


def observe(labels, world, after, f, pools):
    t = np.arange(len(f))
    post = (t >= after) & (f[:, 3] > 0)
    key = basekey(world)
    site = ((f[:, 1].astype("i8") - 1 - (key >> 17)) * pow(key | 1, -1, 256)) & 255
    assert np.all(site[post] <= 44)
    # Offsets checked independently against snapshot values for all active writers.
    z = pools[:, 40:].reshape(-1, 20, 94)
    wrote = z[:, :, 2].astype("i4") + 256 * z[:, :, 3].astype("i4")
    quiet = z[:, :, 13] == 0
    hold = z[:, :, 12].astype("i4")
    width = 2 + hold * hold // 8
    assert np.all(width <= 130)
    writer = (wrote == f[:, 0, None]) & (f[:, 0, None] > 0)
    assert np.all((writer & quiet).sum(1)[post] == f[post, 28])
    assert np.all((~writer | (z[:, :, 19] == f[:, 1, None] - 1))[post])
    wall = post & (f[:, 4] == 3)
    damage = post & (f[:, 4] == 6)
    assert np.all(site[wall | damage] < 40)
    front = (site % 8 < 2) & (site < 40)
    lock = (site % 8 == 4) & (site < 40)
    assert np.all((front | lock)[wall | damage])
    locations = []
    group = site // 8
    for i in range(5):
        for kind, mask in [("entry", front), ("lock", lock)]:
            cell = (group == i) & mask & post
            tail = cell & wall & (t % 56 != 55) & np.roll(post, -1)
            repeat = tail & (f[:, 3] == np.roll(f[:, 3], -1))
            idx = np.flatnonzero(cell)
            # A motor cell's skin is fixed during its lifetime.
            exact = z[idx, f[idx, 19] - 1, 10] == f[idx, 1] - 1
            locations.append(
                dict(
                    **labels,
                    layer=i + 1,
                    part=kind,
                    actions=len(idx),
                    same_texture=int(exact.sum()),
                    bumps=int(wall[idx].sum()),
                    bumps_same_texture=int((wall[idx] & exact).sum()),
                    eligible=int(tail.sum()),
                    retry=int(repeat.sum()),
                    damage=int(damage[idx].sum()),
                )
            )
    assert sum(x["bumps"] for x in locations) == wall.sum()
    assert sum(x["damage"] for x in locations) == damage.sum()
    b = np.flatnonzero(post & (site >= 40) & (site <= 41) & (f[:, 3] > 1))
    assert np.all(f[b, 4] == 1)
    ham = np.array([i.bit_count() for i in range(256)])
    exposure = []
    for offset in (1, 2, 8, 16, 24, 33):
        # Only compare traces that can be inspected before a subsequent action
        # within this same lap. No padding past death, rest or lap boundary.
        part = b[(b % 56) + offset < 56]
        part = part[post[part + offset]]
        before = part + offset - 1
        for kind, silent in [("motor", False), ("silent", True)]:
            mask = writer[part] & (quiet[part] == silent)
            mask_t = mask & (wrote[before] == f[part, 0, None])
            usable = mask_t & (width[before] >= offset)
            exp = mask & (width[part] >= offset)
            gone = mask & ~mask_t
            deleted = np.zeros_like(mask)
            replaced = np.zeros_like(mask)
            closer = after_expiry = by_motor = at_hall = closer_at_hall = 0
            for lag in range(1, offset):
                now = part + lag
                deleted |= mask & (f[now, 21, None] == np.arange(1, 21))
                fresh = mask & ~replaced & ~deleted & writer[now]
                protected = fresh & quiet[now] & (width[now] >= lag)
                distance = ham[z[now, :, 10] ^ z[now, :, 19]]
                old_distance = ham[z[now, :, 10] ^ z[part, :, 19]]
                assert np.all(distance[protected] < old_distance[protected])
                closer += int(protected.sum())
                after_expiry += int((fresh & quiet[now] & (width[now] < lag)).sum())
                by_motor += int((fresh & ~quiet[now]).sum())
                at_hall += int((fresh & (site[now, None] >= 42)).sum())
                closer_at_hall += int((protected & (site[now, None] >= 42)).sum())
                replaced |= fresh
            assert not np.any(deleted & mask_t)
            assert not np.any(deleted & replaced)
            assert np.array_equal(replaced, gone & ~deleted)
            assert closer + after_expiry + by_motor == int(replaced.sum())
            exposure.append(
                dict(
                    **labels,
                    offset=offset,
                    writer=kind,
                    observed=len(part),
                    events=int(mask.any(1).sum()),
                    sources=int(mask.sum()),
                    initial_window=int(exp.sum()),
                    unchanged=int(mask_t.sum()),
                    valid=int(usable.sum()),
                    demoted_or_promoted=int(
                        (mask & (quiet[before] != silent) & ~deleted).sum()
                    ),
                    deleted=int(deleted.sum()),
                    overwritten_live=int((gone & ~deleted).sum()),
                    expired_retained=int((mask_t & ~usable).sum()),
                    priority_writes=closer,
                    silent_expired_writes=after_expiry,
                    motor_writes=by_motor,
                    hallway_writes=at_hall,
                    priority_hall=closer_at_hall,
                )
            )
    return locations, exposure


def save(out, loc, carry):
    write_csv(out / "sites.csv", loc)
    write_csv(out / "retention.csv", carry)
    summary = {}
    for name, records, keys in [
        ("sites", loc, ["field", "layer", "part"]),
        ("traces", carry, ["field", "offset", "writer"]),
    ]:
        grouped = {}
        metrics = list(records[0])[5:]
        for row in records:
            key = tuple(row[k] for k in keys)
            x = grouped.setdefault(key, {k: 0 for k in metrics})
            for metric in metrics:
                x[metric] += int(row[metric])
        summary[name] = [
            dict(**dict(zip(keys, k)), **values)
            for k, values in sorted(grouped.items())
        ]
    for row in summary["traces"]:
        assert row["sources"] == sum(
            row[m] for m in ("valid", "overwritten_live", "expired_retained", "deleted")
        )
    put(out / "carry.json", summary)
