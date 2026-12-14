"""Render only descriptive bookkeeping for the audit. All formal decisions stay in score/."""

from pathlib import Path
import json
import sys
from mechanism9 import rows

fields = ("solo", "pvp")
cn = dict(solo="单机", pvp="六人")


def table(names, lines):
    def format_line(line):
        assert len(names) == len(line)
        return "|" + "|".join(map(str, line)) + "|"

    return "\n".join(
        [
            format_line(names),
            format_line(["---"] + ["---:"] * (len(names) - 1)),
            *(format_line(x) for x in lines),
        ]
    )


def compact(a):
    return f"{a:,.2f}".replace("-", "−")


def sections(root, old):
    dx = root / "diagnostics"
    comp = {
        (r["field"], r["version"], r["metric"]): r for r in rows(dx / "comparison.csv")
    }

    def comparisons(cols):
        def item(r):
            return f"{int(r['numerator']):,}/{int(r['denominator']):,} ({float(r['ratio']):.2%})"

        return table(
            ["口径", "v8 单机", "v9 单机", "v8 六人", "v9 六人"],
            [
                [title] + [item(comp[f, v, m]) for f in fields for v in ("v8", "v9")]
                for title, m in cols
            ],
        )

    tabs = {}
    tabs["return"] = comparisons(
        [
            ("首次换律后开趟 / 计划趟", "post_started"),
            ("寿终存活 / 出生", "survived"),
            ("返回后立刻再入 / 可观察", "post_reentry"),
            ("死路动作下界 / 动作", "post_loop_floor"),
            ("退回点静止 / 退回点动作", "post_retreat_stall"),
            ("全部静止 / 动作", "post_stall"),
        ]
    )
    tabs["funnel"] = comparisons(
        [
            ("末锁到达 / 已开趟", "post_arrival"),
            ("双栓齐全 / 到达", "eligible_on_arrival"),
            ("有 b 写入 / 合格首发", "written_b"),
            ("原写入仍在 / 已写", "retained_per_write"),
            ("仍在且未过期 / 已写", "valid_per_write"),
            ("直接读 b / 合格首发", "read_per_eligible"),
            ("含静默来源 / 直接读 b", "silent_in_read"),
            ("同拍双读 / 合格首发", "dual"),
            ("两维各自能改地址 / 双读", "both_address_bits"),
            ("四个地址互异 / 双读", "four_addresses"),
            ("相反 b 答对 / 已配对出手", "paired_success"),
        ]
    )
    masks = rows(dx / "masks.csv")
    tabs["masks"] = table(
        [
            "版本",
            "初代零位",
            "末代零位",
            "冠军零位",
            "每次选择均值 pp",
            "选择累计 pp",
            "抽样 pp",
            "突变 pp",
            "净变 pp",
        ],
        [
            [
                x["version"],
                f"{x['initial']}/12288",
                f"{x['terminal']}/12288",
                f"{x['champion_zero']}/64",
                *(
                    f"{float(x[k]):+.4f}"
                    for k in [
                        "selection_pp_per_gen",
                        "selection_pp",
                        "sampling_pp",
                        "mutation_pp",
                        "net_pp",
                    ]
                ),
            ]
            for x in masks
        ],
    )
    combat = {}
    for ver, where in [("v8", old), ("v9", root)]:
        for r in rows(where / "score/gates.csv"):
            if r["group"] == "battle":
                combat[ver, r["field"], r["name"]] = r
    lines = []
    for role in [
        "tuned",
        "nosynapse",
        "nodiff",
        "singlespine",
        "unicell",
        "blank",
        "sham",
    ]:
        cells = [role]
        for field in fields:
            for ver in ("v8", "v9"):
                h = combat[ver, field, role]
                cells.append(
                    compact(float(h["delta"]))
                    + (" ✓" if h["pass_gate"] == "True" else "")
                )
        lines.append(cells)
    tabs["battle"] = table(
        ["主组减对手，每生卡", "v8 单机", "v9 单机", "v8 六人", "v9 六人"], lines
    )
    lines = []
    for where in fields:
        for y in rows(dx / "paired.csv"):
            if y["field"] != where:
                continue
            k = y["role"]
            if k == "main" and y["comparison"] == "tuned":
                k = "main 遇 tuned"
            elif k == "main" and y["comparison"] == "flatten_grn":
                if where == "solo":
                    continue
                k = "完整 main"
            elif k not in [
                "tuned",
                "nodiff",
                "flatten_grn",
                "pool_ctx",
                "echo",
                "no_bootstrap",
                "mute_silent",
                "narrow",
            ]:
                continue
            lines.append(
                [
                    cn[where],
                    k,
                    *(
                        compact(float(y[l]))
                        for l in ["R", "early_net", "post_net", "clip"]
                    ),
                    f"{int(y['post_starts']):,}",
                    compact(float(y["post_food_per_start"])),
                    *(
                        f"{float(y[l]):.2%}"
                        for l in [
                            "post_wall",
                            "post_damage_rate",
                            "post_still",
                            "reentry",
                        ]
                    ),
                ]
            )
    tabs["energy"] = table(
        [
            "场",
            "角色",
            "R",
            "换律前净额",
            "换律后净额",
            "截零差",
            "换律后开趟",
            "食物/开趟",
            "撞墙",
            "受伤",
            "静止",
            "再入",
        ],
        lines,
    )
    trace = json.loads((dx / "carry.json").read_bytes())
    tabs["writers"] = table(
        [
            "场",
            "写入时",
            "写入源",
            "写入时窗 ≥33",
            "有效",
            "留存过期",
            "已被覆盖",
            "尚有效但更匹配",
            "其中走廊",
            "到期后静默覆写",
            "运动覆写",
            "被删",
        ],
        [
            [
                cn[f],
                "静默" if x["writer"] == "silent" else "运动",
                *(
                    x[key]
                    for key in [
                        "sources",
                        "initial_window",
                        "valid",
                        "expired_retained",
                        "overwritten_live",
                        "priority_writes",
                        "priority_hall",
                        "silent_expired_writes",
                        "motor_writes",
                        "deleted",
                    ]
                ),
            ]
            for f in fields
            for x in trace["traces"]
            if x["field"] == f and x["offset"] == 33
        ],
    )

    def tally(f, tag, k):
        return sum(
            x[tag] for x in trace["sites"] if x["field"] == f and x["layer"] in k
        )

    wall = json.loads((dx / "wall_totals.json").read_bytes())
    tabs["wall"] = table(
        [
            "场",
            "实际动作",
            "撞墙",
            "第一层",
            "第二层",
            "前两层占比",
            "可观察后重复",
            "同槽同行重复",
            "前后均等于目标",
            "其中严格领先",
        ],
        [
            [
                cn[field],
                x["actions"],
                x["bump"],
                tally(field, "bumps", [1]),
                tally(field, "bumps", [2]),
                f"{tally(field, 'bumps', [1, 2]) / x['bump']:.2%}",
                x["repeated"],
                x["same_address"],
                x["repeated_same_at_target"],
                x["same_stable_strict_lead"],
            ]
            for field in fields
            for x in [wall[field]]
        ],
    )
    main = json.loads((root / "score/main.json").read_bytes())
    tabs["flip"] = table(
        ["不同层次的读出", "单机", "六人"],
        [
            [label, *[f"{x[tag]:,}" for x in main]]
            for label, tag in [
                ("两条实际载荷同时传入", "DUAL"),
                ("其中实际首发正确", "DUAL_HIT"),
                ("只翻 b 能改地址", "DUAL_FAR"),
                ("只翻 c 能改地址", "DUAL_NEAR"),
                ("两次单翻都能改地址", "DUAL_SEPARABLE"),
                ("四种输入各落一行", "DUAL_MAP4"),
                ("四行互异且实际首发正确", "DUAL_MAP4_HIT"),
                ("只翻 b 能改动作", "DUAL_ACT_B"),
                ("只翻 c 能改动作", "DUAL_ACT_C"),
                ("两次单翻都能改动作", "DUAL_ACT_BOTH"),
                ("动作符合异或式响应", "DUAL_ACT_XOR"),
            ]
        ],
    )
    return tabs


if __name__ == "__main__":
    g = Path(sys.argv[1])
    for key, value in sections(g, g / "baseline/v8").items():
        print(key, value, sep="\n")
