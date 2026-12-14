"""Research-facing reports generated from signed statistics and the factual contact audit."""

from pathlib import Path
import csv, json, sys
import numpy as np
from design162 import CUT, RIVAL, HABITAT, PANEL


def read(p):
    return json.loads(p.read_text())


def csvrows(p):
    with p.open() as stream:
        return list(csv.DictReader(stream))


def num(v, n=2):
    if v is None:
        return "缺分母"
    return f"{v:,.{n}f}"


def pct(a, b, n=3):
    if not b:
        return "无分母"
    return f"{a / b:.{n}%}"


def counts(a, b):
    return f"{a:,}/{b:,}（{pct(a, b)}）"


def table(headers, rows):
    return (
        "\n|"
        + "|".join(headers)
        + "|\n|"
        + "|".join(["---"] + ["---:"] * (len(headers) - 1))
        + "|\n"
        + "".join("|" + "|".join(map(str, r)) + "|\n" for r in rows)
        + "\n"
    )


def compare(g, out):
    source = g / "score"
    tests = read(source / "tests.json")
    index = {(r["field"], r["name"]): r for r in tests["tests"]}
    ledger = read(source / "mechanism.json")
    audits = read(g / "audit.json")
    ext = read(g / "supplement.json")
    streams = csvrows(source / "recruit.csv")
    panels = csvrows(source / "panel.csv")
    cells = csvrows(source / "clusters.csv")
    money = [r for r in csvrows(source / "economics.csv") if r["panel"] == "equal"]
    fields = ["solo", "pvp"]
    tags = {"solo": "单机", "pvp": "六人"}
    solo, match = [index[f, "tuned"] for f in fields]
    n = tests["passed"]
    gates = ledger["gates"]
    assert len(tests["tests"]) == 48 and sum(v[0] for v in gates.values()) == n

    def rows_for(groups):
        return table(
            [
                "检验",
                "场",
                "左",
                "右",
                "左减右",
                "同时下界",
                "校正 p",
                "胜/有效簇",
                "有对象簇",
                "裁决",
            ],
            [
                [
                    t["name"],
                    tags.get(t["field"], "转场"),
                    num(t["left"], 5),
                    num(t["right"], 5),
                    num(t["delta"], 5),
                    num(t["lower"], 5),
                    num(t["p_corr"], 7),
                    str(t["wins"]) + "/" + str(t["valid"]),
                    "—" if t["targets"] is None else t["positive_exposure_clusters"],
                    "通过" if t["pass_gate"] else t["reason"],
                ]
                for t in tests["tests"]
                if t["group"] in groups
            ],
        )

    def grade(y):
        return "、".join(f"{gates[key][0]}/{gates[key][1]}" for key in y)

    def per(z, k):
        return z[k] / z["births"] / 240

    def avg(z, k, den="TIME", d=4):
        return num(z[k] / z[den] if z[den] else None, d)

    def stat(t):
        return f"{num(t['delta'], 3)} 卡，校正 p {num(t['p_corr'], 7)}，同时下界 {num(t['lower'], 3)}"

    def total(f, arm):
        return ledger[f][arm]

    def reduced(f, role):
        return [r for r in cells if r["field"] == f and int(r[role]) > 0]

    def stream(f, k):
        return sum(
            int(r[k]) for r in streams if int(r["panel"]) // 3 == fields.index(f)
        )

    words = ["battle", "fork", "contact", "memory", "structure"]
    report = f"""# D162 · Continuous Meta-Genome c2 跨几何盲测

**登记门禁 {n}/48。** 对手、同史干预、减伤、组合记忆和结构五组分别为 {grade(words)}。双战场对手总门{"通过" if gates["battle"][0] == 14 else "未通过"}，缩放与回收整组{"通过" if gates["structure"][0] == 6 else "未通过"}。与手工联合冠军相比，主组在单机为 {stat(solo)}，在六人同场为 {stat(match)}。详细机制见 [MECHANISM.md](MECHANISM.md)，设备与取证见 [RECEIPTS.md](RECEIPTS.md)。

**延迟信用修复经过了物理和同史检查，演化主组没有形成可靠的长程组合选路。** 首换律后的相反远信标配对准确率为单机 {pct(index["solo", "opposite_b"]["left"], 1)}、六人 {pct(index["pvp", "opposite_b"]["left"], 1)}。两场都只有 3 个创始簇在主组出现分裂。六人胜过 tuned 的 16 簇中，收益优势主要来自得到更多末盘。在双方都活到同一岔口的记录上，手工冠军的选路仍更准。分母和原始时序见机制账本。

唯一跨两场显著成立的同史干预是去掉受阻制动和权重松弛后收益下降。其它通过项是两场胜过 blank 和 sham，以及六人胜过 tuned。单机对手检验方向预先设为主组更优，未通过不等于已经对反方向做了显著性检验。

## 样本与方法

唯一选拔量为每份基因所有出生 R 的总和。单次 R 取寿终体力减初始 620 卡与零之较大者，死亡或未回本得零。留出时不更新种系，只允许身体内部在线改变。使用 16 个创始簇，未见世界 {audits["worlds"]:,} 个。共 {audits["rows"]:,} 个带干预和竞争席的出生，{audits["scheduled"]:,} 个计划位置，{audits["actions_all"]:,} 个实际出力步。计划位置、同场对手、分支与六席轮换不当作额外独立样本。

两场均含 ABA、ABABABA、ABC，每段 20 趟，每趟 88 个位置。第三套 C 的曲率、惯量、阻尼、横漂和信标相位重新生成，二元乘积仅有两种极性，C 使用 A 的极性。单机每簇每面板 96 个世界。六人由主组和七类对手中任选五类，共 21 个固定世界，六席轮换。每簇每面板主组 126 生，各对手 90 生，仅在相遇时比较。对手表中左侧主组均值随对手而变。所有三日程与各簇等权。对手与切除用每出生卡数。stop 从第一趟后实施，其他战斗切除自第一个换律点起，只改主组，竞争者继续按自身历史出力。

按 [HOLDOUT.md](HOLDOUT.md) 将每簇差量化至 10⁻⁹，含等号枚举 65,536 个符号翻转。单侧 Bonferroni 族大小 48，共用 200,000 组配对整簇重抽，种子 162951，取 0.05/48 线性分位作同时下界。均值和下界须严格正，校正 p≤0.05，分母完整且有实际干预对象。缺失不补零。mean、lower、p、no_target、incomplete 分别为均值、下界、校正显著性、无干预对象或分母不全未达标。描述性漏斗和条件比率不作新增验收。

## 主组对七类对手 · {grade(["battle"])}
{rows_for(["battle"])}
## 主组对同史切除 · {grade(["fork"])}
{rows_for(["fork"])}
pool_ctx 关闭上下文残差与价值，保留连续共享基线和传入。instant 只允许当前动作注入的资格迹结算，去掉更早动作留下的迹。两者测量的因果量不同。另有断传、单源、抹平 GRN、静默屏蔽、停分裂、单胞工作、去后继、去松弛和去痛觉截断。干预对象簇数按完整组实际暴露计。没有暴露时，同分不足以证明算子无效。

## 减伤与记忆 · {grade(["contact", "memory"])}

damage_saved 为不截断减完整组的每出生物理冲击伤。per_lap 为首换律后每计划趟方向正确率，左为主组，右为单源，死亡、未到或不合格都在分母内。opposite_b 为同一生命同一规律段固定近提示时，两种远提示的合格首过按次序等量取用，左右为主组正确率和 0.5。完整间隔按末 b 到首 c 之间的无提示步数计。该条件读数受抵达选择影响。
{rows_for(["contact", "memory"])}
## 结构与回收 · {grade(["structure"])}

complex_cells 和 complex_links 为持续复杂减安逸的末 24 趟平均胞数和边数。save_body、save_links 为禁双回收减完整转场，以每活胞 86 B 及每实边 3 B 单独核算，固定 40 B 头不变。四项限成对共同存活到寿终。最后两行用全部出生的 R，左为完整转场，右分别禁双回收或禁剪边。独立检查细胞删除、实际断边、下降和生存条件见机制账本。
{rows_for(["structure"])}
## 算术与复现

两张卡重叠第 0 簇的 7 个面板，另有 49 个共同抽检块。独立 C++17 共核对 {ext["total_positions"]:,} 位置，其中 {ext["total_real"]:,} 次真实出力，逐事件 86 字段和全部 2,000 B 私池无差异。同史前缀合计 {audits["common_prefix"] + ext["pre"]:,} 个位置。冻结观察器重放 128 条实流。完整判据见 [gates.csv](score/gates.csv)，簇级向量见 [tests.json](score/tests.json)。独立求尾与重抽样复算使用相同分母规则。全部表格由已封存的汇总、流及脚本生成。只验证该预算和分布下的因果与迁移。
"""
    (out / "REPORT.md").write_text(report)

    def battle(keys):
        for field in fields:
            for k in keys:
                yield tags[field], k, total(field, k)

    def readout(z):
        return [avg(z, k) for k in ["MOTORS", "SILENT", "LONG", "EDGES"]]

    def role(k):
        return {"matched_tuned": "相遇主组", "main": "本场主组"}.get(k, k)

    def selected(keys):
        return table(
            [
                "场",
                "角色",
                "生",
                "运动胞",
                "静默胞",
                "长窗静默",
                "边",
                "分裂",
                "建边",
                "静默写",
                "非零残差拍",
            ],
            [
                [
                    name,
                    role(k),
                    z["births"],
                    *readout(z),
                    z["CHILD"],
                    z["BONDS"],
                    z["QUIET_WRITES"],
                    z["RESID"],
                ]
                for name, k, z in battle(keys)
            ],
        )

    mech = f"""# D162 · c2 机制账本

结论与 48 项正式检验见 [REPORT.md](REPORT.md)。本页按真实事件累计，长日程在累计量中贡献更多，正式分数按三日程等权。历史 c1 和 v10 的物理、分布与策略不同，历史数值只用于定位问题。各项未按额外显著性检验挑选。

## 发育与容量

运动、静默、驻留至少 33 拍的静默胞和实边都用动作前每个计租活拍平均，等待期在内。容量上限为 20，未租用的地址不能算作已分化细胞。
{
        selected(
            [
                "main",
                "tuned",
                "nosynapse",
                "singlespine",
                "unicell",
                "nodiff",
                "blank",
                "sham",
                "private",
                "neutral",
            ]
        )
        if "private" in ledger["pvp"]
        else selected(["main", *RIVAL])
    }
{
        table(
            [
                "场",
                "有分裂簇",
                "有建边簇",
                "有静默写簇",
                "近带读到远栓簇",
                "实效残差簇",
                "三运动胞以上活拍",
                "单胞活拍",
            ],
            [
                [
                    tags[f],
                    *[
                        len(reduced(f, k))
                        for k in ("CHILD", "BONDS", "QUIET_WRITES", "READ_B", "RESID")
                    ],
                    pct(
                        total(f, "main")["POST_AT_LEAST_3"],
                        total(f, "main")["POST_STRUCT_ACT"],
                    ),
                    pct(
                        total(f, "main")["POST_SOLE"],
                        total(f, "main")["POST_STRUCT_ACT"],
                    ),
                ]
                for f in fields
            ],
        )
    }
两项活拍比例限第一次换律后。“实效残差”只表示某一维输出计算出现非零项，若最后被饱和限幅抵消，则未必改变实际出力。

## 从 b 到 c 的流失

仅取首换律后真实到达。计数按每趟一次。同一源用私池地址及写入时间核对，长窗按写入时的静默身份和表达窗筛选，保留在首个 c 采样点判断。读指 c 带有该源的有效传入。非零 ctx 和残差取同时发生的读数，不能用共现推断单源因果。
{
        table(
            [
                "场",
                "角色",
                "计划趟",
                "活开趟",
                "到 b",
                "到 c",
                "合格首过",
                "方向正确",
                "已取末盘",
                "迟到空盘",
                "错岔撞壁",
            ],
            [
                [
                    name,
                    role(k),
                    *[
                        z[i]
                        for i in [
                            "planned_post",
                            "POST_OPEN",
                            "AT_B",
                            "POST_SEEN_C",
                            "QUAL",
                            "HIT",
                            "POST_RICH_LAP",
                            "POST_EMPTY_DISK",
                            "POST_STOPWALL",
                        ]
                    ],
                ]
                for name, k, z in battle(
                    ["main", "tuned", "unicell", "singlespine", "instant"]
                )
            ],
        )
    }
{
        table(
            [
                "场",
                "角色",
                "在 b 有静默",
                "有长窗",
                "静默写",
                "长窗写",
                "锁存至 c / 长窗写",
                "实读 / 保留",
                "读且非零 ctx",
                "读且非零残差",
                "平均空白步",
                "最大",
            ],
            [
                [
                    name,
                    role(k),
                    z["HAS_SIL"],
                    z["HAS_LONG"],
                    z["WRITE_B"],
                    z["LONG_B"],
                    counts(z["LIVE_B"], z["LONG_B"]),
                    counts(z["READ_B"], z["LIVE_B"]),
                    z["PROJECT_B"],
                    z["RESID_B"],
                    avg(z, "GAP_SUM", "QUAL", 2),
                    z["GAP_MAX"],
                ]
                for name, k, z in battle(["main", "tuned", "instant"])
            ],
        )
    }
第二表限合格首过。为避免只看成功抵达的选择偏差，以下另列所有到 c 的趟次和主组已锁定轨迹上的招募入口。
{
        table(
            ["场", "角色", "见过 b 和 c", "曾有静默", "长窗写", "保留", "实读"],
            [
                [
                    name,
                    role(k),
                    *[
                        z[i]
                        for i in [
                            "POST_SEEN_C",
                            "POST_ANY_B_POSSIBLE",
                            "POST_ANY_LONG",
                            "POST_ANY_LIVE",
                            "POST_ANY_READ",
                        ]
                    ],
                ]
                for name, k, z in battle(["main", "tuned"])
            ],
        )
    }
{
        table(
            [
                "场",
                "轨迹",
                "独根 b 采样",
                "分裂概率为零",
                "实际分裂",
                "预期分裂次数",
                "独根投影为零",
                "出现非零增益的生命",
                "最大增益绝对值",
            ],
            [
                [
                    tags[f],
                    48,
                    stream(f, "solitary_b_samples"),
                    stream(f, "impossible"),
                    stream(f, "accepted"),
                    num(stream(f, "draws_possible") / 64),
                    stream(f, "zero_signal"),
                    stream(f, "gain_ever"),
                    max(
                        int(r["gain_peak"])
                        for r in streams
                        if int(r["panel"]) // 3 == fields.index(f)
                    ),
                ]
                for f in fields
            ],
        )
    }
上述首行观察器流仅覆盖每簇每战斗面板一条，从出生开始。独根表示本拍开始前只有受精卵所在槽。用原权重、实际距离、压力与投影重算全部 64 种低位抽签，预期为沿实际历史的逐拍条件概率和。不能把所有未发生分裂归因于一次抽签。原始记录见 [recruit.csv](score/recruit.csv)。

## 相反远提示

{
        table(
            [
                "场",
                "两次都错",
                "一对一错",
                "两次都对",
                "按趟汇总正确",
                "按簇和日程等权",
                "对 50% 校正 p",
                "比单源的计划趟差",
            ],
            [
                [
                    tags[f],
                    *ledger[f]["pair_outcomes"],
                    counts(total(f, "main")["GOOD"], total(f, "main")["PAIRS"]),
                    num(index[f, "opposite_b"]["left"], 6),
                    num(index[f, "opposite_b"]["p_corr"], 7),
                    num(index[f, "per_lap"]["delta"], 6),
                ]
                for f in fields
            ],
        )
    }
同一规律内，相反 b 使正确侧反转。固定一侧通常在一对中只对一次。配对不含未到终锁的一方，需结合到达漏斗和 per_lap 判断。运动、既往反馈和本体状态也可能携带历史。

## 真实迟发信用

只取换律后先见到 c 又实际终端结算且未在支付前死亡的动作。末盘排除迟到的空盘。错岔只计真的端壁。清空指当拍两信标和 ctx 全为零。全段清空还要求末 c 与接触间至少有 7 个完整动作，且从离开 c 到接触无信标也无 ctx。带迹、改增益、改价值、跨胞均限当拍清空。跨胞表示存在当前工作胞之外的带迹胞，未必产生足够整数量的更新。
{
        table(
            [
                "场",
                "角色",
                "结算",
                "次数",
                "平均空白拍",
                "无信标",
                "当拍清空",
                "全段清空",
                "有策略迹",
                "增益实改",
                "价值实改",
                "跨胞迹",
                "负 TD",
            ],
            [
                [
                    name,
                    role(k),
                    label,
                    z[u + "CONTACT"],
                    avg(z, u + "GAP_TOT", u + "CONTACT", 2),
                    *[
                        z[u + key]
                        for key in [
                            "INSTANT_FREE",
                            "PHIZ",
                            "ALLZERO",
                            "TRACE",
                            "ACTOR",
                            "CRITIC",
                            "OLD",
                            "TD_NEG",
                        ]
                    ],
                ]
                for name, k, z in battle(["main", "tuned", "instant", "pool_ctx"])
                for u, label in [("DISK_", "末盘"), ("WALL_", "端壁")]
            ],
        )
    }
对比完整与 instant 时应看相同历史分叉的 R，而非把累计触发次数直接解释为增益。撞壁按实际用力收费，局部 TD 在受阻时截断正向回声，已有估值极低时误差可以为零。局部投影可读任意通道，信标消失不保证 ctx 清空。

## 同场与单机的能量从哪里来

每列是主组减同一世界相遇对手或同历史干预所得的每出生卡数差。支出和伤害列正数表示主组付得更多。换律前、后列均为未截零净额，死亡后不再收支。R 差 = 前 + 后 + 截零差 = 早盘差 + 末盘差 − 冲击差 − 租差 − 出力差 − 建造差 − 接线差 + 截零差。显示四舍五入。完整分面见 [economics.csv](score/economics.csv)。
{
        table(
            [
                "场",
                "相减对象",
                "R",
                "换律前",
                "换律后",
                "早盘",
                "末盘",
                "冲击",
                "租",
                "出力",
                "建造",
                "接线",
                "截零",
            ],
            [
                [
                    tags[r["field"]],
                    r["arm"],
                    *[
                        num(float(r[k]), 3)
                        for k in [
                            "R",
                            "pre_net",
                            "post_net",
                            "EARLY",
                            "LAST",
                            "PAIN",
                            "RENT",
                            "MOTION",
                            "CONSTRUCTION",
                            "WIRING",
                            "clip",
                        ]
                    ],
                ]
                for r in money
            ],
        )
    }

## 力控与冲击

{
        table(
            [
                "场",
                "角色",
                "换律后开趟",
                "轴栓通过",
                "入剪切栓",
                "剪切释放率",
                "卡栓拍",
                "受阻额外卡/生",
                "末盘取食",
                "末盘空盘",
                "冲击/千动作",
                "伤害卡/生",
            ],
            [
                [
                    name,
                    role(k),
                    z["POST_OPEN"],
                    z["POST_AXIAL"],
                    z["POST_RIDGE_LAP"],
                    pct(z["POST_SHEAR"], z["POST_RIDGE_LAP"]),
                    z["POST_RIDGE"],
                    num(per(z, "POST_WORK")),
                    z["POST_RICH_LAP"],
                    z["POST_EMPTY_DISK"],
                    num(1000 * z["BRUISE"] / z["ACT"] if z["ACT"] else None),
                    num(per(z, "PAIN")),
                ]
                for name, k, z in battle(
                    [
                        "main",
                        "tuned",
                        "unicell",
                        "nosynapse",
                        "singlespine",
                        "unbounded",
                        "no_relax",
                    ]
                )
            ],
        )
    }
末两列覆盖全生，冲击频次只取造成真实伤害的事件。受阻费与组织损伤分账，未抵达会降低遇险暴露。
"""
    db = ledger["structure"]
    from score162 import Tables

    tab = Tables(g)

    def state(k):
        z = db[k]
        plan = tab.col(6, k, "CASH") > 0

        def cost(q, d):
            return num(
                tab.col(6, k, q)[plan].mean() / (d * 88) if plan.any() else None, 4
            )

        return [
            k,
            z["births"] - z["DEAD"],
            num(per(z, "R")),
            cost("MID_N", 16),
            cost("END_N", 24),
            cost("MID_E", 16),
            cost("END_E", 24),
            cost("MOTOR_END", 24),
            cost("SILENT_END", 24),
            z["POST_CUTCELL"],
            z["POST_CUTLINK"],
        ]

    plan = (tab.col(6, "relax", "CASH") > 0) & (tab.col(6, "noprune", "CASH") > 0)

    def observed(key):
        return int(tab.col(6, "relax", key)[plan].sum())

    def diff(k):
        if not plan.any():
            return None
        return float(
            (
                tab.col(6, "relax", "END_" + k)[plan] / (24 * 88)
                - tab.col(6, "relax", "MID_" + k)[plan] / (16 * 88)
            ).mean()
        )

    extra_conditions = bool(
        plan.any()
        and observed("POST_CUTCELL") > 0
        and observed("POST_CUTLINK") > 0
        and diff("N") < 0
        and diff("E") < 0
        and db["relax"]["DEAD"] <= db["noprune"]["DEAD"]
    )
    mech += f"""
## 复杂转安逸

{table(["角色", "寿终存活", "R 卡/生", "转前胞", "末期胞", "转前边", "末期边", "末期运动", "末期静默", "转后凋亡", "转后断边"], [state(k) for k in db])}
每臂 {db["relax"]["births"]} 生。表内数量按各自寿终存活者转场前 16 和末 24 趟的实际租用量计，R 及删除次数含所有出生。keep_edges 禁独立剪枝，因凋亡必须清理的引用仍删除。完整与禁双回收共同存活 {int(plan.sum()):,} 对，完整臂两期胞变 {num(diff("N"), 5)}、边变 {num(diff("E"), 5)}，实际删除胞 {observed("POST_CUTCELL"):,}、断边 {observed("POST_CUTLINK"):,}。共同存活样本内有实际回收且两者均下降、全体生存不降的附加检查{"通过" if extra_conditions else "未通过"}。六项主检验与附加检查合并{"通过" if extra_conditions and gates["structure"][0] == 6 else "未通过"}。
"""
    # Secondary cuts of the same observations only. These never enter the family.
    common = read(source / "overlap.json")
    limits = [r for r in csvrows(source / "reach.csv") if r["role"] == "main"]
    easy = csvrows(source / "easy.csv")
    lost = {int(r["cluster"]) for r in easy if int(r["survived"]) == 0}
    missing = [
        r for r in csvrows(source / "easy_spot.csv") if int(r["cluster"]) in lost
    ]
    intervals = csvrows(source / "intervals.csv")
    assert lost == {1, 10, 12}
    assert [int(r["cluster"]) for r in limits if int(r["blocked"])] == [
        2,
        3,
        4,
        5,
        6,
        7,
        15,
    ]
    assert all(int(r["nonzero_spines"]) == 4 for r in limits)
    assert all(
        int(r[k]) == 0 for r in easy for k in ("CHILD", "BONDS", "HITWALL", "PAIN")
    )
    assert all(int(r["flight_min"]) >= 8 for r in intervals if int(r["paid"]) > 0)

    def combine_factual(field):
        for tag in ("main", "tuned"):
            yield tags[field], tag, common[field][tag]

    def all_factual():
        for field in fields:
            yield from combine_factual(field)

    def sample_role(role):
        part = [x for x in intervals if x["role"] == role]

        def v(key):
            return [int(d[key]) for d in part if int(d[key]) >= 0]

        return [
            role,
            len(part),
            counts(sum(v("root")), sum(v("birth_actions"))),
            sum(v("crosses")),
            min(v("first_gap_min")),
            max(v("first_gap_max")),
            sum(v("paid")),
            min(v("flight_min")),
            max(v("flight_max")),
        ]

    def sums(rows, key):
        return sum(int(row[key]) for row in rows)

    mech += f"""
## 为什么主组能抢到食物，却没有学会两条信标

以下是开封后对原始记录的补充分析，复用冻结的部署与预登记抽检块。没有换世界、加选拔分、改门禁或追加显著性检验。相同机会的比较只能缩小到达选择偏差，仍受两种策略共同影响。

### 1. 根细胞能否分裂

[逐簇基因与观测](score/reach.csv)显示，16 份主组 DNA 的 64 个树突投影均非零。两场共 13 簇始终没有分裂。甚至允许对招募最有利的输入组合，**至少 7 簇在这六个战斗面板上都不可能第一次分裂**。它们是第 2、3、4、5、6、7、15 簇。其它簇上界为正只表示该证法不能排除分裂。

根胞中心固定在初次读数 (116,m,m,0,0,0,0,0)，m 为 92 至 100。在无信标位置，前探针与初值最多差 108，两侧量距合差至多 200，速度与触觉合差至多 127+124+127，故 L1 距离至多 686。在信标带，栓距足够远或已经通过，前探针为 116。两侧中的大值至少 92，两侧相对 m 的绝对差之和至多 127。投影前的两信标分量绝对值之和至多 116+37，故该处距离至多 658。将距离 686、压力 255、绝对投影 127 彼此独立地取最有利值，令第一次分裂的抽签值为零，得到必要条件 U > 0。

    U = g92 + floor(686 × (48 + g93) / 256)
            + floor(255 × (48 + g94) / 256)
            + floor(127 × max(g95, 0) / 64) − floor((48 + g96) / 32) − 16

这是现有 choose 的上界，未改控制器。16 条战斗主组谱系的实际分裂只出现在 0、10 和 14 簇。0 簇分裂 {int(limits[0]["CHILD"]):,} 次却没有建边。10 簇有边，合格首过中没有长窗 b 写入。14 簇 5 趟有长窗写入，实际同源读 4 趟，无一趟在读时出现非零残差。说明即使剩余池空间充裕，发育和连线也可能在不同簇的不同位置中断。D160 的标准化根胞探针平均分裂机会从 4.579% 降到 0.007%，末代主组冠军为零。该训练探针与上述全域上界是两个不同量。

### 2. 同场能量优势与共同到达后的正确率

[按簇按日程对账](score/overlap.csv)只保留实际与 tuned 相遇的主组。单机同题，六人同一世界同一轮座次。生存指首次换律时该生命仍有体力。卡栓拍按被剪切栓捕获的趟数平均。开趟、末盘获食按全部换律后计划趟统计。末盘空盘按实际触及末盘计。
{table(["场", "角色", "换律时存活", "开趟率", "卡栓拍/入栓趟", "有食末盘/计划趟", "触盘时已空", "终生 R>0"], [[f, r, counts(t["alive_at_change"], t["births"]), pct(t["POST_OPEN"], t["post_planned"]), num(t["POST_RIDGE"] / t["POST_RIDGE_LAP"], 3), pct(t["POST_RICH_LAP"], t["post_planned"]), pct(t["POST_EMPTY_DISK"], t["POST_DISK"]), pct(t["profitable"], t["births"])] for f, r, t in all_factual()])}
六人同场，主组每生末盘收入领先 4,196.25 卡，早盘只领先 295.22 卡。主组自己多花 1,190.30 卡出力和 409.52 卡租金。单机则少挣 1,426.37 卡末盘，少受 652.03 卡伤和少花 547.30 卡租金仍未打平。主组有更多吃到末盘的机会。未做仅交换运动策略或仅交换记忆回路的干预，账面分项不能识别各自的独立因果效应。

为区分“谁活到岔口”和“同一趟谁能选对”，先对两者的合格首过逐趟取交集，核对 b 和 c 极性相同，再在交集上按原 FIFO 方法做相反 b 配对。这里按实际趟次合并，分母为两侧趟数之和。另在同一生命同一 20 趟段内配对第 i 趟与第 i+15 趟，i 从 1 到 5，要求两者前后四个首过都合格，比较段首和段尾正确率。后一比较不要求前后 b、c 相同。
{table(["场", "角色", "共同首过正确", "共同相反 b 正确", "有效簇×日程", "同组段首 5 趟", "同组段尾 5 趟"], [[f, r, counts(t["common_right"], t["common"]), counts(t["pair_right"], t["pair"]), str(t["valid_panels"]) + "/48", counts(t["first_same_right"], t["first_same"]), counts(t["last_same_right"], t["last_same"])] for f, r, t in all_factual()])}
完整单机 tuned 按各自首过作相反 b 配对，按簇和日程等权为 {pct(common["solo"]["tuned"]["whole_equal"], 1)}。六人 tuned 只有 {common["pvp"]["tuned"]["whole_valid"]}/16 簇三个日程都有配对，不能给出全簇等权结果。共同到达后的段尾优势表明同一套身体有能力利用长期经验。tuned 的手工网格含两路信标的正交投影先验，增益从零开始。没有给 tuned 做同史切迹，不能将其成绩全部归于延迟迹。手工基因实现的行为也不能代替主组学会的证据。

### 3. 哪些机制有直接因果支持

两场中唯一同时通过同史净额检验的是 no_relax。完整组比切除组多 {num(index["solo", "no_relax"]["delta"])} 和 {num(index["pvp", "no_relax"]["delta"])} 卡。该干预同时关闭制动与权重回归，不能把收益全归给其中一项。两场损伤减少均未通过，六人禁后继的净额差虽为正，校正 p 仍为 {num(index["pvp", "no_bootstrap"]["p_corr"], 5)}。主组关掉跨拍迹的差值为 {num(index["solo", "instant"]["delta"], 3)} 和 {num(index["pvp", "instant"]["delta"], 3)} 卡，两场都只有两簇实际留下过待结算的迹。稀疏暴露限制了机制推断。

在同一批本机已核对的单机首三行中复读物理顺序，见 [intervals.csv](score/intervals.csv)。两端按中间完整无信标步数计算，均不含起止拍。末端含错路端壁，排除先死亡及空盘。根出力按所有实际动作计。
{table(["角色", "抽检生命", "根出力", "换律后合格首过", "b 到 c 最少", "最多", "末端结算", "c 到末端最少", "最多"], [sample_role(r) for r in ("main", "tuned")])}
**间隔勘误。** 封存前的地形说明 [PROTOCOL162.md](src/PROTOCOL162.md) 写成末 c 后至少 9 个中间动作，包含了接触动作。分岔时可能向前越过截面 255 刻度，距端壁剩 2,049 刻度，以最大速度 256 需要 9 步才接触，其中完整中间步为 8。食盆最近缘同理。实测下限为 8。主组和 tuned 在双方相遇面板上的末盘和错路结算逐项核对，均达到预登记的至少 7 步无信标要求。是否仍有内部上下文单独看上文结算表。没有改变几何或计分。

### 4. 为什么安逸场没有完整的配对分母

[安逸场全部出生](score/easy.csv)中 16 簇都从头到尾零分裂、零边、零撞墙、零伤害。1、10、12 簇各 96 生全部饿死，故复杂对安逸的两个结构检验只剩 13 个有效簇。开阔通道半宽为 1,344 刻度，偏离中线不超过 328 时，两侧探针都饱和在 127，不能直接区分小偏移。末盘半径为 532，触及圆盘才得食。

[安逸场原抽检](score/easy_spot.csv)中，这三簇的 9 个体合计开趟 {sums(missing, "open")} 次，{sums(missing, "passed_unfed")} 次从末盘远侧越过却未取食，仅 {sums(missing, "reached")} 次吃到末盘，其余未完趟。实际动作 {sums(missing, "active"):,} 次，两侧量距同时饱和 {sums(missing, "both_clipped"):,} 次。越过食盆中心横截面且未取食时，1、10 簇走正侧，12 簇走负侧。这里只定位到偏航和取食失败，没有用新地形或换探针追认因果。安逸的标签不能保证所有身体都会觅食。
"""
    (out / "MECHANISM.md").write_text(mech)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    compare(root, root)
