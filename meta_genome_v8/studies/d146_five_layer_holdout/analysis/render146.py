"""Render the complete frozen gate family. Values come from the scored ledgers."""

from pathlib import Path
import csv, json, sys


def csvrows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(root):
    score = root / "score"
    t = json.loads((score / "tests.json").read_text())
    names = {"solo": "单机", "pvp": "六人", "change": "转场"}
    title = [
        "## 双战场对手（4/14）",
        "## 同史切除（6/22）",
        "## 配体寻址与补偿（0/4）",
        "## 末锁记忆（0/4）",
        "## 结构与回收（6/6）",
    ]
    text = []
    for i, k in enumerate(["battle", "fork", "tags", "memory", "structure"]):
        subset = [a for a in t["tests"] if a["group"] == k]
        num = sum(a["pass_gate"] for a in subset)
        assert f"（{num}/{len(subset)}）" in title[i]
        text.extend([title[i], ""])
        if k == "battle":
            text.extend(
                [
                    "下表为每生 R（卡）。六人按真实相遇取配对差，主组随对手而变。每个对手每簇每面板相遇 90 生。簇胜数是左项严格高于右项的簇数。",
                    "",
                ]
            )
        if k == "fork":
            text.extend(
                [
                    "左项为主组，右项为保持共同历史后才切除的同份程序。正差表示完整机制的优势。负差不会自动变成反向显著。六人则让全部对手对变化作出实时反应。",
                    "",
                ]
            )
        if k == "tags":
            text.extend(
                [
                    "specific 比冻结且配体正确与冻结且错标。repair 比上述差值与可重建条件的主组减错标。单位为每生卡。",
                    "",
                ]
            )
        if k == "memory":
            text.extend(
                [
                    "数值为比例，保留七位小数。per_lap 是每计划趟首次正确，比较主组与同史限单源。opposite_b 对比配对正确率与 1/2。缺任一簇面板必要分母就不估计，缺失行不报告簇胜数。",
                    "",
                ]
            )
        if k == "structure":
            text.extend(
                [
                    "complex_cells、complex_links 比持续复杂与出生安逸的末 24 趟付租数量。save_body、save_links 比禁双回收与转安逸完整组的付租字节，按 86 B 细胞本体、3 B 实存边。其余两行为转安逸完整组减禁双回收、减只禁剪边的每生 R。数量及字节只比较共同寿终者，R 包含全部出生。",
                    "",
                ]
            )
        text.extend(
            [
                "|场|比较|左项|右项|差值|同时下界|胜簇|校正 p|通过|",
                "|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for a in subset:

            def val(x, d=2):
                return "缺" if x is None else f"{x:,.{d}f}".replace("-", "−")

            n = 7 if k == "memory" else 2
            arr = [
                names[a["field"]] if k == "battle" else names[a["field"]] + "组",
                a["name"],
                *[val(a[key], n) for key in ["left", "right", "delta", "lower"]],
                str(a["wins"]) if a["valid"] == 16 else "缺",
                val(a["p_corr"], 6),
                "是" if a["pass_gate"] else "否",
            ]
            text.append("|" + "|".join(arr) + "|")
        text.append("")
    return "\n".join(text)


def panels(root):
    rows = csvrows(root / "score/by_panel.csv")
    text = [
        "|面板|出生|存活|R 卡/生|合格首发|同时双读|首发答对|相反 b 答对/总次|死路下界|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["arm"] != "main":
            continue
        text.append(
            "|"
            + "|".join(
                [
                    r["panel"],
                    r["births"],
                    r["alive"],
                    f"{float(r['return_cal']):,.2f}",
                    r["ELIG"],
                    r["DUAL"],
                    r["HIT"],
                    f"{r['GOOD']}/{r['PAIRS']}",
                    f"{float(r['loop_floor']) * 100:.2f}%",
                ]
            )
            + "|"
        )
    return "\n".join(text)


if __name__ == "__main__":
    p = Path(sys.argv[1])
    print(panels(p))
    print()
    print(table(p))
