# Meta-Genome v4 · 终验读本

**先打开 [EVIDENCE.html](EVIDENCE.html)**。可切换对手、创始簇、切换节律、盘位及干预，直接读 22 项检验和组织负载。再看[实验结论](REPORT.md)、[机制拆解](MECHANISM.md)及[控制器设计之前的登记](HOLDOUT.md)。[细胞显微镜](MICROSCOPE.html)可离线查看 24 条主组生命逐拍的动作、组织和局部记忆，含死亡后的冻结状态。HTML 没有外部请求，不需要起服务器。建议用支持 DecompressionStream 的近期 Chromium。

## 不用 GPU 就能核对的两件事

解压后在此目录执行。**请关闭 Python 的优化模式**，核对器依赖断言。完整归档和便携包各有自己的 SHA256SUMS。

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B quick/quickcheck130.py
```

上面第二行需要 Python 3.11 以上和 NumPy。它从 [557,056 行出生账](quick/births.csv.gz)恢复每条生命的食物、费用和死亡，检查 88 个面板与角色组合、22 项配对差、尾概率、重抽样下界及复合判决。表中也有改变主角后的竞争者，他们照常响应，不能当成独立样本。轻量核对复用首套统计函数 [pairs4.py](quick/pairs4.py)。另有[第二套独立计算](src/certify130.py)直接从完整版的分段原账重新构造，结果见 [independent.json](independent.json)。

以下命令只需要小端主机、Python 标准库与支持 C++17 的 g++。`python3 -I -B` 以隔离模式运行。使用一个新目录，先重放随观察器附带的开发接触，再重放 D130 六人 ABA 的首簇首世界、主角 0 号座位。

```sh
work=$(mktemp -d)
unzip -q quick/meta_genome_v4_observer.zip -d "$work/reader"
python3 -I -B "$work/reader/mg4_shadow.py"
python3 -I -B "$work/reader/mg4_shadow.py" --trace examples/contact.bin --seed 0 --out "$work/public.bin"
sha256sum "$work/public.bin"
cat examples/example.json
```

最后两项的 SHA256 应相同。可把 `public.bin` 拖到显微镜的文件选择器。每拍结果含 52 项主体字段、置零的 12 项地形审计字段和全部 2,040 B 私有状态。输入只有当时实际可感的记录。换了程序或动作就得重新交互，不能把同一条旧反馈当成新动作的结果。

## 范围

- [primary/tests.csv](primary/tests.csv)与 [primary/verdict.json](primary/verdict.json)是主判决。独立重复单位为 16 个创始簇。同一世界的六个轮换和同一轨迹的各分支都是配对材料。
- [examples/cases.json](examples/cases.json)列出 384 条命令行重放的摘要。[lineage/lineage.json](lineage/lineage.json)覆盖全量未切除主组生命的独立观察器回放。[raw.json](raw.json)记录包含所有处理、旁观席位和死亡时点的全量恢复结果。
- 便携包保留出生账、计算表、终验程序、D129 观察器、世界与基因表、两卡证据摘要、部分接触和网页。完整的逐拍事件、全部池文件、每批原账、域外合成测试及云端传输文件只在项目内的 D130 归档。全量重算方法见 [REPLAY.md](REPLAY.md)。便携包里的哈希能检验副本一致，无法凭哈希还原缺失的原始字节。

## 额外可复查的问题

[换规律的第一拍](posthoc/SWITCH.html)把 A 切到 B 的同一段过去逐生配对。可按战场及切换前经历切换视图。左表点击每格对应两支真实选择，右侧给出整组生命随后 16 趟的统计。小屏按上下排列。这项[事后拆分](posthoc/METHOD.md)不参与正式检验。

首项仅需 Python 3.10+ 标准库，可核对两份报告 11 张表的 335 个数字。其余命令用 Python、NumPy 和便携表即可比对 141,312 次出生的逐盘分账、切换首拍和分组窗口，无需重新运行物理世界或取得完整日志。

```sh
tmp=$(mktemp -d)
python3 -I -S -B posthoc/check_report130.py .
python3 -B posthoc/reconcile130.py . > "$tmp/totals.json"
cmp "$tmp/totals.json" posthoc/reconciliation.json
python3 -B posthoc/switch130.py . "$tmp/SWITCH.html"
cmp "$tmp/SWITCH.html" posthoc/SWITCH.html
```

总纲快照保存了开炉当时的原文。快照中指向仓库其他位置的链接需在原项目中打开。
