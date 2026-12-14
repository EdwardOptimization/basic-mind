# Meta-Genome v5 · D134 留出域证据

从 [终验报告](REPORT.md)、[完整数表](COUNTS.md) 或 [离线证据页](EVIDENCE.html) 开始。主组只有在单机和六人场分别通过五项配对检验才算双战场胜出。预登记检验共 30 项，不能用加总通过率替代某一项结论。

| 要查的问题 | 证据 |
|---|---|
| 正式判定如何复算 | [原登记](HOLDOUT.md) · [地形](PHYSICS.md) · [开封清单](design/OPENING.md) · [配对整数表](score/coupled.csv) · [判定](score/verdict.json) |
| 一条突触经过了什么 | [显微镜](MICROSCOPE.html) · [16 组分叉和同场个体的地址](scope/specimens.json) |
| 前史是否能改变选路 | [机制拆账](MECHANISM.md) · [相反答案配对](addenda/ROUTES.md) · [更换一个字节](bridge/view/BYTE.html) · [载荷解释](bridge/REPORT.md) · [三个从接触重放的例子](bridge/cases/verified.json) |
| 能量来自哪里 | [每簇账单](ledger/individual_clusters.csv) · [对手的变化](ledger/redistribution.csv) · [分叉配对结局](chronology/all_pairs.csv) |
| 如何带走程序 | [全程序](inputs/programs.npy) · [冻结清单](prior/SEALED.json) · [独立观察器](prior/meta_genome_v5_observer.zip) · [接口说明](analysis_tools/observation.md) |
| 排名、亲本和手工冠军 | [选育溯源](origins/README.md) · [从随机地址复算](origins/dna.json) · [23 项故障注入](origins/corruptions.json) |
| 旧边认址和新边合成各贡献什么 | [事后读数口径](addenda/TAG_READOUT.md) · [发放阶段](recognition/phases.csv) · [第一次改码](recognition/signal.csv) |
| 预演在哪里偏航 | [交互分歧](preview/CHOICE.html) · [预演拆账](preview/REPORT.md) · [事后口径](addenda/PREVIEW_READOUT.md) · [首次出手分歧](preview/first.csv) · [切换分段](preview/panels.csv) |
| 运行中断与校验范围 | [核验记录](RECEIPTS.md) · [全链校验结果](closure.json) |
| 如何独立核对 | [复核步骤](REPLAY.md) · [仅复算统计的压缩包](quick.zip) · [便携包校验源码](analysis_tools/review134.py) |

## 三种读取方式

1. 当前文档若来自 `v5_review.zip`，在解压目录运行 `python3 -I -S -B review134.py`。只需小端主机、Python 3.10 以上标准库、g++ 与 C++17。脚本在临时目录编译和核验，既不调用 GPU，也不访问网络。也可先用 `sha256sum -c --quiet SHA256SUMS` 检查解压。
2. 若只需复算 480 个簇差、30 项判定和双缩编条件，单独解压 `quick.zip`，运行 `python3 -I -S -B quick134.py`。这是由逐生摘要重算，不需完整轨迹。
3. 若持有实验机上 D134 全档，可重新解出每拍 96 字段、2,528 B 全池。完整档还包含本机压缩逐生轨迹、两地任务与传输凭据、合成试验、候选替换和其他高维读数。便携包与全档分别用各自的 SHA256SUMS，不能互换。

浏览器页面均可本地打开，无外部资源。显微镜和载荷页需支持 DecompressionStream 的现代浏览器。证据页的每条正式检验可切换到单簇差额。每张数据表的对应关系见 [复核步骤](REPLAY.md)。正式样本和同一历史的干预、轮换、复核，均不得当成相互独立的额外创始簇。
