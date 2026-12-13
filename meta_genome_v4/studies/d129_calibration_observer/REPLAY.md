# D129 证据和离线复算

以本目录为当前路径。原始选择只读，重算结果写新目录。所给命令不申请云资源。

## 复核已归档的结果

需要小端 Linux，Python、NumPy。离线观察器本身只需 Python 标准库和 g++ C++17。整批 SHA256 覆盖权重及观察器压缩包。

```sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src:$PWD/independent"
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
sha256sum -c --quiet SHA256SUMS
python src/review129.py "$PWD" "$work/checked" full
diff -qr checked "$work/checked"
python independent/attribution129.py "$PWD" receipts "$work/extra"
diff -qr extra "$work/extra"
unzip -q meta_genome_v4_observer.zip -d "$work/reader"
python -I -B "$work/reader/mg4_shadow.py"
python -I -B "$work/reader/mg4_shadow.py" --case 127 --out "$work/public.bin"
sha256sum "$work/public.bin"
```

## 从固定的祖先和格点开始

下例调用 CPU 和本机 GPU，使用 C++17、OpenMP、nvcc。完整评估约 3.39 亿次出生。原运行在本机先算 10 簇再算 6 簇，现有云端先 6 再 10。云端副本放在 cloud6/out 和 cloud10/out。GPU 卡名和原始耗时属于运行记录，无需相等。

```sh
cp -r inputs run*.json "$work/"
for n in 10 6
do
  mkdir "$work/rtx$n"
  python src/grid129.py "$work" "$work/run$n.json" "$work/rtx$n"
done
python src/witness129.py "$work"
python independent/test_receipts.py "$work/rtx10/gpu.so"
python independent/read129.py "$work" "$work/receipts"
python independent/attribution129.py "$work" "$work/receipts" "$work/fresh"
diff -qr extra "$work/fresh"
python - "$work" <<'PY'
from pathlib import Path
import sys,numpy as np
new=Path(sys.argv[1])
for d in ("rtx10","rtx6","scalar","development","receipts"):
    for file in Path(d).glob("*.npz"):
        with np.load(file) as x, np.load(new/file) as y:
            assert set(x)==set(y)
            for k in x:
                assert x[k].dtype==y[k].dtype and x[k].shape==y[k].shape
                assert x[k].tobytes()==y[k].tobytes()
PY
python independent/distribute129.py "$work"
cmp meta_genome_v4_observer.zip "$work/meta_genome_v4_observer.zip"
```

压缩包固定条目时刻。同环境可直接比较。不同 zlib 版本应将包解开后比较逐文件散列和输出记录。观察器的核验仅覆盖控制器可见的接触与完整私有池，没有输入竞争顺位、地形或未选择动作的后果。

## 文件约定

- 每张卡每簇的 gridXX.npz 有首轮 65,536 行、复赛 1,024 行的单机与同场 R 之和，单位是六十分之一卡。复赛行号按初赛的保送顺序排列。两轮 rank 留下前 1,024 名的原始格点编号。每批 SHA256 顺序是基因、世界、座次安排、实际出场编号、干预位和每生 44 项总账。复算单独生成手工基因、赛程和名次，检查 GPU 与 C++ 逐数组逐字节一致。
- 每簇 validationXX.npz 是单机、四人两张表，每张 2,048 个开发世界 × 19 种出场 × 44 项 int32。顺序见 src/grid129.py 的 DEV。主组与干预继承完全相同的基因，陪练也可能与主角基因相同，个人经历不共享。检查只读不参加选拔。checked/validation.csv 的 early 是有正收入的到盘次数，含真正同拍的并列。late 是晚到空盘次数。R 为全部出生的均值。
- 复读只用独立开发检查中的主组原比赛。每簇 receipts/mainXX.npz 含单机及四人主角的总账与逐趟分解。时间从 0 起，第 32 趟后进入简单场的换场组在索引 32 开始安逸期。核查全部四个席位的每笔账，保留主角的 series。无快照的回读不计算终态图列。独立账本另外按所有实际到达者均分，且做只撤抵扣的资金测算。两项都没有据此改变任何真实行为和得分。
- 补充回读第一次只读调用时将独立文件所在目录误认为主源码目录，在导入阶段即退出，见 logs/read.log。修正路径后通过故意损坏字段的单测，见 logs/account_test.log。用于选择和独立重演的锁定 src、输入、赛程、权重未变。

## 离线复算补充图与报告

沿用第一节的环境变量与临时目录。

```sh
python independent/frontier129.py "$PWD" "$work/CALIBRATION.html" "$work"
cmp frontier.csv "$work/frontier.csv"
cmp CALIBRATION.html "$work/CALIBRATION.html"
python independent/paths129.py "$PWD" listener "$work/listener_summary.csv"
cmp listener_summary.csv "$work/listener_summary.csv"
python independent/close129.py "$PWD" "$work"
for name in REPORT.md MECHANISM.md balance.csv
do
  cmp "$name" "$work/$name"
done
```

补充观察器验证读取相同的 4 类开发检查原场次。第一次跑至 6 簇后进程返回 143，未出现断言和应用报错，原因不明。见 [listener_interrupted](listener_interrupted/README.md)。保留当时 6 份，全部从头重放，逐字段和逐字节比对后只用完整批次。用下式可重新生成。预算中不累计复读和重复的出生数。

```sh
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python independent/paths129.py "$PWD" "$work/listener"
python independent/paths129.py "$PWD" "$work/listener" "$work/paths.csv"
cmp "$work/paths.csv" listener_summary.csv
```

## 逐拍查看器

打开 [MICROSCOPE.html](MICROSCOPE.html) 可在本机查看。默认显示观察器第 6 号样例的第一次预演改选。内置 0 号种子的全部 8 条记录，另含其余 15 个种子的相同四人场取样位置。网页可读取 mg4_shadow.py 的 --out 输出。内置记录使用包中程序和接触史从头生成，要求每份文件与包中预期 SHA256 相同。页面使用支持 DecompressionStream 的浏览器，全部资源在单一文件中。解码输入和原始二进制比较测试另需安装 Playwright 及其 Chromium。图包独立于观察器，不增加运行观察器的依赖。

```sh
python independent/microscope.py "$PWD" "$work/MICROSCOPE.html"
cmp "$work/MICROSCOPE.html" MICROSCOPE.html
python independent/test_microscope.py "$PWD/MICROSCOPE.html" "$work"
python independent/test_page129.py "$PWD" "$work"
```

第一次打包的说明文档引用了包外实现，正式包由 independent/distribute129.py 将这一个链接改为目录文字，运行文件、基因、样例与自检值不变。见 [早期打包记录](first_package/README.md)。
