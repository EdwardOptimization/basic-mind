# Meta-Genome v9 · 复核入口

本目录对应 D147–D150。先读 [HOLDOUT.md](HOLDOUT.md) 查看核验口径。各阶段运行的源码快照在相应结果目录的 `src/`。部署权重只使用 D149 冻结文件。

|位置|作用|
|---|---|
|[wire.h](wire.h)|120 B 基因、1,920 B 私池、52 个逐拍记录字段|
|[brain.h](brain.h) 与 [scalar.h](scalar.h)|在线算子与独立标量实现，含零和残差、局部两步回扣、静默写保护|
|[meadow.h](meadow.h) 与 [pasture.h](pasture.h)|48 趟养育场的设备实现与标量实现|
|[unit.cc](unit.cc) 与 [probe147.py](probe147.py)|98 组物理/学习断言及分块逐字节等价探针|
|[evolve148.py](evolve148.py) 与 [verify_inheritance.py](verify_inheritance.py)|只按净盈余繁殖，独立重建各代基因与部署行|
|[GRID.md](GRID.md) 与 [review149.py](review149.py)|手工校准格点、两轮排序核验|
|[OBSERVER.md](OBSERVER.md)|无需模拟器即可检查给定接触流。实际运行请使用 D149 的 `observer/`，其中含基因、流和源码|

本目录可单独编译身体测试。

```sh
g++ -O1 -std=c++17 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie unit.cc -o /tmp/mg9-unit
/tmp/mg9-unit
```

## D150

[预先锁定的计数约定](PROTOCOL150.md)给出单机、六人抢食、转场与干预。`vault.h` 和 `vault_ref.h` 分别描述同一物理场，`meters.h` 和 `meters_ref.h` 各自实现旁路统计。`check_td.cc` 仅读接触、帧和身体快照，独立重建共享价值及局部回扣。它不运行地形。`final150.py` 为开封程序，不用于结果复核。

## 一键复核

在此目录执行 `python3 -B recheck9.py`。也可以传递一个位置参数，指向同时放有四个结果目录的父目录。要求 Python 3.11+、NumPy、g++、小端 Linux。不要使用 `-O`。归档、上传和下载收据、选拔与校准、抽样摘要、同史分叉、统计和报告由离线脚本核对。中间文件放入临时目录。不连接 Colab，不重新开封留出域。全量环境执行使用的版本以各阶段 `src/` 和登记摘要为准。

标准库观察器与主复核脚本分开。前者验证接触流与个人记录，后者还复算表格、配对簇检验及账本。离线复算可核对留下的等价证据，无法从摘要反推出每个未保留的私池。
