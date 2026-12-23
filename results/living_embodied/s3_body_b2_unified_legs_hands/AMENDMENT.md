# Gate 0 碰撞队列修正

首次 Warp 使用 B1 默认碰撞筛选，保留了 160 / 24W / Newton 24。2304 世界完整计时批通过运行检查，小批 W=2 的 RoundedCube20 零策略出现 overflow=4，依 4.2.0 OverflowType 为 BROADPHASE。记录在 results/zero_original.log，原始批次与源文件见 original.sha256。首次门失败保留。按指定 S2-H3b 引擎补齐其 tight.py 的近距筛选，仅调整其 runtime 路径到本目录。将四体同条件重新测量，保留首次门结果，未改变阈值、世界、群体、模型、控制器、计量或容量。此修正不能撤销原生镜像失败。因主门失败不会启动演化。
