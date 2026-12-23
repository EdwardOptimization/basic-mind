# B2b 先验账本

* streamdna/results/04_stage25_evolved_mirror/champ_mirror_pure_seed303.bin 原样复制为 raw/phi.bin，160 B 小端 float32，Stage 1 冻结。streamdna/bilevel/pgpe_clipup.py 原样复制为 pgpe.py。
* B2 提供四份训练 XML、两份锁定夹具的 a 和 y 数组、修正后的碰撞筛选、CUDA 与原生框架。未继承在线状态。body.hpp 用反向替换及原始 SHA-256 核对两处变更。CUDA 浮点求值见 NUMERICS.md。
* DNA 只计 40 个 SiLU 参数和 32 个调制参数，A 也传入 288 B，关闭镜像使部分基因无效。解释器内置 RMS、双状态递归、脊髓更新、限幅与探索，所有在线突触初值为零。传感与动作比例、损伤和评分留在环境。dq × lag 是归一化速度乘滞后动作的功率代理，不能当成实测瓦特。关节约束力仍进入局部脊髓通路。手部以一指四关节位置伺服同时失驱模拟断腱，无解剖肌腱。
* 解封材料仅在冻结和复验后另记。门测输入哈希如下。

d9a1a4d99d5eb851e2f5d5bbf0267af5efa01bc4a7f8c1b263443454691acf1c  raw/phi.bin
eaf8d012362e8e148a078aa3c0a03e707494991d1e6a352730bdcc6bbb099060  pgpe.py
95d90c8167a6bdc500f183c29d98ccd701541b38cb3516ae46e04480e7d77c70  raw/RoundedCube20.xml
d3e31610bb6d8267462ba991af9c482a2e6caeae031494330474ee26e294d39a  raw/Sphere16.xml
77f730435d93daf96cbf0ab9fa89e36c377d1c3165ebff8ecfe8ee581dc9a228  raw/crawler.xml
e9a70743cc5c606f346912c7840a987ebb3eb18fd349763ae6d4c941d0765990  raw/quad.xml
a2edfb2f3962db301b43ec3a85149dc593eed8582c9fa6e0c42671103cced2db  raw/RoundedCube20_fixture.npz
4bf9141e53910853af5139865152b1a26c73d45dae0eab33aedb3c0577c1a8c6  raw/quad_fixture.npz
