# B2 先验与实现边界

只导入 streamdna 的 160 B champ_mirror_pure_seed303.bin 和原样 PGPE-ClipUp，B1 的两个训练 XML、局部控制器及双精度和 CUDA 框架，S2-H3b 的两个训练 XML、手部观察与评分约定。哈希如下。

95d90c8167a6bdc500f183c29d98ccd701541b38cb3516ae46e04480e7d77c70  raw/RoundedCube20.xml
d3e31610bb6d8267462ba991af9c482a2e6caeae031494330474ee26e294d39a  raw/Sphere16.xml
77f730435d93daf96cbf0ab9fa89e36c377d1c3165ebff8ecfe8ee581dc9a228  raw/crawler.xml
d9a1a4d99d5eb851e2f5d5bbf0267af5efa01bc4a7f8c1b263443454691acf1c  raw/phi.bin
e9a70743cc5c606f346912c7840a987ebb3eb18fd349763ae6d4c941d0765990  raw/quad.xml
eaf8d012362e8e148a078aa3c0a03e707494991d1e6a352730bdcc6bbb099060  pgpe.py

72 个小端 float32 只包括 40 个 SiLU 参数及 B1 的 32 个标量。固定解释器提供 RMS、两状态递归、三因素脊髓可塑性、幅值上限、噪声与局部时间常数映射。每生从零构造全部可塑权重。新增每通道 12 个在线前向突触及推进基，消耗运行内存，不计入遗传字节。接触负载统一取 qfrc_constraint[6+c]，含关节限位等约束，不是纯接触力传感器。B1 用 qfrc_actuator。物理接口提供腿部平移和偏航或物体世界角速度、局部速度和约束力，执行器比例、损伤位置和任务评分留在环境。所用物理模型是关节位置舵机，手指四个关节一起失去驱动，非解剖肌腱模型。
