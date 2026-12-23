# 通过 release.sha256 后的盲测输入

B1 raw/hex.xml 原样，S2-H3b sealed/UnseenBlock24.xml 90 g 和 RoundedCube24.xml 60 g 原样。S2-H3b sealed/Sphere24.xml 原为 60 g，存 raw/source_sphere.xml，按要求仅将物体各几何体质量等比放大 1.5 至 90 g，惯量随 MuJoCo 重算。八个对角方向按 (-1,+1) 三维笛卡尔积归一化。腿重载用 mj_setConst 重算 2.5 倍躯干质量与惯量。WrongIntent 对基轴按 (d+2)%6，斜向沿用同样的坐标轮换。NoPlastic 从出生禁写并保留接地噪声。DoubleScale 加倍所有传感值。
