# M9 预注册
正式种子 101–120，split 1，每形态 k=0..3，训练仅 tiny split 0 每种六具。Dev 1,2 split 0 每种一具，按传感和家族共同选择三臂平均最小的配置，零起始行号。每臂分数为 Task1 P2 末100与P4 首50拍 MSE 等权加 0.03 倍全程倒置率。仅做联合配置搜索。Dev 发现并修正 MPC 候选广播问题后重跑。所有测试模板见过 Dev，正式实例未见。
A1 理想，A2 电流滞后一拍，偏置均匀 ±.08，读噪 .08。A2/A3 测量标准差 q=.003，dq=.04，归一 IMU=.005。A3 无电流，一拍动作队列，预测器学习实际到达动作到下一状态，训练随机动作序列首拍为零。对称边用相邻重力和及逐元积，避免额外绝对姿态。红线和壳均仅用角与法向力。传感偏置在回归中作截距消去，经典不把电流偏置当作机械偏置。神经雅可比中心差分，A2 延迟投影与电流融合。三槽在线最近邻，初始正常槽，召回只混合增益，W 不重置。并行臂共享张量布局，非槽行禁写禁读出。所有硬件故障施加于到达动作，故障时点和标签不喂控制器。Task2 中性 PD 正常四候选各200拍，按世界+x位移减0.3倍倒置率择优，重置后所有档共享。
主检验仅 Task1 每档 C5−C2 P2[300,400)，C6−C2 和 C6−C5 P4[600,650)，拍前真值关节均方，先身体再形态等权，20种子双侧配对 t，df19，95% CI，统一 Holm .05，精确双侧符号翻转。其余均探索性。Trec 为阶段起连续10拍关节均方≤.04 且正立且两伤节点未红线的首拍偏移，未达记200。红线为两伤节点拍均率，倒置 Rzz≤0，速度世界+x m/s。初始穿透零，四子步和步末采样压入严格小于26mm，接触按采样点计。失败保留全部结果，不改门。
## 网格及分数
顺序 kp kd 前馈 窗长 岭 召回率 MPC幅度 W步长。每四拍更新。

```json
[
  [
    1.85,
    0.64,
    0.36,
    12,
    0.001,
    0.55,
    0,
    0
  ],
  [
    2.6,
    0.74,
    0.4,
    20,
    0.003,
    0.75,
    0,
    0
  ],
  [
    1.4,
    0.48,
    0.32,
    8,
    0.0004,
    0.65,
    0,
    0
  ],
  [
    3,
    0.86,
    0.45,
    32,
    0.004,
    0.5,
    0,
    0
  ]
]
```

```json
[
  [
    1.85,
    0.64,
    0.36,
    12,
    0.001,
    0.55,
    0.12,
    0.08
  ],
  [
    2.6,
    0.74,
    0.4,
    20,
    0.003,
    0.75,
    0.08,
    0.05
  ],
  [
    1.4,
    0.48,
    0.32,
    8,
    0.0004,
    0.65,
    0.17,
    0.1
  ],
  [
    3,
    0.86,
    0.45,
    32,
    0.004,
    0.5,
    0.06,
    0.03
  ]
]
```

```json
{
  "3_1": {
    "values": [
      [
        0.27213349391962366,
        0.12514373136255383,
        0.1120010090500207
      ],
      [
        0.26406119700962755,
        0.08773397878113799,
        0.08296839873341282
      ],
      [
        0.27886513741278807,
        0.1267528180188003,
        0.12625192164973148
      ],
      [
        0.265585650930317,
        0.07775325635510956,
        0.08155918562739416
      ]
    ],
    "chosen": 3
  },
  "3_4": {
    "values": [
      [
        0.2717364810345941,
        0.15994624204482852,
        0.14512853956644362
      ],
      [
        0.2612384918122222,
        0.09118007315229436,
        0.15860937200996536
      ],
      [
        0.27794285908957167,
        0.15382229827002444,
        0.15536955246749765
      ],
      [
        0.2552556479141576,
        0.08818174850374899,
        0.09981315499863187
      ]
    ],
    "chosen": 3
  },
  "1_1": {
    "values": [
      [
        0.2679401736382069,
        0.0774767717806876,
        0.07645456284176855
      ],
      [
        0.25487244915515744,
        0.0810120014853642,
        0.0805965589789933
      ],
      [
        0.28180224092669665,
        0.08624210872469591,
        0.08423928241470098
      ],
      [
        0.24979310529081714,
        0.06478536591066561,
        0.06481393691650598
      ]
    ],
    "chosen": 3
  },
  "1_4": {
    "values": [
      [
        0.2699950565590352,
        0.07958587819121354,
        0.07761034153642964
      ],
      [
        0.25583218429735205,
        0.06510951258757364,
        0.07940514615411699
      ],
      [
        0.27037486574710323,
        0.08434844149298053,
        0.08362339324253819
      ],
      [
        0.24921573833006513,
        0.06409164517317188,
        0.061220170209912717
      ]
    ],
    "chosen": 3
  },
  "2_1": {
    "values": [
      [
        0.27455777291529176,
        0.07157953568819306,
        0.08070989645110571
      ],
      [
        0.25426039631274217,
        0.07989629125538981,
        0.06706428544254162
      ],
      [
        0.2786516747489925,
        0.09378373811667877,
        0.08917533717614244
      ],
      [
        0.26055258548594895,
        0.06481653137088661,
        0.06183784252799437
      ]
    ],
    "chosen": 3
  },
  "2_4": {
    "values": [
      [
        0.26650473231241234,
        0.07109824839022674,
        0.06707759987447687
      ],
      [
        0.2663177693468258,
        0.07550208545412326,
        0.06630997534063719
      ],
      [
        0.27868803602559694,
        0.09284628447039676,
        0.1009709407132786
      ],
      [
        0.2541455167415581,
        0.07067352988564872,
        0.06986344029549119
      ]
    ],
    "chosen": 3
  }
}
```

```json
{
  "Snake31": {
    "speed": 0.0007176513480768609,
    "flip": 0.7407709360122681,
    "start": 0.0,
    "maxmm": 2.211775189963468,
    "contacts": 0.0
  },
  "Snake32": {
    "speed": 0.0005875965388484263,
    "flip": 0.866484522819519,
    "start": 0.0,
    "maxmm": 2.2715625131897004,
    "contacts": 0.0
  },
  "Snake41": {
    "speed": 0.0025794021468592884,
    "flip": 1.067131757736206,
    "start": 0.0,
    "maxmm": 2.3436849715591372,
    "contacts": 0.0
  },
  "Snake42": {
    "speed": 0.001603196817696083,
    "flip": 0.877608060836792,
    "start": 0.0,
    "maxmm": 2.2290168685044285,
    "contacts": 0.0
  },
  "Biped41": {
    "speed": 0.0057509770633106866,
    "flip": 0.8125005960464478,
    "start": 0.0,
    "maxmm": 1.6571864898496207,
    "contacts": 0.0
  },
  "Biped42": {
    "speed": 0.017656651871720188,
    "flip": 0.7513663172721863,
    "start": 0.0,
    "maxmm": 2.9042260960032396,
    "contacts": 0.0
  },
  "Worm51": {
    "speed": 0.0010021656122143298,
    "flip": 0.7607068419456482,
    "start": 0.0,
    "maxmm": 2.954052617976006,
    "contacts": 0.0
  },
  "Worm52": {
    "speed": 0.0011476340747729487,
    "flip": 0.8991315364837646,
    "start": 0.0,
    "maxmm": 2.3385219506033597,
    "contacts": 0.0
  },
  "Tripod61": {
    "speed": 0.007758792839936147,
    "flip": 0.5659618377685547,
    "start": 0.0,
    "maxmm": 2.4114461693446816,
    "contacts": 0.0
  },
  "Tripod62": {
    "speed": 0.002811742936989486,
    "flip": 0.5491642355918884,
    "start": 0.0,
    "maxmm": 1.9688178176124929,
    "contacts": 0.0
  },
  "Mantis71": {
    "speed": 0.014718766101070384,
    "flip": 0.34877556562423706,
    "start": 0.0,
    "maxmm": 0.9586288713141454,
    "contacts": 0.0
  },
  "Mantis72": {
    "speed": 0.014071638004211818,
    "flip": 0.8757230043411255,
    "start": 0.0,
    "maxmm": 1.810098253587137,
    "contacts": 0.0
  }
}
```

## XML 精确生成器及结构检查
断电30秒末最大广义速率<.02，反相六拍差>.1 rad，初始零穿透。Dev XML 见 dev/。
```python
import numpy as np, mujoco as mj, json
from pathlib import Path

assert mj.mj_versionString() == "4.0.0"
tiny = ["Snake3", "Snake4", "Biped4"]
zoo = tiny + ["Snake6", "Snake8", "Quad8", "Hex12"]


def vec(x):
    return " ".join(map(str, x))


import ctypes as ct

test = ["Worm5", "Tripod6", "Mantis7"]
zoo = tiny + test


def depth(d):
    return max(0.0, float(-d.contact.dist.min(initial=0)))


class Body:
    def __init__(self, name, seed, split, k, lift=True):
        n = int("".join(filter(str.isdigit, name)))
        snake = name.startswith(("Snake", "Worm"))
        self.r = np.random.default_rng([seed, split, zoo.index(name), k])
        u = self.r.uniform
        L = u(0.115, 0.155)
        root = 0.09 if snake else 0.17
        h = 0.05 if snake else 1.7 * L + 0.038
        xml = f'''<mujoco><compiler angle="radian"/><option timestep=".005" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
    <default><geom friction="{u(0.45, 1.15)} .005 .0001" solref=".01 1" contype="1" conaffinity="3"/></default>
    <worldbody><geom type="plane" size="0 0 .1" contype="2" conaffinity="1"/>
    <body pos="0 0 {h}"><freejoint/><geom type="capsule" size="{0.033 if snake else 0.061}" fromto="{-root} 0 0 {root} 0 0" mass="{u(0.25, 0.45) if snake else u(0.65, 1.1)}"/>'''
        if name == "Mantis7":
            xml = xml.replace("-0.17 0 0 0.17", "-0.24 0 0 0.10").replace(
                'mass="', 'mass="1.32" user="'
            )
        motors = ""
        self.A = np.zeros((n, n), np.float32)
        for i in range(n):
            mass = u(0.11, 0.2)
            if name == "Worm5":
                pos = end if i else [root, 0, 0]
                end = [L * [1, 0.81, 1.21, 0.94, 1.13][i], 0.006 * (-1) ** i, 0]
                axis = ".19 1 .23" if i % 2 == 0 else "-.15 .24 1"
            elif name == "Tripod6":
                j = i // 2
                a = j * 2 * np.pi / 3 + 0.13
                r = np.array([np.cos(a), np.sin(a), 0])
                pos = (
                    end
                    if i % 2
                    else r * (0.074 + 0.005 * j) + [0.013, -0.008, 0.003 * j]
                )
                end = L * (
                    r * ([0.85, 0.74, 0.8][j] if i % 2 == 0 else -0.17)
                    + [0, 0, -0.85 - 0.015 * i]
                )
                axis = vec([*r[:2], 0.12] if i % 2 == 0 else [-r[1], r[0], 0.09])
            elif name == "Mantis7":
                pos = (
                    end
                    if i in (1, 3, 5)
                    else {
                        0: [0.16, 0, 0],
                        2: [-0.08, 0.046, 0],
                        4: [-0.072, -0.047, 0],
                        6: [-0.153, 0.025, 0],
                    }[i]
                )
                end = L * np.array(
                    [
                        [1.21, 0.12, -0.72],
                        [0.45, -0.09, -1.06],
                        [-0.41, 0.63, -0.81],
                        [0.17, 0.23, -0.96],
                        [0.18, -0.73, -0.74],
                        [-0.41, -0.18, -1.01],
                        [-0.26, 0.14, -1.79],
                    ][i]
                )
                axis = [
                    ".13 1 .15",
                    "0 1 .22",
                    "1 .2 0",
                    "0 1 .1",
                    "1 0 .3",
                    ".1 1 0",
                    "1 .25 .1",
                ][i]
                if i == 6:
                    mass *= 2
            elif snake:
                pos = [root if not i else L, 0, 0]
                end = [L, 0, 0]
                axis = "0 1 0" if i % 2 == 0 else "0 0 1"
                if i:
                    self.A[i, i - 1] = 1
            else:
                side = 1 if i % 4 < 2 else -1
                pos = (
                    end
                    if i % 2
                    else [
                        np.linspace(-0.14, 0.14, n // 4)[i // 4] if n > 4 else 0,
                        side * 0.045,
                        0,
                    ]
                )
                end = [
                    (-0.35 if i % 2 else 0.35) * L,
                    side * L * (0.15 if i % 2 else 0.72),
                    -L * (0.95 if i % 2 else 0.75),
                ]
                axis = "0 1 0" if i % 2 else "1 0 0"
                if i % 2:
                    self.A[i, i - 1] = 1
                else:
                    self.A[i, :i:2] = 1
            xml += f'<body pos="{vec(pos)}"><joint name="j{i}" axis="{axis}" range="-1.22 1.22" armature=".003" stiffness="{u(0.55, 0.95)}" damping="{u(0.075, 0.12)}"/><geom type="capsule" size=".026" fromto="0 0 0 {vec(end)}" mass="{mass}"/>'
            motors += f'<motor joint="j{i}" gear="{u(1.7, 2.3)}"/>'
            if not snake and i % 2:
                xml += "</body></body>"
            if name == "Mantis7" and i == 6:
                xml += "</body>"
        self.xml = (
            xml
            + "</body>" * (1 + n * snake)
            + "</worldbody><actuator>"
            + motors
            + "</actuator></mujoco>"
        )
        self.m = m = mj.MjModel.from_xml_string(self.xml)
        self.A = np.zeros((n + 1, n + 1), np.float32)
        self.A[np.arange(1, n + 1), m.body_parentid[2:] - 1] = 1
        self.d = d = mj.MjData(m)
        d.qpos[7:] = u(-0.04, 0.04, n)
        self.depth = 0
        mj.mj_forward(m, d)

        if lift and depth(d):
            d.qpos[2] += depth(d) + 0.002
            mj.mj_forward(m, d)
        self.start = depth(d)
        assert not lift or self.start == 0


lib = ct.CDLL("./phys.so")
lib.step.restype = None


class Batch:
    def __init__(self, keys):
        self.ws = w = [Body(*k) for k in keys]
        self.B = b = len(w)
        self.ptr = [
            (ct.c_void_p * b)(*[getattr(x, f)._address for x in w]) for f in "md"
        ]
        self.A = np.zeros((b, 8, 8), "f")
        self.mask = np.zeros((b, 8), "f")
        self.p = np.tile(np.arange(8), (b, 1))
        self.f = np.ones_like(self.mask)
        for i, x in enumerate(w):
            n = x.m.nu
            self.A[i, : n + 1, : n + 1] = x.A
            self.mask[i, 1 : n + 1] = 1
            p = x.r.permutation(n) + 1
            if np.all(p == np.arange(n) + 1):
                p = np.roll(p, 1)
            self.p[i, 1 : n + 1] = p
            self.f[i, x.r.choice(n, 2, False) + 1] = [-1, 0.45]
        self.row = np.arange(b)[:, None]
        self.inv = self.p.argsort(1)
        self.A = self.A[self.row, self.p][self.row, :, self.p].transpose(0, 2, 1).copy()

    def step(self, u=None, a=1):
        v = (
            np.zeros_like(self.mask)
            if u is None
            else np.ascontiguousarray(u[self.row, self.inv], dtype="f")
        )
        s = np.zeros((self.B, 8, 13), "f")
        l = np.zeros((self.B, 6))
        lib.step(
            self.B,
            *self.ptr,
            *[ct.c_void_p(x.ctypes.data) for x in (v, s, l)],
            int(u is not None),
            int(a != 3),
        )
        assert np.isfinite(s).all() and np.isfinite(l).all() and not l[:, 5].any()
        return s[self.row, self.p], l

```
