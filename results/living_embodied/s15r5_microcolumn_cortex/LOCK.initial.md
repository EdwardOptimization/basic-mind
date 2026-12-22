# S1.5-R5 首次仿真前预注册

核心问题为乘性上下文路由下，通用共享微柱能否替代专用振荡器，零出生招募能否替代预置中心，原 DNA 扩容能否改善陌生场表现。四臂都保留路由，故不单独识别路由对干扰的因果效应。只用本轮测量。第一阶段只读指定 R4b 19 源文件、Quad/Crawler XML 和许可运行环境，第二阶段仅在封冠、门禁通过及 LOCK.md、frozen.sha256、champion.sha256 全部落盘并验签后加入 Hex12。所有输出局限本目录。禁止历史权重成绩等。默认验证及总清单通过后停驻。

## 设计与控制器

A CPG-Fixed8，60 维 240 B，M=8 J=21，逐拍对照原 R4b A。B CPG-GrowCol，61 维 244 B，0→16 J=37。C MicroRNN-Fixed8，68 维 272 B。D MicroRNN-GrowCol，69 维 276 B。固定臂 cap=8，生长臂训练 cap=16，扩容只在盲测用 cap=32。dyn=2cap，J=dyn+5。FP32 DNA 补零到 72，载荷按以下顺序排列。A/B 原 60 位全保留。C/D 仅保留 0..51,56..59 再追加行主序 W4,U6,alpha2。B/D 最后再追加 grow。令 T(g)=2 tanh(g/2)，gate(x)=(1+tanh(x))/2，soft(x)=x/sqrt(1+x²)，b=T(g)。

world.hpp、gpu_engine.py 原样，延迟执行 prev×.68f，原生内部 MuJoCo FP64 传感动作 FP32。四臂均 u=c.prev-c.q，loss=1，不读 y[0]，无脑内执行器增益、内缺口或图谱控制。共享原 A 的 Gene::change，突触五态 w,s1,s2,e,lag 全零出生。f 为 3 维命令加 .35×y[1,2] 及 .2×y[4..9]。feat[dyn..dyn+4] 为原始 y[1,2] 加 .2×y[4..6]。Fixed8 按原 A 的 Hadamard 符号三轴除 sqrt(3) 及四维 .105 初始化，beta=g.initial。CPG 严格复制原 A 半径、角度、混合、耦合及 (.56,0) 初态。以下约定也由末尾嵌入的 C++ 源码精确定义。

GrowCol 全柱 center,beta,h 与 active,nov,cooldown 零出生。theta=.15+3.85 gate(T(grow))。仅 adapt 在 softmax 前招募，空集立即招募，否则 dmin=min ||f-center||²，nov=.95 nov+.05 dmin，cooldown=max(0,cooldown-1)。未满且倒计时为零且 nov>theta 时招募。每次以 f、g.initial、相应核的初态建一柱，active++，nov=0，cooldown=50。仅活跃柱 p=softmax(-beta ||f-center||²)，沿用 A 在 adapt 时按 p 锐化及拉近。只计算活跃柱的 p·h 与五路 IMU，其他柱特征及突触恒零且跳过。纯读时原型、门限状态、五态及柱数全部冻结，h 继续演化。
MicroRNN 全柱共享 W=T(g),U=T(g)/2,alpha=.04+.94 gate(T(g))，h=(0,0) 出生。eta 在 adapt 时为 .04 gate(b39) soft(randomSum/sqrt(n))，否则 0。同步更新 h'=(1-alpha)⊙h+alpha⊙tanh(W h+U[p,feat[dyn],feat[dyn+1]]ᵀ+[eta,-eta]ᵀ)，输出 p h'。无投影、特征值约束、三角函数或预置非零 h。

每重复 PCG64(60000+r) 依次抽共享核心 N(0,.35²)×60、I+N(0,.6²) 的 2×2 QR，Q 各列乘 sign(diag R)，det<0 翻最后一列。W0=1.25Q，中心 2 atanh(W0/2)。U0 抽 6 个 N(0,.30²) 裁至 ±.85，中心 2 atanh(U0)。alpha 原基因均 +.50，以公式为准。最后共享 grow 中心 N(0,.35²)。每代每重复 128 对镜像，共每臂 256 对，噪声共享 60+12+1，按载荷选取。PGPE 中秩 /255 居中，梯度均值，Adam(.9,.999,1e-8) lr=.08，sigma 线性 .35→.10。报告 C/D 两重复初始、75 代均值及最终择优冠军的 W、J0=I-diag(alpha)+diag(alpha)W 谱。离线常输入 (p,0,0)，p=1/16,1/8,1，零状态无噪声 4096 拍，尾 1024 拍振幅 <1e-7 判静止，否则 2..256 滞后最大差 <1e-5 判周期，否则持续变化。

## 训练与测量

RTX 5080、MuJoCo/mujoco_warp 4.2.0、Warp 1.20.1，calm_healthy_only=True，cone=0 Newton12 warn_overflow=0，单拍图双流，控制 50 Hz 物理 200 Hz。75×180 s，每代 4 臂×2 重复×256 个体×2 种子×4 场（3 Quad8+1 Crawler6，12288+4096），共 1228800。沿用 streams.py 及 2U+2K，U=直立秒比例+全程直立奖励，K=后半程 rho_cmd×V 的均值，细节见 atlas.py。无风暴伤害。保留每重复 55/65/75 代均值及 46..75 最高抽样，平分取先。原生 cone=1，8217..8224 ×4 健康场 330s 共 1024，按 2U+2K 均值每臂择一，平分取首，四冠军须互异。

8101..8132 五逆境伤场，原生 330s，20..40s 感觉噪声及风 10 倍，60..300s 依次断路掩码 10,160,奇数关节增益30%,40,170，300..330s 修复。A/B/C/D、A-NoPlastic/D-NoPlastic 仅从60s起冻结五态、B-M32/D-M32 只放宽 cap 到 32（J=69，复用同一 DNA）。1280 主生命，270s 各克隆三份独立纯读副本共3840，沿用 R4b 六向各4s、前停后各4s、60s 零样本航点含300s修复。柱数采样 0,1,20,40,60,70,270,300,330 秒，差分 M270-M60 及 M40-M20，逐生命记录 theta。报告分期直立、误差、可塑噪声能量、K 与路由集中度。

每种子等权五场配对。hit6=直立且误差≤.45 比例，cos6=六向平均余弦，spin_cos=后两向余弦，hold_err=停段平面速率 mm/s，waypoint_pass=直立且推进≥40 mm/s，waypoint_mm_s=平均推进，Hex12_pass 仅第五场，upright=直立秒占比，K_obs_270=rho270 V270，wake_ratio=60..70 与50..60 秒五场平均探索方差之比。计数指标用整数差后还原。12 对比 (C+D-A-B)/2、(B+D-A-C)/2、(D-C)-(B-A)、B-A、C-A、D-A、D-B、D-C、A-A_NoPlastic、D-D_NoPlastic、B_M32-B、D_M32-D。去零差后并列取平均秩，枚举符号和分布的双侧精确配对 Wilcoxon，唯一全局 120 项 Holm α=.05。无显著差异不作等效结论。

独立门禁 PCG64 71234/71235/71237，C++ 数学流 mt19937(817+arm)，6/8/12 通道开环 128 拍含跨阈值招募、冻结和纯读，GPU/原生动作最大差 <1e-4，48 置换 <1e-12，10万次奇对称和零漂移、y[0] 翻转、A 同 DNA 原版差、非活跃突触及纯读招募漂移严格零。断路全子步力矩零，按臂场阶段最慢 p99 控制拍 <.2 ms 不含物理。默认 verify.py 重编译全量回放并比对分数、逐秒记录及探针字节，独立复算 120 项，raw 小于 30000000 字节，校验 checksums.sha256。

## 控制器精确定义
~~~cpp
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace infant {
constexpr int G = 72, K = 32, J = 69;
using Vec = std::array<double, 3>;
using Z = Vec;
using Field = std::array<double, 11>;
inline double soft(double x) { return x / std::sqrt(1 + x * x); }
inline double gate(double x) { return .5 + .5 * std::tanh(x); }
struct Gene {
  bool grow, general;
  double W[2][2]{}, U[2][3]{}, alpha[2]{}, theta=0;
  double b[60]{}, leak, fast, slow, bal, trace, rate, rho, white,
      initial = 0, pull = 0, sharpen = 0, cs = 0, sn = 0, mix = 0, link = 0,
      base, damp;
  explicit Gene(const float *g, int arm) : grow(arm & 1), general(arm >= 2) {
    int pos = 0;
    for (int j = 0; j < 60; j++) {
      if (general && (j >= 52 && j <= 55))
        continue;
      b[j] = 2 * std::tanh(.5 * g[pos++]);
    }
    if (general) {
      for (auto &row : W)
        for (double &z : row)
          z = 2.0 * std::tanh(.5 * g[pos++]);
      for (auto &row : U)
        for (double &z : row)
          z = std::tanh(.5 * g[pos++]);
      for (double &z : alpha)
        z = .04 + .94 * gate(2 * std::tanh(.5 * g[pos++]));
    }
    if(grow) theta=.15+3.85*gate(2*std::tanh(.5*g[pos++]));
    leak = .00001 + .00044 * gate(b[28] - .6);
    fast = .01 + .28 * gate(b[29]);
    slow = .0004 + .022 * gate(b[30]);
    bal = .015 + 1.8 * gate(b[31] - .85);
    trace = .48 + .51 * gate(.64 + b[34]);
    rate = .01 + .17 * gate(b[44] - .45);
    rho = .96 * gate(.72 + b[45]);
    white = std::sqrt(1 - rho * rho);
    initial = .18 + 1.64 * gate(b[46] - .45);
      pull = .006 * gate(b[47] - .55);
      sharpen = .002 + .056 * gate(b[48]);
    if (!general) {
      double radius = 1.035 + .39 * gate(b[52] - .26),
             angle = .19 + .65 * gate(b[53] - .15);
      cs = radius * std::cos(angle);
      sn = radius * std::sin(angle);
      mix = .53 + .465 * gate(.54 + b[54]);
      link = .036 * b[55];
    }
    base = .004 + .09 * gate(b[58] - .45);
    damp = .6 * gate(b[59] - .64);
  }
  // A single bias-free odd recurrent cell. Context holds even variables only.
  inline Vec change(double w, double s1, double s2, double ue, double ctx,
                    double tau) const {
    double z[4];
    for (int i = 0; i < 4; i++) {
      auto a = b + 4 * i;
      z[i] = soft(.003 * a[0] * w + .075 * a[1] * s1 + .16 * a[2] * s2 +
                  12 * a[3] * ue);
    }
    auto read = [&](int k) {
      return soft(b[k] * z[0] + b[k + 1] * z[1] + b[k + 2] * z[2] +
                  b[k + 3] * z[3]);
    };
    return {tau * (ctx * .038 * read(16) - leak * w),
            tau * fast * (read(20) - s1), tau * slow * (read(24) - s2)};
  }
};
struct Syn {
  double w = 0, s1 = 0, s2 = 0, e = 0, lag = 0;
};
struct Channel {
  Syn syn[J]{};
  double q = 0, prev = 0, power = .0004, cross = .0004, r = 0, color = 0;
};
struct Brain {
  Gene g;
  int n;
  std::vector<Channel> a;
  int cap, active=0, cooldown=0;
  double nov=0;
  Field last{};
  Field center[K]{};
  double beta[K]{}, baseline = 0, smooth = 0, mu[K]{}, h[K][2]{}, feat[J]{};
  explicit Brain(int count, const float *dna, int arm, int capacity=16)
      : g(dna, arm), n(count), a(n), cap(g.grow?capacity:8) {
    if (g.grow) return;
    active=8;
    constexpr double basis[4][4] = {
        {1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}};
    for (int k = 0; k < active; k++) {

      double sign = k < 4 ? 1 : -1;
      for (int j = 0; j < 3; j++)
        center[k][j] = sign *
                       basis[j == 0   ? 2
                             : j == 1 ? 1
                                      : 3][k % 4] /
                       std::sqrt(3.);
      for (int j = 0; j < 4; j++)
        center[k][3 + j] = .105 * basis[j][k % 4] * sign;
      h[k][0] = g.general ? 0. : .56;
      beta[k] = g.initial;
    }
  }
  // The two booleans are external interventions only.
  double drive = 0;
  template<class Input> double tick(const Input *x, const double *noise, double *out, bool adapt,
              bool plastic, const Z &z, double v) {
    constexpr double loss = 1.;
    const auto y = x + 3 * n;
    auto b = g.b;

    int dyn = 2*cap;
    Field f{z[0], z[1], z[2]};
    for (int j = 0; j < 8; j++) {
      double raw = y[j + (j < 2 ? 1 : 2)];
      f[3 + j] =
          raw * (j < 2 ? .35 : .2);
      if (j < 5)
        feat[dyn + j] = (j < 2) ? raw : f[3 + j];
    }
    last = f;
    double variance = 0;
    double mod = std::tanh(b[56] * (v - baseline));
    double pooled = 0, randomSum = 0;
    for (int i = 0; i < n; i++) {
      auto &c = a[i];
      if (adapt) {
        double u = c.prev - c.q, d = x[i] - c.q;
        c.power += g.rate * (u * u - c.power);
        c.cross += g.rate * (u * d - c.cross);
        c.r = soft(3 * c.cross / (c.power + .000025));
        c.q = x[i];
        c.prev = x[2 * n + i];
        c.color = g.rho * c.color + g.white * noise[i];
      }
      pooled += c.r;
      randomSum += c.color;
    }
    double mean = double(pooled / n);
    if (adapt) {
      baseline += g.base * (v - baseline);
      smooth += g.rate * (v - smooth);
    }
    double speed = soft(smooth);
    drive = loss;
    double ctx = loss * 2 * gate(b[32] * speed);
    {
      if(g.grow && adapt) {
        if(active) {
          double nearest=1e100;
          for(int k=0;k<active;k++) {
            double d=0;
            for(int j=0;j<11;j++) {
              double q=f[j]-center[k][j];
              d+=q*q;
            }
            nearest=std::min(nearest,d);
          }
          nov=.95*nov+.05*nearest;
          if(cooldown>0) --cooldown;
        }
        if(!active || (active<cap && !cooldown && nov>g.theta)) {
          int k=active++;
          center[k]=f;
          beta[k]=g.initial;
          h[k][0]=g.general?0.:.56;
          h[k][1]=0.;
          nov=0; cooldown=50;
        }
      }
      double target = .18 + 3.9 * gate(b[49] + b[50] * speed);
      double top = -1e100, total = 0;
      for (int k = 0; k < active; k++) {
        double d = 0;
        for (int j = 0; j < 11; j++) {
          double e = f[j] - center[k][j];
          d += e * e;
        }
        mu[k] = -beta[k] * d;
        top = std::max(top, mu[k]);
      }
      for(int k=0;k<active;k++) {
        auto &p=mu[k];
        p = std::exp(p - top);
        total += p;
      }
      for (int k = 0; k < active; k++) {
        double p = mu[k] /= total;
        double e = h[k][0], i = h[k][1];
        // Shared rhythm modulation, no channel-specific oscillator or input
        // index.
        double jitter = adapt ? .04 * gate(b[39]) * loss *
                                    soft(randomSum / std::sqrt(double(n)))
                              : 0;
        if (g.general) {
          double r0=g.W[0][0]*e+g.W[0][1]*i+g.U[0][0]*p+g.U[0][1]*feat[dyn]+g.U[0][2]*feat[dyn+1]+jitter;
          double r1=g.W[1][0]*e+g.W[1][1]*i+g.U[1][0]*p+g.U[1][1]*feat[dyn]+g.U[1][2]*feat[dyn+1]-jitter;
          h[k][0]=(1-g.alpha[0])*e+g.alpha[0]*std::tanh(r0);
          h[k][1]=(1-g.alpha[1])*i+g.alpha[1]*std::tanh(r1);
        } else {
        h[k][0] += g.mix * (std::tanh(g.cs * e - (g.sn + jitter) * i +
                                      g.link * (p + feat[dyn])) -
                            e);
        h[k][1] += g.mix * (std::tanh((g.sn + jitter) * e + g.cs * i +
                                      g.link * (feat[dyn+1] - p)) -
                            i);
        }
        if (adapt) {
          beta[k] += g.sharpen * p * (target - beta[k]);
          for (int j = 0; j < 11; j++)
            center[k][j] += g.pull * p * (f[j] - center[k][j]);
        }
        feat[2 * k] = p * h[k][0];
        feat[2 * k + 1] = p * h[k][1];
      }
    }
    for (int i = 0; i < n; i++) {
      auto &c = a[i];
      auto ch = [&](int j) {
        return gate(b[j] + b[j + 1] * c.r + b[j + 2] * mean);
      };
      double m = .12 + 2.48 * ch(35),
             sigma = adapt ? (.012 + .203 * ch(38)) : 0,
             p = .02 + 1.98 * ch(41);
      variance += sigma * sigma;
      double xi = adapt ? sigma * c.color : 0., u = 0;
      for (int t=0;t<2*active+5;t++) {
        int j=t<2*active?t:dyn+t-2*active;
        auto &s = c.syn[j];
        u += s.w * feat[j];
        if (plastic) {
          s.e = g.trace * s.e + s.lag;
          s.lag = feat[j] * xi;
          Vec d = g.change(s.w, s.s1, s.s2, mod * p * s.e, ctx,
                           j < dyn ? 1. : g.bal);
          s.w += d[0];
          s.s1 += d[1];
          s.s2 += d[2];
        }
      }
      out[i] = std::tanh((m * u - g.damp * x[n + i]) + xi);
    }

    return variance / n;
  }
};
} // namespace infant
~~~
2026-12-21T15:02:55,226362439+00:00
