# E1 开发止步记录

**状态为 STOP。两道预门均失败，正式锁未签发。** 本文记录开发候选及实际使用的版本，不能据此启动正式实验。未构建六足模型，未执行双后膝考场，未生成或评估 601–616 的轨迹。

- `raw/evo_dna.npz` 的 SHA-256 为 `faa1043a5734db495f01d20810294ecb9c0372c28327f1b4919c9d2ecb32bba3`。归档文件 468 B，唯一数组 dna 含 52 个 float32，共 208 B。训练终选后写入，开发全程未变。
- `warm.pt` 的 SHA-256 为 `d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d`。`quad_env.py` 为 `ea45d91422cefb2437b71c59b9cf798cb4af82e05b5148f98ff9ae8f7321d13a`。历史对照依赖由独立进程记录在 `raw/hand_hashes.json`。
- 原设计与补充决定分别见 PLAN.md 与 ADDENDUM.md。训练前哈希表为 raw/pretrain.sha256。补充演化前哈希表为 raw/extension.sha256。最终全目录实质文件的哈希由 checksums.sha256 覆盖。它是本地完整性证据，没有外部时间戳或第三方签名。
- 排除清单本身、实验内未装完的 .venv、cache、.ruff_cache 和 tmp 临时目录。虚拟环境由 uv 在本目录建立，CUDA 12 下载超时后清掉本次下载缓存。原生训练使用本机现有 Python 3.12、PyTorch 2.11.0+cu130 和 MuJoCo 4.0.0，未安装或升级基础环境中的包。
- 训练只用 1–16。17–24 全量跟踪，未用于个体排名。101–108 全量开发。没有根据开发结果修改 DNA 或重选候选。

## 原请求的条件性检验清单

以下均未执行，也未计算正式 p 值。若获正式锁，原设计要求各项保留全部 16 对，方向为正，双侧配对 t 与精确枚举双侧 Wilcoxon 分别对全局十项 Holm 校正，两个校正值都小于 0.05。C0 和 C5 独立审计。

|编号|考场|配对量|
|---|---|---|
|C1.1|Quad8 前膝|EvoDNA − Explore-Frozen 末速|
|C1.2|同上|EvoDNA − Explore-Frozen 纯速|
|C1.3|同上|EvoDNA 末速 − 早速|
|C2.1|同上|EvoDNA − RandomDNA 末速|
|C2.2|同上|EvoDNA − RandomDNA 纯速|
|C2.3|同上|EvoDNA − L1e-HandRef 纯速|
|C3.1|Quad8 后膝|EvoDNA − Explore-Frozen 末速|
|C3.2|同上|EvoDNA − Explore-Frozen 纯速|
|C4.1|Hex12|EvoDNA − Explore-Frozen 末速|
|C4.2|同上|EvoDNA − Explore-Frozen 纯速|
