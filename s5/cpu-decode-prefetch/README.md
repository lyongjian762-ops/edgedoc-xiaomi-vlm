# S5.6：ARM CPU Decode 内核与访存优化（2026-12-01）

目标：从实际 MNN CPU Q4/64 生成路径入手，验证三个相互独立的优化假设，不更换模型、提示词、生成策略或视觉前端。全部使用鲁班猫 4 / RK3588S、eMMC Debian 11、Linux 5.10.160。MNN 固定到 `d407447ed56c4121a11ccbd266dc184ca1ead0c2`。不修改原库：在 PC 使用原 Release 构建的对象单独重新链接，未修改对象的 relink 与部署 `libMNN.so` SHA-256 完全相同；修改版只替换相应汇编对象或 sampler 对象，通过独立 `LD_LIBRARY_PATH` 选用候选库。`ldd` 记录证明完整流水线选用了对应候选。

## 1. 从模型到真实 ARM 指令

```text
CPU A76：Decode 一个 Token
  Llm::forwardVec({token}) → forwardRaw → MNN Module / Pipeline
                         ↓
  1×1 Convolution（Q4 权重低内存路径）
    动态量化输入 / 打包
    Q4 权重解包（高低 nibble）→ INT8
    ARM SDOT 对输入和权重做整数点积
    每量化组：FP32 scale / offset 校正和累加
    写出 FP16 路径结果
                         ↓
  lm_head → 248320 个词表 logits（host 可读 float）
                         ↓
  Sampler::sample → greedy 最大分数 Token → 下一轮
```

固定 MNN 源码（WSL `~/.cache/edgedoc-xiaomi-vlm/s5-mnn-3.6.1`）：`source/backend/cpu/compute/ConvInt8TiledExecutor.cpp:1174–1205` 选择 W4 GEMM；`source/backend/cpu/compute/Int8FunctionsOpt.cpp:2674–2715` 依据 `supportSDot` 选择 ARMv8.2 专用函数；`source/backend/arm82/asm/arm64/low_memory/MNNGemmInt8AddBiasScale_ARMV82_w4_Unit_FP16.S` 的 `TILE_1` 处理一行。注意函数名 FP16 表示该后端激活/输出路径，不是将 Q4 权重改为 FP16 权重。组内 SDOT 是整数运算，组间累加为 FP32。

真机 `/proc/cpuinfo` 支持 `asimddp`；A76 sysfs 报告 L1D 64 KiB、L2 512 KiB、L3 3072 KiB，cache line 64 B。本轮 `perf` 外壳存在，但 `perf_5.10` 不存在，因此没有使用 PMU cache-miss、DDR 事务或指令计数器；不能把理论字节估算称为已测物理带宽。未改内核、调频、权限或系统软件。

为验证真实分派，构建一个**只供诊断**的 trace 库，在 FP32、FP16 两个 W4 函数入口用原子计数器统计 `realDstCount == 1` 与其它行数的调用。它不用于性能对照：

| 诊断运行 | FP32 单行/多行 | FP16 单行 | FP16 其它行数 |
| --- | ---: | ---: | ---: |
| 真实 lm_head，5预热+30测量 | 0 / 0 | 140 | 0 |
| 最新整页通知单（98 内容 Token） | 0 / 0 | 68,604 | 4,416 |

次数是函数调用计数（包括多线程分块），不是模型图算子数，也不是每个计数都对应一个 Token。说明本轮修改针对实际命中的内核，而不是人为构造的玩具矩阵。

## 2. 方向一：软件预取未来的权重 cache line

在 `TILE1_BLOCKNUM` 入口增加守卫及 `PRFM`，不改变原乘加指令和运行时数据。两类候选：`near` 提前256 B、L1 KEEP；`far` 提前1024 B、L2 KEEP。每次发四个64 B cache line 提示。`(blockNum-currentBlock)*src_depth_quad*16` 是本tile剩余 packed 权重字节的保守下界（不计 scale/offset 的额外字节），仅当最后一个预取地址仍在此界内时发送。没有新增实际读取数据的 load，也没有越界访问已知权重；原有多行大 tile 路径不改。其假设是提前把连续权重从更远缓存搬近，在计算当前组时重叠访存。

真实矩阵各进行三轮独立进程，交替顺序，每轮5次预热、30次测量；全部绑定 A76 4–7，计时复用原 `mnn-linear/bench.cpp` 的 host-ready wall（输入pack后→输出readMap返回）。90组样本合并中位数如下，括号中为相对本组原库变化；每轮中位数另留 summary。

| 单行真实 Q4 算子 | 原库 | 近预取 | 远预取 |
| --- | ---: | ---: | ---: |
| lm_head 1024→248320 | 6.567 ms | 6.543 ms（−0.38%） | 7.134 ms（+8.63%） |
| up_proj 1024→3584 | 0.184 ms | 0.266 ms（+44.34%） | 0.299 ms（+62.23%） |

所有输出 FP32 文件 SHA256 相同。近预取 head 首轮出现 20.668 ms 的中位数异常，另两轮约6.52/6.54 ms，原库亦有波动。**实验结论：不选这两版。** 预取提示及边界计算可能增加指令/缓存竞争，原顺序权重访问已经较有效；缺少 PMU，具体微架构原因只是解释假设。

## 3. 方向二：量化组间累加留在寄存器

这次修改是真正的 FP16 路径汇编数据流优化，不是调整线程数。原 `TILE_1` 每组计算8个输出、用两个128位向量表示8个 FP32 部分和，若不是最后一组，将其写到临时 `accumBuffer`，下一组再读回相加：

```text
原版：group g → FP32 sums → store 32B → scratch
                  group g+1 ← load 32B ← scratch
候选：group g → FP32 sums → v2 / v14 → group g+1
```

先检查此分支寄存器使用：将原 `lu8` 的高 nibble 临时 `v14` 改复用已读完原 nibble 的 `v3`，量化校正中的输入求和也从 `v2` 移至该时刻可复用的 `v3`。保留 `v2`、`v14` 持有上组的两份部分和，用原顺序 `fadd` 与当前组相加。最后一组依然按原代码加入 bias、转换和输出，不改变舍入顺序与模型参数。源代码自动改动只限 `TILE_1`，有锚点与寄存器使用断言。

对于 group64、K=1024，一共有16组。每8个输出可避免15对×32 B 的 scratch 读写；lm_head 有31,040个8通道tile，故理论消除 **29,798,400 B（28.42 MiB）逻辑 scratch 读写/单次 head**，up_proj 消除430,080 B。这不是减少29.8 MB的DDR读取：原scratch通常非常小、反复命中 L1，权重的实际内存流量没有被测量或宣称下降。

### 独立算子（重新与原库三轮配对）

| 算子 | 原库 | register | 相对变化 |
| --- | ---: | ---: | ---: |
| lm_head | 6.531 ms | 6.550 ms | +0.28%（基本持平） |
| up_proj | 0.166 ms | 0.236 ms | +42.48%（小算子波动明显） |

### 完整三页异构流水线（ABBA 两组）

只切换原库/寄存器库，使用 R17 的同一 C++ 程序、GPU 抗混叠双三次、RKNN 视觉、Q4/64 权重与原图通知/票据/混排。每批共462个内容 Token，465次采样（含3个EOG）。逐页 RGB、视觉指纹、Token ID、正文与之前验证结果完全一致。

| 指标（两轮中位数） | 原库 | register | 相对变化 |
| --- | ---: | ---: | ---: |
| 三页累计 Decode | 12.267 s | 12.330 s | +0.51% |
| Decode ms/内容 Token | 26.552 | 26.689 | +0.51% |
| 三页完整进程墙钟 | 21.717 s | 21.956 s | +1.10% |

这是一个得到明确负结果的优化：逻辑内存访问减少不一定意味着速度增加。**不将 register 版替换原部署库。** 寄存器移动仍有指令成本，原 scratch 很可能已在近端缓存，且当前 head 主要要读取百兆权重。以上是由源码和测量推断的可能原因，不是 PMU 实测归因。

## 4. 方向三：无拷贝 NEON greedy 采样（有效）

固定 MNN `transformers/llm/engine/src/sampler.cpp:170–177,219–226,515–526`：`Sampler::createState()` 将 `readMap<float>()` 得到的整个词表分数 `assign` 到 `state.logits`，后续 pure greedy 只扫描最大值。我们不需要修改任意分数，因此可以直接扫描已有映射的 `const float*`。

```cpp
// 逻辑示意，真实代码另处理并列值、NaN、尾部和非ARM fallback。
if (mConfig.type == "greedy" && mConfig.select_type == "greedy"
    && mPipeline.size() == 1) {
    const float* ptr = logits->readMap<float>();
    const int n = logits->getInfo()->dim.back();
    if (ptr && n > 0) return edgedoc::greedy_scan(ptr, n);
}
// 原 MNN 全采样流水线保留，包括非纯 greedy 的 penalty/topK等。
```

[greedy_scan.hpp](greedy_scan.hpp) 在 AArch64 用四组 NEON float32x4 的独立比较链：一次处理16个分数并记录其索引；严格 `>` 更新 lane winner，最终并列最大值选更小 Token ID。与原逻辑保持首元素 NaN 时不更新、后续 NaN 不替代最大值、无穷/正负零和不足16长度尾部行为。保持原 MNN `sample_us` Timer 统计范围。只 relink `sampler.cpp.o`，不与预取或寄存器版混合。

一次完整 logits 是 `248320×4=993280 B`（970 KiB）。候选免去拷贝分配，以及复制阶段约1,986,560 B逻辑读+写/次；最终扫描仍然读取全部 logits，不是减少模型权重或词表。对本次465次采样约免去923,750,400 B逻辑复制读写，非硬件DDR流量计数。

### 独立扫描（真机 A76 单核）

读取真实 MNN head 输出 `rows-1.f32`，3个独立进程各预热10次并交替测量100次/策略（共300次/策略），输入/输出和校验在计时外。对随机长度1..1024共3072组（每长度普通、含中途NaN、首NaN），加6个定制边界，以及所有实际 logits 试验，选词均与原严格大于扫描一致（真实词表最大 Token ID 550）。PC 标量 fallback 检查通过，板端实际 NEON 版本三轮边界测试通过。

| 方式 | 合并中位数 |
| --- | ---: |
| 复制 vector + 原标量 argmax | 271.250 µs |
| 直接读指针 + 标量 argmax | 217.875 µs |
| 直接读指针 + NEON argmax | **91.438 µs（2.97×）** |

### 完整异构流水线（独立 ABBA）

| 指标（两轮中位数） | 原库 | 无拷贝 NEON | 相对变化 |
| --- | ---: | ---: | ---: |
| 三页采样累计 `sample_ms` | 145.249 ms | **43.174 ms** | **−70.28%** |
| 每次采样（含EOG）平均 | 0.3124 ms | **0.0928 ms** | −70.28% |
| 三页累计 Decode（不含采样） | 12.687 s | 12.093 s | −4.68%（不能直接归因） |
| 三页进程墙钟 | 22.357 s | 21.154 s | −5.38%（观察值） |

两轮实际采样累计原库145.45/145.05 ms，候选43.27/43.07 ms；墙钟原库22.516/22.197 s，候选21.068/21.240 s；所有462内容 token、465个含终止 Token ID 及正文与原版和11月30日参考逐字节一致。候选与原库峰值进程RSS约913 MiB，没有显著RSS下降；原向量分配寿命短，不能从逻辑拷贝节省推断RSS下降。单独的 `sample_ms` 真正可归因于本次代码改动，三页少约102 ms；Decode 本身没有更改计算，因此整页观察到的约1.20 s差值**不能全部归功于采样**，可能有缓存、频率、运行波动、流水线交叠等影响。两轮仍不足以建立严格5.38%整模型收益。保持原库默认，采样版作为通过当前小样本且有明确局部收益的候选，后续保留集/更长稳态验证后再决定是否固定。

## 5. 复现、源代码和归档

在 WSL 项目根目录（已有固定 MNN 源码/ARM64 Release 构建和工具链）：

```bash
cache="$HOME/.cache/edgedoc-xiaomi-vlm"
stage=$(mktemp -d "$cache/cpu-decode-verify.XXXXXXXX")
python3 -B s5/cpu-decode-prefetch/build_variants.py \
  "$cache/s5-mnn-3.6.1" "$cache/s5-mnn-arm64-debian11" "$stage/variants"
python3 -B s5/cpu-decode-prefetch/build_sampler.py \
  "$cache/s5-mnn-3.6.1" "$cache/s5-mnn-arm64-debian11" "$stage/sampler"
```

`build_variants.py` 先验证原库哈希与源文件 HEAD；仅替换指定对象的链接响应文件，保留完整原对象集及原链接参数，生成每个候选的汇编修改 Diff、源快照、库哈希及构建日志。`build_sampler.py` 类似，仅替换 sampler 对象。`run_bench.sh`、`run_register.sh`、`run_sampler.sh` 在隔离板端实验目录运行，沿用原模型包、真实操作数和已验证的 R17 流水线。需要将各候选 `libMNN.so` 放入 `lib/{trace,near,far,register,sampler}/`，不覆盖原部署库。单性能候选与 diagnostic trace 分开，trace 的速度记录不参与结论。

本次原始真机归档：[board-cpu-q4-prefetch-2026-12-01-XsO9wIU4](../results/board-cpu-q4-prefetch-2026-12-01-XsO9wIU4)，含351个校验通过的板端文件、41个运行目录、5个独立候选库、逐次测量CSV、完整OCR及Token、环境、加载路径与 SHA256；另存PC 构建 Diff、源码及日志（`build-evidence/`）。[统一统计](../results/board-cpu-q4-prefetch-2026-12-01-XsO9wIU4/summary.json)。

- [预取的实际汇编 Diff（FP16）](../results/board-cpu-q4-prefetch-2026-12-01-XsO9wIU4/build-evidence/near/fp16.diff)
- [寄存器累加的实际汇编 Diff](../results/board-cpu-q4-prefetch-2026-12-01-XsO9wIU4/build-evidence/register/fp16.diff)
- [采样器的实际 C++ Diff](../results/board-cpu-q4-prefetch-2026-12-01-XsO9wIU4/build-evidence/sampler/sampler.diff)
- [C++ NEON 扫描代码](greedy_scan.hpp) · [独立微基准和边界测试](greedy_bench.cpp)

重算所有统计并验证前次同输入结果：

```bash
python3 -B s5/cpu-decode-prefetch/summarize.py \
  s5/results/board-cpu-q4-prefetch-2026-12-01-XsO9wIU4 "$PWD"
```

下一步：从**实际 MNN packed 权重布局**查 runtime 权重 scale/offset 是否由FP16扩为FP32、其转换和读取量；若证明能无损存储且内核收益可能覆盖转换成本，再验证压缩元数据或按 cache line 组织 Q4 数据。先固定后端和量化，避免重复广播无效预取。对于追求完整 Decode 吞吐，优先做保留集和固定长页的稳定性复测、测量真实访存计数（仅在板卡工具链和权限支持时），而不是将采样局部3倍等同于整个 LLM 3倍。
