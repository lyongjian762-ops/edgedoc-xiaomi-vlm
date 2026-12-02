# S5：Mali-G610 原生 MNN Q4 Decode GEMV 优化

2026-12-01，鲁班猫 4 / RK3588S / Debian 11 eMMC。实验只修改独立构建的 MNN OpenCL Kernel，不替换原部署库，不重新量化，不改动 OCR Prompt、采样器、NPU 视觉模型或语言模型权重。固定 MNN 提交 `d407447ed56c4121a11ccbd266dc184ca1ead0c2`。

## 1. 优化对象与原理

```text
448×448 PNG → RKNN NPU 视觉编码 → 196×1024 特征
                → MNN OpenCL Prefill → 第一枚语言 Token
                → 每个 Token 的 Decode:
                     QKV / Gate / Up / Down / lm_head 等 Q4 GEMV
                       读压缩权重 → 解包 → 反量化 → 乘加 → Workgroup 归约
                     其他算子 → logits → 采样 → 下一枚 Token
```

Decode 中，一行激活向量乘以权重矩阵。MNN 将线性层导出为 1×1 Convolution，低内存 OpenCL 执行器在单行输入条件下选择 `gemv_conv_c8_buf`。对应上游源码：

- `source/backend/opencl/execution/buffer/ConvBufLowMemoryExecution.cpp` 的 `tuneGemvLowMemory`，选择编译选项和 Workgroup。
- `source/backend/opencl/execution/cl/gemv_conv1x1_buf.cl`，`UCHAR4_TO_CHAR8` 和 `gemv_conv_c8_buf`。

原实现每次取 4 个输入激活，8 个输出通道的权重按每字节两个 4-bit 数的顺序打包，读取后逐个移位、掩码和转换，再反量化及乘加。两个候选都在原 GPU Buffer 权重布局和原 Kernel 入口内部工作，不增加 CPU/GPU 数据往返，也不减少权重数据本身的字节数。

**Vector：** 用 OpenCL 向量位运算和 `shuffle2` 对高低 4-bit 交错重排：

```c
wei = CONVERT_FLOAT8(shuffle2(
    (uchar4)((b) >> (uchar4)4),
    (uchar4)((b) & (uchar4)15),
    (uchar8)(0,4,1,5,2,6,3,7)));
wei = wei * scale + offset;
```

每组字节的整数值及后续乘加顺序保持不变，希望降低解包指令开销。实际 GPU 编译器可能已经做了部分向量化，因此不预设收益。

**Group：** 对量化组内相同的 scale 和 offset，利用

`sum(x_i × (q_i × scale + offset)) = scale × sum(x_i × q_i) + offset × sum(x_i)`

以连续 16 个输入为小块（属于同一个 Q4/64 组），累积 FP32 的 `dotq` 和 `xsum`，每块只应用一次 scale/offset；最后转换为原 Kernel 的计算类型，再使用原 Workgroup 归约。这会改变浮点累加顺序和线程的任务划分。仅适用 Q4、非 batch、输入按 64 对齐且 `blockDim == 64`、相应 Workgroup 分支，其他情况回到原实现。真实误差及 OCR 输出必须单独验证。

两个方案都是减少解包/反量化开销的尝试，不是已经证明减少 DDR 流量的访存优化。

## 2. 可复现方法及计时边界

1. [prepare.py](prepare.py)：固定大小 448 图像及原 Prompt，通过官方 BF16 checkpoint 的第二次前向（首个 greedy Token 550 后）提取 layer 0 的真实一行输入，读取原 MNN Q4/64 权重中对应四个算子的完整打包数据和 FP16 scale/offset。独立 NumPy 解包计算作为 Q4 数值参考。注意输入激活来自 BF16 路径而非 MNN 路径，这是独立算子实验；完整 OCR 实验另外使用真实 MNN 激活。
2. [build.py](build.py)：在独立目录中生成 OpenCL 嵌入源码，用原交叉编译参数仅重编相关三个对象，再链接 Release `libMNN.so`。原对象原命令复链接的 SHA256 必须与基线一致。同步更新 OpenCL 源码 MD5，使新版本不会错误命中旧 Kernel 二进制缓存。原库、原构建树和模型保持不变。
3. [bench.cpp](bench.cpp)、[run_bench.sh](run_bench.sh)：四类真实形状 QKV 1024→6144、Gate/Up 1024→3584、Down 3584→1024。大核 4–7，MNN CPU 或 OpenCL 低精度/低内存模式，GPU 使用 Buffer 和 Record Batch，同一输入；每进程 5 次预热，30 次计时，两轮反序运行，报告 60 样本中位数。Host Wall 从 `onForward` 前到 `readMap` 返回（包括输出等待/读回），不包含输入文件读取、建模、缓存更新。输入 `writeMap` 在计时外。
4. [run_profile.sh](run_profile.sh)：独立 Profiling 版库，OpenCL Event 的 START→END，单算子 5 个测量步。Host 提交时间不冒充 GPU 执行时间；Event 不包含全部请求的调度/传输等待。与未插桩的正式墙钟分开。
5. [live_one.sh](live_one.sh)、[run_full.sh](run_full.sh)：真实 RKNN 图像编码，逐字节确认生成的视觉特征；使用原语言配置、同一已验证 runner、原 Prompt 和 greedy 生成，记录 Token ID、OCR 文本、阶段时间以及进程墙钟。首次 Kernel 缓存筛查不计入预热缓存的性能比较。第二阶段复用各自缓存，基线/Vector 交替顺序，两个开发样本各两轮独立进程。进程墙钟包含 NPU 编码、特征核对、模型启动、语言请求和退出；`request_ms` 与 `decode_ms` 仍为原 MNN runner 的语言端计时，不能与进程墙钟混用。
6. [summarize.py](summarize.py)：从原始文件重算中位数、P95、相对 L2、输出哈希及真实设备 Event；失败运行不计入成功统计。

### 第一次失败与修复

最初的两个候选编译发生 `CL_BUILD_PROGRAM_FAILURE (-11)`，MNN 继续执行后崩溃。通过 [compile_check.cpp](compile_check.cpp) 在板端直接调用 OpenCL 编译器，定位为 `uchar4` 与整数标量混用位运算的类型不匹配，而非权重格式或 NPU 问题。将掩码和移位量显式写为 `(uchar4)15`、`(uchar4)4` 后，两个候选均通过板端编译及真机运行。原失败日志、修复前后的源码和构建清单保留。仅修复版 v2 参与性能统计。

## 3. 测量结果

以下为本轮实际结果和决策，非泛化性能承诺。

数据目录：[2026-12-01 真机归档](../results/board-gpu-decode-kernels-2026-12-01-cDP9ud8W/)，[可复算 summary.json](../results/board-gpu-decode-kernels-2026-12-01-cDP9ud8W/summary.json)。

### 3.1 单算子 Host Wall / ms

| Layer | MNN CPU | 原 MNN GPU | Vector | Group |
| --- | ---: | ---: | ---: | ---: |
| QKV | 0.2376 | 1.3479 | 1.2953 | 1.2849 |
| Gate | 0.2368 | 0.9555 | 0.9450 | 0.9177 |
| Up | 0.1630 | 0.9020 | 0.8740 | 0.9478 |
| Down | 0.2396 | 0.9425 | 0.8353 | 0.8164 |

这些时间包含同步读回，真实整模型内的中间张量一般不需要每个线性层都读回 Host，故不可把此表逐层相加预测整模型时间。CPU 路线使用 MNN CPU 的低精度算法，不能把它的数值和 GPU 的浮点反量化输出视为完全同一算法。

### 3.2 单算子 GPU Event / ms

| Layer | 原 GPU | Vector | Group |
| --- | ---: | ---: | ---: |
| QKV | 0.7032 | 0.6350 | 0.6658 |
| Gate | 0.4362 | 0.3979 | 0.4062 |
| Up | 0.4364 | 0.3909 | 0.4117 |
| Down | 0.3915 | 0.3747 | 0.3732 |

Vector 单算子 Event 中位数下降约 4.3%–10.4%，Group 下降约 4.7%–6.9%。Vector 的 4×2 次输出均与原 GPU 字节一致。Group 对原 GPU 的相对 L2 为 0.0594%、0.0886%、0.1000%、0.0816%；对独立 Q4 浮点参考为 0.0351%、0.0494%、0.0547%、0.0433%，低于原 GPU 对该参考的误差。精度结果仅代表四个真实输入张量，不替代完整 OCR。

原始 Host 计时及浮点输出见归档 `v2/runs/*/timing.csv`、`output.f32`；单算子 Event 见 `runs/profile-*/gpu-events.tsv`，`gpu-host.tsv` 用于核对真实图算子和设备命令关系。

### 3.3 Vector 预热缓存整页 ABBA 实测

| 页面（内容 Token 数） | Decode 基线 / ms | Decode Vector / ms | 变化 | 进程墙钟基线 / s | Vector / s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中文通知（98） | 4216.064 | 4754.207 | +12.8% | 9.118 | 9.908 |
| 中英混合（326） | 13644.271 | 14388.650 | +5.5% | 18.989 | 19.757 |

同一页面两轮、两路的正文、Token ID（含结束 Token）、RKNN 特征均逐字节一致。但 Vector 两张页面的正常推理都变慢，不作为性能优化部署。首次筛查的基线、Vector、Group 分别生成 98 个内容 Token，自然结束，输出一致；筛查耗时不用于上述统计。

### 3.4 完整语言 Decode 的设备 Event 诊断

使用同一份中文通知特征，原版与两个候选均用各自的独立 Profiling 库，追踪 98 步、每版 66,836 个有效 OpenCL Event。按原图算子名将 `gemv_conv_c8_buf` 事件匹配到 QKV、Gate、Up、Down、lm_head 等类别，对每步类别内时间求和，再对步骤取中位数；总项独立计算，因此各类别的中位数不必精确相加等于总中位数。**这些是 Event duration 的和，不是 GPU Host wall 或包含所有同步等待的实际请求延迟。**

| 每步设备 Event 累计时间的中位数 / ms | 原 GPU | Vector | Group |
| --- | ---: | ---: | ---: |
| QKV | 4.373 | 4.720 | 3.825 |
| Gate | 4.137 | 4.329 | 3.785 |
| Up | 3.562 | 3.755 | 3.322 |
| Down | 3.225 | 2.796 | 2.951 |
| lm_head | 7.847 | 9.747 | 6.874 |
| 其他 GEMV | 5.273 | 5.085 | 5.097 |
| 其他 GPU 命令 | 8.748 | 8.685 | 8.621 |
| **所有事件之和** | **37.158** | **39.130** | **34.459** |

Vector 在大词表 lm_head 上多出约 1.90 ms/步，QKV、Gate、Up 也变慢；Down 的收益不足以抵消。Group 所有上述类别总体改善，整模型 Event 累计时间减少约 7.3%，其中 lm_head 减少约 12.4%。这解释了独立小算子加速与实际整模型加速不是同一件事。编译器生成指令、寄存器占用、线程调度、运行时自动调优和真实权重访存的贡献尚未独立隔离；不能直接断言其中一种是唯一原因。原始记录 `runs/full-profile-*/gpu-host.tsv`、`gpu-events.tsv`。三次诊断均输出完全一致的 Token ID 和正文；采样到 SoC 最高温度 42.54 °C，打开 Mali FD 的轮询样本中均以 1 GHz 为主，未固定频率。

Group 的单次中英混合诊断生成 326 Token ，正文、Token 及特征与基线逐字节一致，Decode 13.014 s；但单次数据不足以判定稳定加速，因此追加独立 ABBA 复测。

### 3.5 Group 预热缓存整页 ABBA 复测

与 Vector 的 ABBA 分开执行，使用本轮新测原版对照，不能交叉选用更慢的基线。

| 指标（每组两轮中位数） | 中文通知 原 GPU | 中文通知 Group | 中英混合 原 GPU | 中英混合 Group |
| --- | ---: | ---: | ---: | ---: |
| 内容 Token | 98 | 98 | 326 | 326 |
| Prefill / ms | 2296.903 | 1942.912 | 2012.826 | 2987.747 |
| Decode / ms | 4224.442 | 4005.858 | 13587.268 | 13241.041 |
| Decode / ms per content Token | 43.107 | 40.876 | 41.679 | 40.617 |
| 内容 Token / Decode 秒 | 23.20 | 24.46 | 23.99 | 24.62 |
| Decode 耗时变化 | — | **−5.17%** | — | **−2.55%** |
| 语言请求 / s | 6.649 | 6.088 | 16.037 | 16.718 |
| 进程墙钟 / s | 9.400 | 8.561 | 18.782 | 19.559 |
| 进程墙钟变化 | — | **−8.93%** | — | **+4.14%** |

Decode 两轮原始数据（ms）：中文原版 4171.13 / 4277.76，Group 4071.75 / 3939.96；混合原版 13489.45 / 13685.08，Group 13545.12 / 12936.96。混合第一页次 Group Decode 略慢、第二次较快；第二次 Group Prefill 达 4089.02 ms，显著高于其第一次 1886.47 ms。不能将这一 Prefill 波动直接归因于只改动的单行 GEMV，需后续排查。在两张图的全部 Group ABBA 运行中，正文、Token 序列、视觉特征均与同图原 GPU 完全一致，全部自然结束，峰值 RSS 约 672 MiB；SoC 最高采样温度 43.46 °C，未锁定 GPU 频率。

### 3.6 技术决策

- **Group 保留为候选，Vector 不合入默认推理路径。** 设备 Event 诊断和两页 Decode 中位数支持 Group 有初步优化收益，但混合页两轮有波动、整进程没有普遍提升，只有小样本开发验证，不能宣称稳定端到端加速或 OCR 泛化无损。原 MNN CPU / NPU / GPU 默认路径都不变。
- 11 月 28 日旧测的 MNN CPU 中文页 Decode 约 31.35 ms/内容 Token，低于本轮 Group GPU 的 40.88 ms/内容 Token；不同日期的独立实验无法承担严格同轮 CPU/GPU 性能比，且本轮单算子 CPU 数据还包含与整模型不同的输出读回边界。因此没有证据称 GPU 已超越 CPU。
- 下一步应优先定位大词表 lm_head 和各类 shape 对 Group 的实际收益，按算子类型、输入/输出宽度实施选择性 dispatch，比较候选 workgroup/块大小，在固定相同配置下增加重复次数并用保留样本验证；区分 Prefill 波动、设备执行和 Host 等待。若要证明访存改善，需使用设备可获取的硬件计数器或可校准的带宽实验，不能用理论字节数直接推断实际 DDR 流量。不要重复把独立微算子的速度视为 OCR 性能。

## 4. 复现与归档

在 PC 的 WSL 中，使用原来已构建且 SHA256 一致的 MNN ARM64 Release 源文件和构建目录；以下为参数形式，输出必须是尚不存在的新目录：

```bash
python3 s5/gpu-decode-kernels/build.py MNN_SOURCE ORIGINAL_RELEASE_BUILD NEW_OUTPUT
python3 s5/gpu-decode-kernels/build.py PROFILE_SOURCE PROFILE_BUILD NEW_PROFILE_OUTPUT --profile
python3 s5/gpu-decode-kernels/prepare.py CHECKPOINT FIXED_NOTICE_PNG OCR_PROMPT \
    MNN_GRAPH_JSON MNN_Q4_WEIGHT MNN_PYTHON_SITE NEW_FIXTURES
```

模型、原构建目录及工具链依赖先前的 S5 实验环境；不要求为重算已有数据再次下载大模型。在 PC 项目根目录可直接重算归档的完整结果：

```bash
archive=s5/results/board-gpu-decode-kernels-2026-12-01-cDP9ud8W
(cd "$archive" && sha256sum -c SHA256SUMS --quiet)
python3 s5/gpu-decode-kernels/summarize.py "$archive" --selected vector
```

归档中的 `SHA256SUMS` 校验板上普通文件；PC 单独复制的 `build-evidence/` 和重算的 `summary.json` 不属于板端清单。归档中的完整模型权重仅保留校验值与路径（模型本体沿用现有部署包），真实四层的 Q4 小图权重和激活实际保存。正常候选库位于 `v2/lib/{vector,group}/libMNN.so`，原始失败库位于 `lib/`，不要混用。Profiling 库位于 `profile-lib/`。

核心源码 Diff： [Vector](../results/board-gpu-decode-kernels-2026-12-01-cDP9ud8W/build-evidence/libs-v2/vector/kernel.diff) · [Group](../results/board-gpu-decode-kernels-2026-12-01-cDP9ud8W/build-evidence/libs-v2/group/kernel.diff)；各版对应 `cache-md5.diff`、`manifest.json` 和编译日志在相同构建证据目录。原基线 Release 库 SHA256 `9e1b0e5d97691489e671dcf1f2e9f28d00b815f0815f0538a604357db86e95fa`；原 Q4 权重 SHA256 `603a2025baa1e4c5ae23b88129f398c0fac682a4892ec78d00da960f8b73b8d9`，实验结束时在板端重新核验，均与原始记录相符。
