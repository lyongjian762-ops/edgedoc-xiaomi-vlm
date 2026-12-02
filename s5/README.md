# S5 静态单图的 CPU 与 NPU 适配

S6 已完成自适应区域规划和两项预处理消融。试验、样本范围及运行成本见 [S6 质量前端](../s6/README.md)。

## 2026-12-01 保留集 OCR 质量归因

复核全文发现数学负号、几何术语、复杂票据金额和双栏正文存在真实识别错误。事后格式诊断去除已知 LaTeX 分隔符、表格标签后，CPU 三文档近似 CER 44.92%→34.80%，中文数学页 57.81%→16.85%，但中文双栏仍 76.49%。另以两个标注区域做 high/模拟整页 448 低清的同区域裁剪推理，固定 NPU+CPU 路径四次均自然结束；公式两种输入均正确，中文短段正文均正确（high 脚注格式一字符差异）。说明空间细节并非唯一因素，版面、文字占屏及视觉 token 预算值得优先研究。两处裁剪是人工标注诊断，不是自动整页质量验收。见 [质量诊断](ocr-quality-diagnostic/README.md)。

## 2026-12-01 独立五页保留集 CPU 与优化 GPU 对照

复用预留的 5 张公开 CORD/OmniDocBench holdout 原图（此前未用于 S5 调优），同一个 R17 两槽常驻流水线，板端 GPU-aa-cubic 预处理 + RKNN NPU 视觉 + 相同 MNN Q4/64 模型、Prompt、512 Token 上限。CPU 采用此前验证的 NEON 无拷贝 greedy 采样库，GPU 采用 Stripe16/Stripe8 + WGS32（未使用因正确性失败的 MLP 融合）。同序五页 ABBA 两轮各两后端，全部 20 页完成，限长单列。

五页批次中位数：CPU 66.043 s、GPU 92.178 s，GPU 多 39.57%；累计 Decode 52.913 s 对 76.585 s，实际内容 Token 2019 对 2045，归一化 TPS **38.16 对 26.70（CPU 约 1.43 倍）**。四次各页 RGB/视觉指纹一致但 CPU/GPU 正文不同；CPU 两轮 5/5 页 Token 与正文完全重复，GPU 2/5。三个文档的近似 CER 44.92% 对 46.97%，两票据标注数值出现率均 7/10；难页质量仍待提高，不是正式数据集评分。当前优选仍为 NPU 视觉 + CPU 语言流水线。143 个板端文件校验通过。[完整实验说明](holdout-cpu-gpu/README.md) · [数据](results/board-holdout-cpu-gpu-2026-12-01-I5ckFdWD/summary.json) · [逐页 CSV](results/board-holdout-cpu-gpu-2026-12-01-I5ckFdWD/comparison.csv)。

## 2026-12-01 MLP 图融合与一致性诊断

审查真实模型发现 24 组同输入 Gate/Up Q4 投影，SiLU 与乘法原本已由 MUL_SILU 融合。新候选保留原 INT4 码及 FP16 量化参数，拼接为 1024→7168 投影，并实现直接读取输出两半的原生 OpenCL Extra activation（不需 Slice/Raster）；原图 1143 节点降至 1119。完整中文页设备 Profiling（98 步）确认 MLP 每步真实 GPU 命令 72→48，全图 682→658，目标范围每步 Event 5.280→4.768 ms（−9.7%），全图 31.552→30.541 ms（−3.2%）。

但正式 ABBA 中混合页有一轮发生 Token/正文分叉，**未通过等效性验收，不部署**。额外四轮 12-Token 诊断复现第 9 个 Token 的近似 logits 排名反转，首个 Prefill 输出 logits 已存在 0.675% 的相对 L2 差异，具体发生差异的算子还未定位。真实图另外发现 18 组线性注意力的 QKV/A/B/Z、6 组标准注意力 Q/K/V/QGate 共享输入；仅完成审计，尚未进一步融合。398 个板端文件 SHA256 校验通过，完整合并权重在 PC 独立重建且 SHA 一致。见 [实验原理和正确性诊断](gpu-mlp-fusion/README.md)、[完整数据](results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/summary.json)、[logits 记录](results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/logit-diagnostic-summary.json)、[图审计](results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/graph-audit.json)。

## 2026-12-01 继续优化 GPU Decode：交错访存索引与 Workgroup

在上轮 Group 的原生 MNN Q4 GEMV 上引入 Stripe16/Stripe8，同一量化组内相邻 lane 连续读取原打包权重，保留原模型布局；真实 lm_head（1024→248320）执行 3 实现 × 6 WGS × 2 轮的设备 Event 扫描。选定 Stripe8/WGS32 处理 lm_head，Stripe16 处理已验证的 QKV、Gate/Up、Down 形状，其他形状 Group fallback。正常 Release 库通过整 OCR 复测，独立 Profiling 中完整 Decode 每步 GPU Event 累计中位数 34.29→31.59 ms（−7.88%）。

相比本轮同期上轮 Group 对照，混合长页 Decode 12.790→11.868 秒（−7.21%，27.47 Token/s），中文短页 3.910→3.923 秒（基本持平），两页进程墙钟中位数分别下降 7.91%、4.27%，正文、Token 和现场 NPU 特征完全一致。两页仅为开发样本，未证明 DDR 实际流量下降、CPU 优势已反转或泛化正确性；原部署不变，WGS 缓存覆写仅用于独立实验。803 个板端文件 SHA256 校验通过。见 [原理、实验与复现](gpu-decode-memory/README.md)、[数据摘要](results/board-gpu-decode-memory-2026-12-01-QJU7S4VT/summary.json)。

## 2026-12-01 原生 MNN OpenCL Decode GEMV 优化

在固定 MNN 提交 `d407447ed56c4121a11ccbd266dc184ca1ead0c2` 上独立构建 ARM64 Release 候选库，保持原模型、采样及部署配置不变，优化 Mali-G610 Q4/64 单 Token GEMV 的解包/反量化。真实 QKV、Gate、Up、Down 单算子中，向量解包版（Vector）的 GPU Event 下降约 4.3%–10.4%，但整模型 lm_head Event 上升，导致两张开发页 Decode 耗时分别增加 12.8% 和 5.5%。量化小块融合乘加版（Group）完整模型每步设备 Event 累计时间中位数从 37.16 降至 34.46 ms（−7.3%）。

预热缓存、ABBA 各两轮实测，Group 中文页 Decode 4.224→4.006 秒（−5.17%），混合页 13.587→13.241 秒（−2.55%）；进程墙钟分别 9.400→8.561 秒与 18.782→19.559 秒，混合页有 Prefill 波动，不能宣称普遍端到端加速。两页正文、Token 序列、现场 RKNN 特征均逐字节一致。Group 作为实验候选保留，不切换默认后端。完整记录和代码见 [实验原理与复现](gpu-decode-kernels/README.md)、[真机数据摘要](results/board-gpu-decode-kernels-2026-12-01-cDP9ud8W/summary.json)（923 个板端文件 SHA256 校验通过）。

## 首次上板实测

2026-11-23 实测为鲁班猫 4 V1、RK3588S、Debian 12、内核 `6.1.99-rk3588`，可见内存约 3.81 GiB，系统从 SD 卡启动，RKNPU 驱动为 `0.9.8`。试验使用静态图片。板卡的日期仍为 2026-04-28，运行耗时用单调时钟测量。

| 检查 | 真机实测 |
| --- | --- |
| S1 CPU 原图 | 输入 `1100×790`，输出与 PC 基线逐字节一致，模型自然结束。请求 196.64 秒，包含校验和启动的整个测试约 208.10 秒。采样到的大核最高温度 90.3 °C。[CPU 结果](results/board-2026-11-23-Rx8Pse/cpu-run/result/page-1.md) |
| RKNN 小卷积 | 板端运行库 `2.3.2` 和驱动 `0.9.8` 完成推理。起初传入 NCHW 被板端归一化拒绝，测试程序改传 NHWC 后，128 个输出的最大绝对误差为 `0.0003554`，低于 `0.003` 阈值。[数值结果](results/board-2026-11-23-Rx8Pse/npu-l08-nhwc/summary.json) |
| RKNN 视觉独立测试 | `448×448` 固定 PNG 得到 `196×1024`。两次编码分别为 851.46 和 765.58 毫秒，输出逐字节相同。与 PyTorch 的余弦相似度 `0.9989592`，低于原定 `0.999`，差异来源待查。[数值对照](results/board-2026-11-23-Rx8Pse/vision-run/comparison.json) |
| RKNN → RKLLM 整页识别 | 同一张 `448×448` 固定图经视觉编码和 W8A8 语言模型，完整输出与 PC BF16 参考逐字节相同，五个字段全部命中。整个进程耗时 12.61 秒，包含加载。[NPU 结果](results/board-2026-11-23-Rx8Pse/ocr-run/page-1.md) |

CPU 和 NPU 使用的输入分辨率及计时范围见上表。完整模型版本、时间、内存和温度采样见[真机验证摘要](results/board-2026-11-23-Rx8Pse/summary.json)。

## eMMC 上的 Debian 11 复测

拔出 TF 卡后，实测根文件系统位于 eMMC 的 `/dev/mmcblk0p3`。系统是 Debian 11，内核 `5.10.160`，glibc `2.31`，RKNPU 驱动 `0.9.8`，传输模型前约有 24 GiB 空间。`pwm-fan` 已绑定，初次读取时温度为 37 °C、PWM 为 0。

| 检查 | eMMC 实测 |
| --- | --- |
| S1 CPU 短标签 | `640×256`，22 个输出 Token，自然结束，结果与 PC 逐字节一致。单次请求 37.19 秒。采样最高温度 76.7 °C，风扇 PWM 依次采样到 `100、150、200、255`。[CPU 输出](results/board-emmc-2026-11-23-ZcXVOr/cpu-short/result/page-1.md) |
| RKNN 小卷积 | 运行库 `2.3.2`，128 个输出的最大绝对误差 `0.0003554`，低于 `0.003`。[小卷积结果](results/board-emmc-2026-11-23-ZcXVOr/rknn-small/summary.json) |
| RKNN 视觉独立测试 | `448×448` 固定图，编码 774.94 毫秒。板端特征与 TF 卡 Debian 12 的同一输入逐字节一致。对 PyTorch 的余弦相似度仍是 `0.9989592`，低于 `0.999`。[数值对照](results/board-emmc-2026-11-23-ZcXVOr/vision-run/comparison.json) |
| RKNN → RKLLM 静态单图 | 沿用同一张 `448×448` 固定图和 W8A8 语言权重，完整输出与 PC BF16 参考逐字节一致，五个关键字段均命中。从程序启动到退出用时 13.62 秒，采样最高温度 55.5 °C。[NPU 输出](results/board-emmc-2026-11-23-ZcXVOr/ocr-run/page-1.md) |

WSL 中对应的部署目录为 `~/.cache/edgedoc-xiaomi-vlm/board-xiaomi-npu-448-debian11`。用 Debian 11 GCC 10 和目标用户态库重新编译了 `demo`、`imgenc` 和 `rknn_board_smoke`，沿用原 RKNN、RKLLM 模型文件和运行库。温度数据对应各自的图像和测试流程。[程序兼容性记录](results/board-emmc-2026-11-23-ZcXVOr/debian11-runtime-abi.log) · [eMMC 验证摘要](results/board-emmc-2026-11-23-ZcXVOr/summary.json)

## eMMC 同图 CPU 与 NPU 对照

两条路径使用同一张 `448×448` PNG、同一提示词、4,096 Token 上下文和 512 Token 输出上限。按 NPU、CPU、CPU、NPU 的顺序启动四个独立进程，启动时 SoC 温度均低于 45 °C，沿用系统文件缓存。统一用单调时钟测量从启动前到进程退出的墙钟时间。四份 OCR 正文均与 PC BF16 基准逐字节一致。

| 指标 | CPU，4 线程 | NPU，3 核 |
| --- | ---: | ---: |
| 两次完整进程耗时 | 51.77 / 51.51 秒 | 12.90 / 13.36 秒 |
| 完整进程耗时中位数 | 51.64 秒 | 13.13 秒 |
| 视觉阶段中位数 | 约 37.15 秒 | 0.755 秒 |
| 采样到的最高温度 | 85.9 °C | 61.0 °C |

完整链路的实测耗时比为 **3.93 倍**。CPU 使用 S1 的静态 ARMv8-A 构建，语言模型是 Q4_K_M GGUF，视觉使用 BF16 投影权重。NPU 使用 FP16 视觉 RKNN 与 W8A8 RKLLM。这是两套完整部署方案的速度对照。

CPU 识别请求中位数为 50.09 秒，视觉阶段约占 74%。CPU 的视觉时间来自 `clip_encode` 的复制输入和输出形状日志，NPU 的视觉时间来自示例程序的 `run_imgenc` 计时。CPU 总时长与识别时长之差约 1.55 秒，包含初始化、文件输出与退出。NPU 日志报告加载约 2.42 秒，语言 Prefill 处理 268 个输入 Token 约 2.58 秒，生成 98 个 Token 用时约 6.21 秒，约 15.8 Token/s。视觉时间下降后，生成阶段成为 NPU 路径里最大的已测阶段。[数据与测量边界](results/board-comparison-2026-11-23-ow5SEL/summary.json) · [NPU 运行日志](results/board-comparison-2026-11-23-ow5SEL/npu-a/stdout.log)

## 2026-11-24 模型常驻首轮对照

同一 eMMC 板和同一组 RKNN、RKLLM W8A8 权重。将 OCR 开发组的 5 张原图用 RGB 双三次缩放生成固定的 `448×448` 输入。两种模式用同一个新 C++ 程序，分别每图重启进程和一个进程连续处理。保留组用于后续复测。

| 指标 | 每图启动 | 常驻进程 |
| --- | ---: | ---: |
| 五张累计进程墙钟耗时 | 94.01 秒 | 81.30 秒 |
| 两份模型累计初始化 | 12.44 秒 | 2.49 秒 |
| 五张请求累计（读图到 RKLLM 返回） | 76.18 秒 | 77.89 秒 |

首轮累计少 **12.71 秒（13.5%）**，完整进程墙钟包含初始化、文件输出和退出。两种模式的五份正文逐字节一致，生成数均低于 512。额外的 `A → B → 坏图 → A` 中，三次有效输出和各自独立运行一致，坏图写入错误状态后继续处理。票据开发页的总额、实付和找零三项与标注一致，文档正文 CER 留到后续评测。[实验摘要](results/board-resident-2026-11-24-1YZuKC/summary.json) · [模型常驻源码与复现](npu-resident/README.md)

## eMMC GPU 初步验证

实机识别为四核 Mali-G610，`mali` 驱动和 `/dev/mali0` 可用。OpenCL 成功在 GPU 上执行 1,024 个浮点数的向量加法，最大绝对误差为 0。当前镜像的 Vulkan 加载器创建实例时返回 `-9`，系统未配置 Vulkan ICD。GPU 已具备用于小型 OpenCL 算子实验的条件，整模型适配和性能仍待验证。[GPU 检测结果](results/board-comparison-2026-11-23-ow5SEL/gpu.json) · [检测代码](results/board-comparison-2026-11-23-ow5SEL/gpu_probe.py)

### 2026-11-24 原图缩放与颜色转换

5 张开发组原图在实机上解码后，CPU OpenCV 和 GPU OpenCL 都做双线性缩放和 BGR → RGB，输出 `448×448`。每种 OpenCV 线程配置两轮共 300 对计时。下表为中位数，GPU 墙钟包含上传、提交命令、等待和读回。

| CPU 配置 | CPU 预处理 | GPU 含拷贝 | GPU 核函数 | 预处理加速比 |
| --- | ---: | ---: | ---: | ---: |
| OpenCV 默认 8 线程 | 5.106 ms | 4.434 ms | 0.515 ms | 1.15× |
| OpenCV 1 线程 | 8.108 ms | 4.642 ms | 0.540 ms | 1.75× |

默认配置下，GPU 若计入每种尺寸的坐标表和缓冲设置，中位数为 4.753 ms。CPU 解码中位数为 35.484 ms，两路共用此环节。20 组 CPU 和 GPU 的 PNG 都逐字节一致。将一张票据的两份 PNG 交给板端 NPU，OCR 正文逐字节一致。默认 CPU 配置下 GPU 的收益约 0.67 ms/张，可先作为图像预处理的候选后端。[实测数据](results/board-gpu-preprocess-2026-11-24-6FnYRe/summary.json) · [源码与计时边界](gpu-preprocess/README.md)

### 2026-11-24 第一层视觉 QKV 矩阵乘法

用同一张 `448×448` 固定图捕获第一层视觉 QKV 的输入，用原始模型权重完成 `[784,768] × [768,2304]` 的板端 CPU/GPU 对照。GPU 和 PyTorch 参考之间最大绝对误差 `1.1444e-5`。15 对计时中，四大核 OpenBLAS 中位数 23.17 ms，Mali-G610 核函数 70.78 ms，GPU 含传输与等待 72.70 ms。计时和内存采样覆盖这个独立算子。[源码与复跑](gpu-matmul/README.md) · [实测数据](results/board-mali-matmul-2026-11-24-4vs7mI/summary.json)

同数据补测四条路径各 30 次。含输入和读回的中位数，Mali 手写 16 项为 72.66 ms，32 项为 91.70 ms，CLBlast FP32 为 46.57 ms，RKNPU 独立 MatMul 单核为 12.89 ms。与 16 项核配对的四大核 OpenBLAS 为 23.30 ms。两轮输出均通过参考校验。[对照记录](results/board-qkv-backends-2026-11-24-l0E4mu/summary.json) · [计时边界和复跑](gpu-matmul/README.md)

## NPU 视觉与 MNN 语言接力

固定单图的 NPU 视觉特征先在 PC 接入 llama.cpp，正文与原 CPU 视觉路线一致。随后在 eMMC 板用新生成的特征接入 MNN 3.6.1。两轮整页耗时中位数为 RKNN → RKLLM 13.10 秒，RKNN → MNN 四大核 CPU 7.51 秒，RKNN → MNN Mali OpenCL 有缓存 9.43 秒。六次板端正文均与 PC 基线逐字节一致。[代码与复跑](mnn-hybrid/README.md) · [真机数据](results/board-npu-mnn-2026-11-24-eAgvzp/summary.json)

用第一层语言四比特投影比较 1、8、32、128、268 行。Mali 每行的合并中位数从 976.4 µs 降到 65.2 µs，四大核 CPU 在这些形状的总耗时都更短。单行使用更重的 OpenCL 调优没有观察到稳定提速。[算子对照与复跑](mnn-linear/README.md) · [原始数据](results/board-mnn-linear-2026-11-24-CQVuiW/summary.json)

## 2026-11-26 散热改进复测

安装新散热后，复跑相同固定图片的四条路径。纯 CPU 全部热区最高采样温度从 85.9°C 降到 58.2°C。连续三页耗时 50.806、50.716、50.806 秒，视觉阶段大核频率组均采样为 2.304 GHz，热冷却设备状态均采样为 0。两轮 Mali 同图进程中位数从 9.43 降到 8.95 秒，另一次核验为 9.32 秒，暂未得到稳定的大幅延迟收益。全部十二次 OCR 正文与原参考一致。[前后对照、代码和持续负载数据](cooling/README.md) · [汇总](results/board-cooling-2026-11-26-Vn8Rr81e/summary.json)

## 2026-11-26 MNN CPU Decode 算子剖析

沿用固定 NPU 图像特征和 MNN 四大核语言路径。普通两轮每 Token Decode 中位数 27.43 ms，两轮剖析合并约 31.03 ms，每次前向均记录 557 条命名算子。1×1 Convolution 形式的语言线性投影累计 25.78 ms/Token，约占剖析 Decode 的 83.1%。最大单个 `lm_head` 为 `[1,1024] × [1024,248320]`，四比特权重和量化参数序列化约 136.4 MiB，平均 7.89 ms/Token。四份 OCR 正文逐字节一致。源码与计时范围、剖析开关和复跑命令见 [Decode 实验](decode-profile/README.md)，逐算子记录见 [数据汇总](results/board-decode-profile-2026-11-26-xXFBJ3io/summary.json)。

进一步独立测真实 `lm_head` 的一行输入。四大核 CPU 中位数 6.99 ms，Mali 10.53 ms。另两轮 Mali 显式等待中，队列完成等待的合并中位数约 11.66 ms，之后的主机结果访问约 2.33 ms。六轮的输出均通过四比特参考校验。[单层复跑、计时与数据](lm-head/README.md) · [汇总](results/board-lm-head-2026-11-26-Ue2nidO0/summary.json)

补测 `lm_head` 一、二、四、八行输入及独立的 128 MiB 顺序读取。八行的总耗时中位数为 CPU 18.53 ms、Mali 38.70 ms。有效顺序读取带宽为 CPU 26.71 GB/s、Mali 设备端 21.05 GB/s，真实权重访存量和算子饱和程度尚待测。所有批量结果均通过逐行 Q4 参考校验。[批量与带宽实验](batch-bandwidth/README.md) · [汇总](results/board-batch-bandwidth-2026-11-26-HejYdFnl/summary.json)

自定义四比特 `lm_head` OpenCL 核函数将反量化和乘加融合，验证了 64 输出通道的权重重排。FP32、64 工作项的完整耗时中位数从自定义原排列 10.55 ms 降至 8.65 ms，相对同轮 MNN OpenCL 的 10.40 ms 降低 16.9%，核函数 7.67 ms。MNN CPU 本轮 6.54 ms。18 轮独立算子核验通过。[源码、原理和实验结果](lm-head-opencl/README.md) · [统计](results/board-q4-gemv-2026-11-26-fXwmLVXJ/summary.json)

进一步把自定义 `lm_head` 接入真实 OCR Token 循环，保留 RKNN 视觉与 MNN OpenCL 主干，并试验 greedy 分组最大值（回读字节降低 96.875%）。三种开发样本共 18 次整页运行自然结束。混排页两轮墙钟中位数由 20.24 s 降至 18.86 s（完整 logits）或 18.83 s（分组最大值），但校正后的 Decode 分别为 13.83、13.81、13.76 s，未证明 Decode 明显加速。通知单和票据输出一致；混排页原 MNN 两版测试程序的输出不同，原因待查，不能声称整组 OCR 质量完全等价。[接入流程、源代码与实测分析](lm-head-opencl/integration.md) · [统计与验证](results/board-head-integration-2026-11-26-ss30kNw3/summary.json)

## 2026-11-28 Mali GPU Decode 设备端剖析

在独立的 MNN 3.6.1 构建中开启 OpenCL Event 并按模型算子名关联设备时间戳；原有部署库不变。同一个 ARM64 runner 用原 CPU、原 Mali、剖析库不记录和完整记录各两轮，固定页 98 Token（含结束符 99 个采样 ID）全部完全一致，混排页三次 326 Token 亦一致。固定页原库 CPU / GPU Decode 中位数 3.072 / 4.163 秒；剖析库完整记录为 4.448 秒。两轮固定页 GPU 每 Token 已记录核函数时间 38.84 ms，193 个量化线性投影累计 29.82 ms（76.8%），实际 kernel 入口均为 `gemv_conv_c8_buf`。其中 MLP 10.84 ms、Attention 投影 10.70 ms、lm_head 8.28 ms；LinearAttention 另占 4.94 ms。三轮共 356,004 条有效事件全部关联到模型命令，零无效时间戳。此次未改变算法，下一步复现并优化 QKV 和 MLP 的实际矩阵形状。[源码、程序框图、完整实测和复现](gpu-decode-profile/README.md) · [统计数据](results/board-gpu-decode-profile-2026-11-28-dgiPX9VZ/summary.json)

## 2026-11-30 Q4 量化块和 Q3 兼容性

同一检查点导出 Q4/128，193 个投影的量化参数减半，语言权重文件 423.36→399.87 MB（−5.55%）。固定通知单 CPU 三轮 Decode 中位数 29.35→26.20 ms/Token（−10.7%），进程峰值 RSS 862.3→760.0 MiB；GPU 两轮 43.39→48.21 ms/Token（+11.1%），RSS 671.8→621.0 MiB。16 次语言主测均正常结束，通知单与票据两份模型输出一致，混排页近似 CER 6.11%→9.23%，因此保留 Q4/64 为默认。另在真实 1024→3584 上投影验证 Q3/64，两轮虽正常执行 Mali kernel，却与独立 Q3 参考相对 L2 约 128%，未通过数值校验；不进行全模型 Q3 部署。[源码、量化原理和实测](quantization/README.md) · [汇总](results/board-quantization-2026-11-30-FgIWZjFH/summary.json)

## 2026-11-30 原图端侧常驻异构流水线

新建单进程 ARM64 C++ 程序：A55 前端线程读取板端 PNG/JPEG 原图、Mali OpenCL 双线性缩放与转 RGB、RKNN NPU 视觉；A76 后端线程常驻 MNN CPU Q4/64，进程内两个预分配特征 slot 实现有界流水线。不再写中间 PNG 或 `img_vec.bin`。三页每页独立进程合计 28.990 s、串行常驻两轮中位数 25.391 s、流水线两轮中位数 21.300 s（相对常驻 −16.1%，初始化后吞吐 +20.3%），每组两轮存在波动；后一页视觉阶段与上一页语言阶段实测重叠 0.85–0.91 s。模式间三页 Token 与正文一致，A→B→坏图→A 通过。混排原图双线性近似 CER 17.50%，旧固定缩放图在同一 CPU 后端为 6.38%，需继续改进板端缩放策略，不能称质量已全面验收。原模型和运行库不变，暂不接摄像头。[架构、代码与复现](hetero-pipeline/README.md) · [统计](results/board-hetero-pipeline-2026-11-30-lnGD9Lc6/summary.json)

## 2026-11-30 板端 GPU 抗混叠预处理优化

混排原图在同一模型下比较 6 种缩放方案，选出抗混叠双三次。Mali OpenCL 两次可分离定点缩放，在 6 张图、两种抗混叠算法上与 CPU 参考和 PC Pillow 10.4.0 RGB 逐字节一致。抗混叠双三次在开发集四张全文文档的归一化近似 CER 合计由 777/2576（30.16%）降至 178/2576（6.91%），票据 3/3 金额仍命中；混排由 17.50%→6.38%。同算法单线程 A55 CPU 参考实现与 GPU 的重复计时对照，含 GPU 上传/读回的同尺寸处理约快 5.08–8.93 倍。GPU 高质量模式的三页常驻串行、流水线 ABBA 两轮中位数分别 24.237 s、21.532 s（−11.16%，初始化后吞吐 +12.94%），内容一致。无摄像头、无跨框架零拷贝、没有改变模型权重；保留集还未验收。[实验讲解与源码](hetero-pipeline/resampling.md) · [真机归档和统计](results/board-resample-quality-2026-11-30-9XVNP3w6/summary.json)。

## 2026-12-01 ARM CPU Decode 内核与访存优化

同一 MNN 3.6.1 原库重链接逐字节一致，在隔离库实测分派确认 Q4/FP16 路径的 ARMv8.2 SDOT 单行内核。分别验证有界权重软件预取和量化组间 NEON 寄存器累加；真实单层 logits 与原库逐字节一致，但预取未稳定提高 head 性能，小投影退化；寄存器版三页 Decode 中位数 12.267→12.330 s（+0.51%），保留负结果。另对 `Sampler::sample()` pure greedy 路径避免全词表复制，NEON 直接 argmax（严格同分取先、NaN/尾部检查），独立真实 logits 扫描 271.25→91.44 µs，完整三页的原生 `sample_ms` 145.25→43.17 ms（−70.28%），Token 与正文与11月30日验证结果完全一致。两轮整页墙钟 22.357→21.154 s 为观察值，因采样与 Decode 口径分离、存在运行波动，不能将全部5.38%差异归因于采样。未改原部署库、模型或系统；候选待更大范围回归。 [完整源码讲解、负结果与复现](cpu-decode-prefetch/README.md) · [真机统计](results/board-cpu-q4-prefetch-2026-12-01-XsO9wIU4/summary.json)

## PC 归档与离板复盘

同图对照目录保留了固定图片、原提示词、参考输出、四次运行的原始日志及温度采样。另存了 S1 和瑞芯微示例的关键入口源码快照。完整依赖源码仍在 `output/xiaomi_ocr_setup`，llama.cpp 固定到 `8642541b255bfb5dc39cd351a178be09013a55d6`，rknn-llm 固定到 `f7390530443bf84f0394255a449d7cbe81e69d1c`。[固定图片](results/board-comparison-2026-11-23-ow5SEL/input/vision-input.png) · [C++ CPU 入口](results/board-comparison-2026-11-23-ow5SEL/code/edgedoc/edgedoc_cli.cpp) · C++ NPU 入口（本地档案 `results/board-comparison-2026-11-23-ow5SEL/code/rockchip/main.cpp`） · [同图对照脚本](results/board-comparison-2026-11-23-ow5SEL/compare.py) · 归档校验清单（本地档案 `results/board-comparison-2026-11-23-ow5SEL/SHA256SUMS`）

在 WSL x86_64 用归档中的同图和提示词重新执行 S1，输入像素为 `448×448×3`，得到 `196×1024` 图像特征。生成 98 个内容 Token 后自然结束，正文与 PC 参考逐字节一致。用扩展名为 PNG 的文本文件测试读图分支，进程退出码为 1，日志报 `cannot decode a still image`，没有写出该页 Markdown。[离板复跑摘要](results/board-comparison-2026-11-23-ow5SEL/pc-replay/summary.json) · [正常页 JSON](results/board-comparison-2026-11-23-ow5SEL/pc-replay/ok/page-1.json) · [坏图日志](results/board-comparison-2026-11-23-ow5SEL/pc-replay/bad-image.stderr.log)

eMMC 实测所用的 RKNN、RKLLM 模型、ARM64 程序和运行库已复制到 Windows 工作区 `output/xiaomi_ocr_setup/deploy-artifacts/emmc-debian11-448`，整套文件在 PC 上通过原始 SHA-256 清单校验。CPU 两份 GGUF 位于 `output/xiaomi_ocr_setup/models`。eMMC 部署包校验清单（本地档案 `../../output/xiaomi_ocr_setup/deploy-artifacts/emmc-debian11-448/SHA256SUMS`）

## ARM64 单图 CPU 基线

板端 CPU 首次验证使用 S1 的 `zh-notice.png`、原提示词及同一对 Q4_K_M/BF16 权重。电脑已交叉构建 `edgedoc_cli`，确认它是 AArch64 静态 ELF，使用 `armv8-a` CPU 目标。构建产物在 WSL 的 `~/.cache/edgedoc-xiaomi-vlm/s5-arm64-static/edgedoc_cli`，SHA-256 为 `b7297a65e45fb23caa6fda34afd591fb9ab6f401204fa763256a3dd43dfcdfff`。真机运行时对照 [S1 中文页输出](../s1/results/pc-cpu-acceptance/sequence/page-1.md)，并记录模型能否自然结束、请求耗时和温度。

ARM64 单图测试包（本地档案 `results/edgedoc-s5-arm64-smoke.tar.gz`） 包含可执行文件、图片、提示词、预期输出和两份权重的校验清单。另带用于验证 NPU 通路的卷积模型、主机 CPU 参考输出和 `rknn_board_smoke`，该程序会报告实际库版本和驱动版本。附带的 `librknnrt.so` 为瑞芯微 `2.3.2`，可由单个测试进程加载。解包后从 `edgedoc-s5` 目录运行 CPU 验证。

```bash
sha256sum -c SHA256SUMS
sh board_cpu_smoke.sh /path/to/models ./cpu-result
```

`/path/to/models` 指向板上两份 GGUF 所在目录。脚本先校验权重，再识别单页并与随包的 PC 原始输出逐字节比较。本轮使用板上已有的 `~/ai/xiaomi-ocr-0/models`。

在 PC 上用 QEMU 模拟 Cortex-A76，ARM64 程序识别了 `640×256` 的设备铭牌，输出与 x86 版逐字节相同。原始 `1100×790` 中文页在 QEMU 进入视觉编码后达到 720 秒运行时限，整页结果和耗时待板上实测。[ARM64 短标签输出](results/pc-arm64-short-label/arm/page-1.md) · 整页模拟日志（本地档案 `results/pc-arm64-emulated/stderr.log`）

## RKNN 最小通路

板端运行库核对完成后，从已解包的 `edgedoc-s5` 目录执行小卷积，输入由程序按固定规则生成。将 128 个输出值与 `expected_l08.json` 比较，并保留运行库和驱动版本日志。

```bash
LD_LIBRARY_PATH=./lib ./rknn_board_smoke ./conv_bn_rk3588.rknn > l08-output.json 2> l08-runtime.log
```

在 WSL Ubuntu 的独立 Python 环境中，用 RKNN-Toolkit2 `2.3.2` 把已有的 L08 卷积测试模型编译为目标平台 `rk3588`。构建时关闭量化。使用相同的 `[1, 1, 8, 8]` float32 输入，RKNN PC 模拟器与 ONNX Runtime 的输出形状均为 `[1, 2, 8, 8]`，最大绝对误差约 `0.000179`，低于这次测试选用的 `0.003` 阈值。[结果与文件校验值](results/pc-rknn-smoke/summary.json)

```bash
cd /mnt/d/learn_linux/edgedoc-xiaomi-vlm
rknn_python="$HOME/.cache/edgedoc-xiaomi-vlm/s5-rknn-2.3.2/bin/python"
"$rknn_python" s5/rknn_smoke.py \
  --onnx ../edgedoc-cam/experiments/l08_onnx_audit/results/recorded/conv_bn_original.onnx \
  --output-dir "s5/results/pc-rknn-$(date +%Y%m%d-%H%M%S)"
```

已验证环境使用 Python 3.12、CPU 版 PyTorch `2.4.0+cpu`、NumPy `1.26.4`、ONNX `1.17.0`、ONNX Runtime `1.20.1` 和 setuptools `80.9.0`。这个版本的 RKNN 工具仍依赖 `pkg_resources`，用已验证的 setuptools 兼容版本可以初始化 API。

## Xiaomi-OCR-0 的 PC 实验结果

官方 checkpoint 固定到 `bbd8cf8d21f256b3644b44cb860f3a7cecb93c30`。已下载 `1,746,937,856` 字节的 `model.safetensors`，SHA-256 与仓库记录一致。PC 使用瑞芯微的 Qwen3.5 视觉适配代码和 RKLLM `1.3.1`。[小米模型仓库](https://huggingface.co/SeerRay-Lab/Xiaomi-OCR-0/tree/bbd8cf8d21f256b3644b44cb860f3a7cecb93c30) · [瑞芯微多模态示例](https://github.com/airockchip/rknn-llm/blob/f7390530443bf84f0394255a449d7cbe81e69d1c/examples/multimodal_model_demo/README.md)

| 环节 | PC 实测 |
| --- | --- |
| PyTorch → ONNX | 固定 `448×448` RGB 图像，网格 `[1, 28, 28]`，输出 `196×1024`。适配层之后与 PyTorch 的最大绝对误差约 `0.0000947`。[导出结果](results/pc-xiaomi-vision-onnx.json) |
| ONNX → 视觉 RKNN | `rk3588` 目标，关闭权重量化。真机示例的输入格式为 `uint8` NHWC，已在编译配置中设定 RGB 归一化。PC 模拟器输出 `196×1024`，与 PyTorch 的余弦相似度 `0.9999897895`，均方根误差约 `0.000574`。[模拟器结果](results/pc-xiaomi-vision-rknn-u8.json) |
| 小米原始权重 → 语言 RKLLM | `rk3588`、W8A8、4,096 Token 上下文。用三种 S0 页面实际捕获的语言输入校准，每个样本的输入嵌入为 `[1, 268, 1024]`，位置为 `[3, 1, 268]`。成功导出 `1,300,331,444` 字节的语言模型。[校准输入](results/pc-xiaomi-calibration.json) · [转换结果](results/pc-xiaomi-rkllm.json) |
| 固定 PNG 的 CPU 文本对照 | 官方 BF16 和 S1 的 GGUF 跑同一张 `448×448` PNG、同一份 OCR 提示词，输出逐字节相同，中文通知的五个关键字段全部命中。[固定图输入的参考文本](results/pc-xiaomi-reference-448/page-1.md) · [字段验证](results/pc-xiaomi-reference-448/summary.json) |

图像先由 RKNN 转成 196 个向量，每个向量有 1024 个数。瑞芯微 C++ 示例把这些向量、图像尺寸和 OCR 提示词一起交给 RKLLM，由 RKLLM 生成字符。PC 数值模拟只覆盖视觉侧。`448×448` 是这次选用的固定试验尺寸，CPU 首轮基线使用整页原始分辨率。

PC 复现使用这次已经准备好的 WSL 环境。从项目目录运行，结果写入新的 WSL 缓存子目录。

```bash
cache="$HOME/.cache/edgedoc-xiaomi-vlm"
model="$cache/xiaomi-ocr-0-bbd8cf8"
vision_python="$cache/s5-xiaomi-export/bin/python"
run=$(mktemp -d "$cache/xiaomi-repro.XXXXXXXX")
vendor=../output/xiaomi_ocr_setup/rknn-llm/examples/multimodal_model_demo

"$vision_python" s5/xiaomi_vision_pc.py --model-dir "$model" \
  --vendor-export "$vendor/export/export_vision.py" --image s0/samples/zh-notice.png \
  --output-dir "$run/vision"
"$cache/s5-rknn-2.3.2/bin/python" s5/rknn_xiaomi_vision.py \
  --vision-dir "$run/vision" --runtime-input uint8 --output-dir "$run/rknn"
"$vision_python" s5/xiaomi_calibration_pc.py --model-dir "$model" \
  --prompt-file s1/ocr_prompt.txt --output-dir "$run/calibration" \
  --image s0/samples/zh-notice.png --image s0/samples/en-service.png \
  --image s0/samples/mixed-inventory.png
PYTHONPATH="$cache/s5-rkllm-site:$cache/s5-rkllm-deps" \
  "$vision_python" s5/rkllm_xiaomi_pc.py --model-dir "$model" \
  --dataset "$run/calibration/dataset.json" --output-dir "$run/rkllm"
```

## 固定单图的 NPU 测试目录

已备好的 WSL 目录为 `~/.cache/edgedoc-xiaomi-vlm/board-xiaomi-npu-448`，包含两份模型、示例程序 `demo` 和 `imgenc`、随进程加载的运行库、固定图、文本及视觉参考值。[文件清单与校验值](results/pc-xiaomi-npu-ready.json)

两份瑞芯微程序按 Debian 12 ARM64 工具链交叉构建，并在实际板卡上执行。复现时先执行随 CPU 包提供的小卷积测试，确认运行库和驱动可以执行 RKNN，再用固定图分别检查视觉数值和 OCR 文本。

将目录传到板上后，从目录内运行以下命令。`imgenc` 会生成 `img_vec.bin`，运行前使用新目录以区分实验产物。如果视觉日志报告失败，保留日志并结束该次检查。

```bash
sha256sum -c SHA256SUMS
chmod u+x demo imgenc
mkdir vision-result
(cd vision-result && LD_LIBRARY_PATH=../lib ../imgenc ../xiaomi_vision_rk3588.rknn ../vision-input.png 3) > vision-result/vision.log 2>&1
sh run_xiaomi_npu_once.sh > npu-ocr.log 2>&1
```

把 `vision-result/img_vec.bin` 传回 PC 后，在 WSL 项目目录比较输出形状和数值。OCR 字段从 `npu-ocr.log` 提取，与 `expected.md` 对照。日志里同时包含程序提示、模型耗时和生成文本。

```bash
cache="$HOME/.cache/edgedoc-xiaomi-vlm"
"$cache/s5-rknn-2.3.2/bin/python" s5/compare_vision_output.py \
  /path/to/img_vec.bin "$cache/board-xiaomi-npu-448/reference.npy"
```
