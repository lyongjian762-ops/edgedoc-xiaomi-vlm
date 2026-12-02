# S5：独立 5 页保留集的 CPU 与优化 GPU 对照

2026-12-01，鲁班猫 4 / RK3588S / Debian 11 eMMC。目标不是重新调参，而是在固定后端后，用此前预留且未参与开发调优的 5 张公开 OCR 图片比较当前有依据的最佳 CPU 与 GPU 路线。使用的是已下载的 [OCR mini holdout](../../data/ocr-eval-mini/README.md)，避免重复下载相同来源；新实验输入全部保持原始 JPEG 字节。

## 数据集

| ID | 来源/类型 | 原始分辨率 |
| --- | --- | ---: |
| cord-024-holdout | CORD v2 / 印尼语票据 | 576×864 |
| omni-en-single-holdout | OmniDocBench v1.5 / 英文单栏 | 1654×2339 |
| omni-zh-single-holdout | OmniDocBench v1.5 / 中文单栏 | 1654×2339 |
| cord-070-holdout | CORD v2 / 印尼语票据 | 1108×1478 |
| omni-zh-double-holdout | OmniDocBench v1.5 / 中文双栏 | 1654×2339 |

顺序固定，不根据 OCR 结果筛除样本。原数据卡版本、图片哈希、标注与字段参考收录在本轮 manifest。输入仍按原 R17 **板端 GPU 抗混叠双三次**处理成 448×448，使用三核 RKNN NPU 得到 196×1024 视觉特征。原图不在 PC 缩放。研发过程中曾使用 dev 组，这 5 页是另一个用途独立的保留组；小样本不代表数据集完整泛化。

## 对照配置

| 项 | CPU | GPU |
| --- | --- | --- |
| 语言模型 | 相同 MNN Q4/64、FP16 scale/offset | 相同 |
| Vision | 相同 RKNN、NPU 三核 | 相同 |
| 前端 | GPU-aa-cubic，CPU 0–3 | 相同 |
| 语言后端 | Cortex-A76 4–7，MNN CPU + NEON 无拷贝 greedy sampler | Mali-G610，MNN OpenCL Stripe16/Stripe8 + WGS32 |
| CPU/GPU 新库 | `cbda4def1540745310ba2393e8890b7ddd4e9743130cd810539b24fa411fa993` | `60c987af6064e29d366e01d27b4ad00c5b433c5d35b1443d933d12bef7b32e40` |
| Prompt / 采样 | 同原 request、greedy、268 输入 Token，最多 512 内容 Token | 相同 |
| 常驻 / pipeline | 两 slot，复用权重与缓冲，无跨页 KV/prompt history | 相同 |

CPU 取 [此前有局部实际收益且通过开发验证的 sampler 库](../cpu-decode-prefetch/README.md)，GPU 取 [此前完整 OCR 验证通过的访存/线程方案](../gpu-decode-memory/README.md)，明确**不使用存在混合页 Token 分叉的 MLP 融合库**。这是最佳已验证路线比较，CPU/GPU sampler 实现和计算精度路径存在差异，不能当作仅切换硬件的纯微架构对照。GPU 语言与前端 GPU resize 在真实流水线中可能资源竞争；这是实际系统的一部分。

[prepare.py](prepare.py) 校验并复制 5 张原图，生成 R17 的隔离版 runner，仅开放已有 OpenCL 后端和新增 init backend 字段，保持状态 reset、预处理、数据传输与计时原逻辑不变。[run_suite.sh](run_suite.sh) 使用 pilot（CPU 抗混叠预处理，A→A 的同图重复）验证非前端 Mali FD、CPU/GPU 原输出、reset 与 GPU WGS32 cache。正式测试同一个 runner，CPU→GPU→GPU→CPU 两轮反序，每轮同 5 页，采用各独立进程的模型常驻两 slot pipeline；GPU 每次复制 pilot 的已热 cache，CPU 不加载此 cache。未调频/温控、不修改系统、原库与默认部署不变。长度限制正常保留 status=limit，不能等同自然 EOG。

## 指标口径

- 语言 `prefill_ms`、`decode_ms`、`sample_ms` 沿用 R17/MNN 原阶段数据；`language_ms` 为单页整体语言请求，`decode_tps` = 内容 Token 数 / Decode 秒。CPU/GPU 生成数可能不同，报告实际 token 数及单位 token 时间，不能把不同正文的耗时视为严格等计算量。
- `app_wall_ms`、`process_wall_ms`、`active_span_ms` 单独统计；进程墙钟含模型加载、原图解码、板端预处理、RKNN、语言模型及退出，流水线内阶段彼此重叠，不直接求和当作端到端耗时。
- 同页四次 RGB、视觉特征指纹、正文 SHA、Token SHA 逐一比较，检查跨页状态。
- 三个 OmniDocBench 页采用既有规范化 CER（NFKC、去标题 Markdown 标记和空白），衡量整份预测相对于预留标题/正文参考的近似字符编辑错误率；不当作正式 OmniDocBench 评分，512 Token 截断影响完整性。两张 CORD 票据以原标注数值在输出中出现情况为辅助检查（数值分隔符规范化），非精确业务字段提取或正式 CORD F1。
- 两轮分别保留、报告中位数；短样本、自然 DVFS，不能给置信区间或归因到单一算子。运行中以约 100 ms 采样内存、温度、Mali 活动；两路 GPU 预处理均打开 Mali，因此正式运行不能仅使用 FD 证明语言后端，另有 CPU-preprocess pilot。

## 实验结果

### 1. 校验与运行完整性

- pilot 使用已知通知页 A→A，CPU、GPU 共四次输出的正文、Token ID、RGB/视觉指纹均相同。前端用 CPU-aa-cubic 时 CPU 未打开 Mali、GPU 打开 Mali，验证语言后端实际启用；pilot 不计入 holdout 统计。
- 正式 ABBA 四个进程均完成 5 页，无超时、无崩溃、无无效图片，退出码均为 2（有页面达到 512 Token 上限）。所有 20 个页面结果均保留，限长单列。
- 对每张 holdout，四次 RGB 和 RKNN 特征指纹均一致；不把 FNV64 指纹验证描述为保存并逐字节比较原始特征文件。两路 CPU/GPU 使用的 MNN 库由隔离 `LD_LIBRARY_PATH`、ldd 和 SHA 记录验证；三份（pilot+两轮）GPU 写回 cache 均保留同一测试 head WGS32 优先项。

### 2. 五页累计性能（两轮中位数）

| 指标 | 最优已验证 CPU | 优化 GPU | GPU 相对 CPU |
| --- | ---: | ---: | ---: |
| 完整进程墙钟（s） | **66.043** | **92.178** | **+39.57%** |
| 初始化后处理跨度（s） | 63.938 | 90.024 | +40.80% |
| 内容 Token（两轮中位数） | 2019 | 2045 | +1.29% |
| 累计 Decode（s） | 52.913 | 76.585 | +44.74% |
| **Decode ms/内容 Token** | **26.208** | **37.450** | **+42.90%** |
| **Decode TPS** | **38.157** | **26.703** | **−30.02%** |
| 累计 Prefill（s） | 9.827 | 10.114 | +2.93% |
| 累计 Sampling（s） | 0.189 | 2.333 | +2.145 s |
| 累计语言请求（s） | 62.946 | 89.065 | +41.49% |
| 语言模型初始化（s） | 1.017 | 1.111 | +9.24% |
| 完整进程吞吐（页/min） | 4.543 | 3.255 | −28.35% |
| 峰值进程 RSS（MiB） | 949.86 | 1038.19 | +9.30% |
| SoC 最高采样温度的两轮中位数（°C） | 61.923 | 49.461 | 不以比例解释温度 |

CPU 的生成吞吐约为 GPU 的 **1.43 倍**。完整处理五页耗时是 GPU 的约 71.65%（CPU 相对 GPU 少约 26.14 秒、28.35%）；GPU 相对 CPU 多耗时 39.57%。两路输出 token 数有差异，因此用户最关心的单 Token 生成速度以归一化 ms/token 及 TPS 为主要指标，而非直接以累计 Decode 相除。

原始轮次（所有数据，非选择最好轮次）：

| 路线/轮次 | 进程 / s | Decode / s | 内容 Token | TPS | 自然结束 | 限长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU A | 66.359 | 53.057 | 2019 | 38.05 | 4/5 | 1/5 |
| GPU A | 92.107 | 76.804 | 2049 | 26.68 | 4/5 | 1/5 |
| GPU B | 92.248 | 76.365 | 2041 | 26.73 | 3/5 | 2/5 |
| CPU B | 65.726 | 52.770 | 2019 | 38.26 | 4/5 | 1/5 |

GPU 两次总进程时间相差约 0.14 s、CPU 约 0.63 s。CPU 两轮最高采样温度 61.0/62.846 °C，GPU 51.769/47.153 °C；未锁频，不根据温度推断未测的热降频。两路使用相同实际 pipeline；GPU 的 resize 与语言可以共用 GPU，但本轮没有对该竞争单独实验。关闭 GPU 前端的 pilot 同样存在 CPU/GPU Decode 差距，因此不能把全部差距归咎于前端 GPU 竞争。

### 3. 逐页 Decode

| 样本 | CPU 内容 Token A/B | GPU 内容 Token A/B | CPU TPS | GPU TPS | 两路正文完全一致 |
| --- | ---: | ---: | ---: | ---: | --- |
| cord-024 | 182/182 | 197/197 | 38.15 | 26.86 | 否 |
| omni-en-single | 425/425 | 423/414 | 38.37 | 26.66 | 否 |
| omni-zh-single | 405/405 | 406/406 | 37.27 | 26.79 | 否 |
| cord-070 | 512/512 | 512/512 | 38.40 | 26.67 | 否（均到长限） |
| omni-zh-double | 495/495 | 511/512 | 38.51 | 26.65 | 否（GPU B 限长） |

本轮 CPU 每张图生成速度都领先（约37–39 TPS 对 26.6–27 TPS），并非单个测试图片偏差造成。

### 4. 识别质量与稳定性

CPU 与 GPU 的数学计算路径不是位级相同：CPU 用 Q4 权重解包、动态量化和 ARM SDOT 路线，GPU 用 Q4 反量化/浮点累加。两路输入指纹一致，但五页文本、Token 都不是逐字节相同；CPU 两轮 **5/5** 同页正文+Token 命中完全相同，GPU 为 **2/5**（cord-024、中文单栏），英文单栏、复杂票据和中文双栏有重复差异。

| 文档页 | CPU 两轮近似 CER | GPU A / B 近似 CER |
| --- | ---: | ---: |
| 英文单栏 | 17.39% / 17.39% | 17.46% / 22.85% |
| 中文单栏 | 57.81% / 57.81% | 57.29% / 57.29% |
| 中文双栏 | 89.01% / 89.01% | 91.27% / 90.99% |
| 三文档按参考字符加权（两轮中位数） | **44.92%** | **46.97%** |

这里只是与当前参考范围对齐的近似 CER（共 2411 个规范化参考字符），非官方 OmniDocBench score。固定 448×448 缩放可能损失小字/分栏信息，参考范围和预测 Markdown 形式不完全相同，生成限长也影响分数；现有结果显示难页的绝对 OCR 质量仍有很大提升空间，不能用速度对照宣布识别已经合格。

两张票据标注数值出现率，两路每轮均为 **7/10**（cord-024 3/3、cord-070 4/7）。cord-070 未匹配小计、服务费、总额，且所有四轮均达到 512 Token 上限。数值出现仅为粗粒度指标，并不验证语义字段映射。

### 5. 工程判断

在当前真实异构流水线中，**CPU 仍是更好的 LLM 语言后端**。累计 Decode 差约 23.67 s，Prefill 只差约 0.29 s，Sampling 差约 2.14 s。因此性能差主要发生在逐 Token Forward，而不是模型加载、图片预处理或前端。CPU 使用过去已经验证的 SDOT/低内存 Q4 路径和无拷贝 greedy；Mali 的实际内部带宽、指令与等待分解未在此次插桩，不能直接认定特定 DDR 或调度占比。

下一步：保留 RKNN NPU 视觉 + GPU 抗混叠预处理 + MNN CPU 语言 + 两槽流水线作为当前优选部署路线。若继续追求 GPU 性能，优先做真实长页上的 CPU/GPU 设备 Profile 与相同口径的前向/采样分解，并解决精度/重复性问题；也应对难文档评估自适应分辨率/裁剪（独立保证模型与视觉输入适配），不要仅靠提升 TPS 优化整体课题。不将该独立 5 页结果描述为完整泛化验证。

## 归档与复现

[归档目录](../results/board-holdout-cpu-gpu-2026-12-01-I5ckFdWD/) 保存 143 个板端文件，全部 SHA256 校验通过，含 5 张原图、manifest、新 runner 及 diff、四轮完整过程/页面记录、pilot、ldd、运行配置和共享权重库哈希、GPU cache。PC 同时保存原标注与既有代码依赖、重算摘要；原模型权重和两路独立库沿用既有归档，不重复复制大文件。[summary.json](../results/board-holdout-cpu-gpu-2026-12-01-I5ckFdWD/summary.json) · [逐页 CSV](../results/board-holdout-cpu-gpu-2026-12-01-I5ckFdWD/comparison.csv) · [数据 manifest](../results/board-holdout-cpu-gpu-2026-12-01-I5ckFdWD/manifest.json) · [C++ runner diff](../results/board-holdout-cpu-gpu-2026-12-01-I5ckFdWD/runner.diff)。

PC 项目根目录的 WSL 重算：

```bash
archive=s5/results/board-holdout-cpu-gpu-2026-12-01-I5ckFdWD
(cd "$archive" && sha256sum --quiet -c SHA256SUMS)
python3 -B s5/holdout-cpu-gpu/summarize.py "$archive" "$PWD"
```
