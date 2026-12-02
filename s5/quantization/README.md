# S5：Q4 量化块调整与 Q3 兼容性实验

2026-11-30，鲁班猫 4 / RK3588S / eMMC Debian 11 / Mali-G610；沿用原 MNN 3.6.1（`d407447ed56c4121a11ccbd266dc184ca1ead0c2`）、小米官方 BF16 检查点、greedy 采样和已核验的 RKNN 图像特征。本次为训练后量化（PTQ），**不重新训练、不修改原运行库和原 Q4/64 模型**。

## 1. 改变的究竟是什么？

一组权重近似表示为 `w = scale × q + offset`，`q` 是四比特整数，`scale` 与 `offset` 采用 FP16。组大小 64 改为 128 时，整数权重仍然是四比特，只是每组共享参数的范围扩大。

| 128 个原始权重 | Q4/64 | Q4/128 |
| --- | ---: | ---: |
| INT4 权重数据 | 64 B | 64 B |
| FP16 scale + offset | 8 B | 4 B |
| 合计 | 72 B | 68 B |

因此，量化参数减半并不意味着模型整体减半。对这种权重布局，理论载荷节省约 5.56%；实际全模型权重文件也得到相近结果。

[export_language.py](../mnn-hybrid/export_language.py) 增加了有默认值的 `--quant-bit`、`--quant-block` 参数，原默认输出依旧 Q4/64。[model_metadata.py](model_metadata.py) 检查两份真实导出图：193 个量化投影全部为四比特、块大小分别为 64 和 128，算子名称、类型和输入/输出边完全一致。有效语言配置的区别仅为 tied embedding 权重/量化参数布局对应的偏移、大小与组大小（原部署已修正 `has_deepstack=false`）。

| 实际文件 | Q4/64 | Q4/128 | 变化 |
| --- | ---: | ---: | ---: |
| `llm.mnn.weight` | 423,364,762 B | 399,868,058 B | **−23.50 MB（−5.55%）** |
| 193 层的量化参数 | 46,993,408 B | 23,496,704 B | −50% |
| `llm.mnn` 图 | 2,040,824 B | 2,040,824 B | 不变 |

减少权重载荷并不保证 GPU 变快。量化块大小也影响 `gemv_conv_c8_buf` 内部的分组循环、计算分配和调优路径，具体成本需要实测。

## 2. 实验设计与边界

- 整模型使用 11 月 28 日同一个 ARM64 runner 及原始 MNN 库，输入固定为前次保存的 RKNN 图像特征，**计时只包括语言推理及进程开销，不包括本次视觉编码**。Q4/128 第一次冷启动生成独立的 OpenCL 调优缓存；候选与基线各自复用相应缓存。首次冷启动不计入后续速度统计。
- 通知单 CPU 三轮、GPU 两轮，票据 GPU 一轮，混排页 GPU 两轮；每组按原模型/候选交替及反序运行。CPU 第一次基线明显慢，故补第三轮。主表只统计这 16 次语言运行。另有冷启动、两次全模型剖析。
- MLP 第一层 `up_proj`（1024→3584）独立测试三种权重：原 Q4/64、真实 Q4/128 导出、独立 Q3/64。每种均使用相同的真实输入向量、5 次预热和 30 次测量、两轮反序。Q3 **只验证独立算子**，不装入完整 OCR 模型。
- 每次记录 Token ID、完整正文、模型加载/Prefill/Decode/请求时间、墙钟、进程 RSS 与板端内存温度。通知单和混排页面使用 NFKC、去 Markdown 标题/强调标记与空白后的字符编辑距离；这是小开发集的近似 CER，不是正式数据集评分。票据核对三个标注数值是否出现，不评估字段与版面关联。

## 3. 整模型实际结果

| 路径与样本 | Q4/64 Decode ms/Token | Q4/128 Decode ms/Token | 候选变化 |
| --- | ---: | ---: | ---: |
| 通知单 CPU | 29.35 | **26.20** | **−10.7%** |
| 通知单 GPU | **43.39** | 48.21 | +11.1% |
| 票据 GPU | **43.12** | 49.50 | +14.8% |
| 混排页 GPU | **41.95** | 47.85 | +14.1% |

固定通知单为 98 个内容 Token，两种精度的六次 CPU、四次 GPU 以及额外冷启动和两次剖析均与既有参考正文一致。三轮 CPU 基线 Decode 分别 4789.31、2778.77、2875.93 ms，候选分别 2445.86、2568.03、2626.44 ms；首轮基线波动原因未知，不能将其单独作为加速比。CPU 固定页进程墙钟中位数 6.258→5.240 s；GPU 固定页 7.568→7.967 s。

| 通知单进程峰值 RSS（中位数） | Q4/64 | Q4/128 |
| --- | ---: | ---: |
| CPU | 862.3 MiB | 760.0 MiB |
| GPU | 671.8 MiB | 621.0 MiB |

RSS 仅反映进程驻留内存的采样/资源统计，不等同于物理 DDR 的全部分配。所有 GPU 测试确认打开 Mali 设备。

### 3.1 OCR 质量并非完全等价

| 样本 | Q4/64 | Q4/128 |
| --- | --- | --- |
| 通知单 | 0/132 字符错误 | 0/132 |
| 票据 | 38 Token，三个金额数字全部命中 | 正文逐字节一致，三个数值全部命中 |
| 中英混排 | 326 Token，两次正文一致；45/737（6.11%） | 324 Token，两次正文有差异；68/737（9.23%） |

混排页的近似 CER 增加约 3.12 个百分点。例如候选误识别了一些英文单词，并出现两次运行中分值不同的现象。故 **Q4/128 是 CPU/内存优化候选，不是默认部署升级**。当前保留 Q4/64 默认路径，需更大开发/保留组检查后，才决定是否选择更大块或逐层混合组大小。混排页生成长度不同，不能用总生成时间直接定义等输出加速比。

### 3.2 为什么 GPU 没有加速？

复用前次 [OpenCL Event 剖析库](../gpu-decode-profile/README.md)，对同一 98 Token 通知单各额外运行一次，两个序列一致，均有 66,836 条有效且归属 OpenCL 命令的设备事件。

| GPU 设备执行时间 / Token | Q4/64 | Q4/128 |
| --- | ---: | ---: |
| MLP 投影 | 11.14 ms | 13.02 ms |
| Attention 投影 | 10.99 ms | 12.06 ms |
| `lm_head` | 8.49 ms | 11.94 ms |
| 全部 Event 累计 | 39.77 ms | 46.67 ms |

最大额外设备时间来自 `lm_head`（约 +3.45 ms/Token）。这说明退化确实出现在设备计算链路，而不只是模型文件加载或 CPU 结果回读。仅有一次剖析对照，核函数工作组、权重读取模式、分组规约、调试构建和频率波动还需进一步区分；不能据此断定具体根因是内存带宽或算术单元。

## 4. Q3：能运行不代表算得正确

[prepare_projection.py](prepare_projection.py) 从小米原始 BF16 检查点取第一层 MLP 的真实 up 投影。先使用固定版本 MNN 的量化实现重现原 Q4/64 外部权重，逐字节一致后才生成 Q3/64。Q4/128 单层直接从已导出的全模型图及外部权重提取。

Q3 外部文件用 3 比特流和相同的 FP16 scale/offset；独立参考从字节解包后做 FP32 点积。[check_q3_reference.py](check_q3_reference.py) 再从原 BF16 张量直接计算整数编码和反量化值，**3,670,016 个编码零不匹配、FP16 参数逐字节一致、两份参考 logits/输出相对 L2 为 0**。

| 独立 `up_proj` | 权重文件字节 | GPU 完整耗时中位数（60 次） | 量化参考 vs BF16 相对 L2 | GPU 输出 vs 自身量化参考相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| Q4/64 | 2,064,406 | 0.959 ms | 10.91% | 0.0858%（通过） |
| Q4/128 | 1,949,718 | 0.957 ms | 12.67% | 0.0840%（通过） |
| Q3/64 | 1,605,646 | 1.200 ms | 23.80% | **128.13%（失败）** |

Q3 两次进程均正常退出且打开 Mali，但输出与其自身已量化的独立参考严重不符，超过预设 1% 设备数值误差阈值。量化参考与 BF16 的 23.80% 是量化近似误差；128% 是设备执行与这份 Q3 权重应有计算结果之间的误差，两者不能混淆。这里是单个线性层的向量相对 L2，也不是 OCR CER。

[probe_projection.cpp](probe_projection.cpp) 使用相同输入和 MNN GPU 剖析库复核最后一次前向。三种方案都捕获到属于 `/layers.0/mlp/up_proj/Linear` 的 `gemv_conv_c8_buf:0` 设备 Event。一次设备执行分别为 0.435、0.432、0.568 ms；Q3 的参考误差仍为 128.13%。故已经排除了测试输入、Q3 参考打包和直接退回 CPU 等解释，**当前 MNN/Mali Q3 路径不能作为正确的生产推理方案**。确切问题是在权重解包、布局重排还是 GEMV 实现中，仍待进一步定位。未测试全模型 Q3 或所有 Q3 形状，不能概括为硬件不支持任何 INT3 量化。

## 5. 后续工作优先级

1. 对延迟要求高的 CPU 路径可考虑按层调整量化块，保留敏感层的 Q4/64 后重新衡量同图组件时间和 OCR 精度。
2. GPU 保留 Q4/64；先针对已经定位的 `gemv_conv_c8_buf` 权重布局、分组循环与工作组选择进行优化，而不是继续盲目降低 bit 数。
3. 如果研究 Q3，先独立复现 `ConvolutionCommon::load` → `conv2d_1x1_weight_quant_buffer` → `gemv_conv_c8_buf` 三段数据布局，验证每一阶段的数值正确性，再比较 Q3 性能；目前没有理由直接部署完整 Q3 模型。

## 6. 复跑与归档

沿用 WSL 已有模型、编译环境和固定 MNN 源码，从项目根目录导出：

```sh
cache="$HOME/.cache/edgedoc-xiaomi-vlm"
stage=$(mktemp -d "$cache/quantization-repro.XXXXXXXX")
OMP_NUM_THREADS=4 "$cache/s5-xiaomi-export/bin/python" s5/mnn-hybrid/export_language.py \
  "$cache/s5-mnn-3.6.1" "$cache/xiaomi-ocr-0-bbd8cf8" "$stage/q4-128" \
  --extra-site "$cache/s5-mnn-py" --quant-bit 4 --quant-block 128
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$cache/s5-xiaomi-export/bin/python" s5/quantization/prepare_projection.py \
  "$cache/xiaomi-ocr-0-bbd8cf8/model.safetensors" \
  s5/results/board-mnn-linear-2026-11-24-CQVuiW/operands "$stage/q4-128" \
  "$cache/s5-mnn-3.6.1" "$cache/s5-mnn-py" "$stage/fixtures"
```

板端目录 `$HOME/ai/edgedoc-xiaomi-vlm/s5-quantization-2026-11-30.FgIWZjFH` 及对应原部署包已保留。以新目录执行 [run_quant.sh](run_quant.sh)；独立算子使用当前 [bench.cpp](../mnn-linear/bench.cpp)，完整模型使用前次 [replay.cpp](../mnn-hybrid/replay.cpp) 编译的 `mnn_image_replay_trace`。模型特有缓存应先运行一次不带缓存再使用，避免把冷启动调优计入速度比较。`EDGEDOC_MNN_RUNTIME_DIR` 仅用于可选诊断构建。

完整实验数据 [board-quantization-2026-11-30-FgIWZjFH](../results/board-quantization-2026-11-30-FgIWZjFH) 已保存于 PC，240 个板端文件通过 SHA256 校验；包括源码、模型清单、真实输入/独立参考、逐轮输出及 Event。完整 Q4/128 大权重文件不重复归档，已在 PC 的 `D:/learn_linux/output/xiaomi_ocr_setup/deploy-artifacts/mnn-q4-128-2026-11-30-FgIWZjFH` 保存并通过与板端部署相同清单的校验（另有独立调优缓存）。[汇总](../results/board-quantization-2026-11-30-FgIWZjFH/summary.json)。

重新计算实验统计（项目根目录）：

```sh
python3 s5/quantization/summarize.py \
  s5/results/board-quantization-2026-11-30-FgIWZjFH \
  s0/samples/zh-notice.txt \
  data/ocr-eval-mini/dev/cord-068/key-fields.json \
  data/ocr-eval-mini/dev/omni-mixed-single/reference.txt
```
