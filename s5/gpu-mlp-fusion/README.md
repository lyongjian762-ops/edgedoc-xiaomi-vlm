# S5：MLP Gate/Up 图融合与原生 OpenCL 激活融合

2026-12-01，鲁班猫 4 / RK3588S / Mali-G610 / Debian 11 eMMC。基于上一轮 [Stripe + WGS](../gpu-decode-memory/README.md) 候选，通过固定 MNN commit `d407447ed56c4121a11ccbd266dc184ca1ead0c2` 的实际模型与运行库验证，不改变模型的数学结构、OCR Prompt、采样或权重码。不替换原部署。

## 1. 先读真实图

原模型 24 个 MLP 中的每个 pattern：

```text
            post_attention_layernorm [N,1024,1,1]
                         │
              ┌──────────┴──────────┐
              │                     │
     Gate Q4 GEMV             Up Q4 GEMV
     [N,3584,1,1]             [N,3584,1,1]
              └──────────┬──────────┘
              BinaryOp MUL_SILU  (Up * SiLU(Gate))
                         │
                   Down Q4 GEMV
```

**现有 MNN 图已经融合 SiLU 和逐元素乘法**，原 GPU BinaryBufExecution 的 `MUL_SILU` 就是 `in0*(in1*native_recip((float4)1+native_exp(-in1)))`。因此不能把这部分算成新成果。真正待合并的是同输入的两次 Q4 投影与中间张量物化。

核查原 `llm.mnn.json`，24 组 Gate/Up 均为相同几何 1024→3584、Q4/64、FP16 量化参数、相邻权重 span，Gate/Up 输出仅分别供同一个 MUL_SILU 使用。通过数学上的

`[G; U] = [W_gate; W_up] × X`

可以沿输出通道拼接原始矩阵，而不修改原权重值。实现中复制相同的 INT4 码流及 FP16 offset/scale，合并头部；每组少一个 22 字节原头，保留 22 字节未引用的 padding。新文件大小及其他算子 offset（含绑在 lm_head 上的 embedding offset）保持不变，原始模型原封不动。

## 2. 两种图实验

1. **Split 控制：** 一个 1024→7168 Q4 Convolution → Slice 两半 → 原 MUL_SILU。用来证明图上合并可能引入实际 Raster 物化。
2. **Extra 候选：** 一个 1024→7168 Q4 Convolution → 新原生 `EdgedocGateUpSilu`。新 operator 仅在严格的 NC4HW4、输入 [N,7168,1,1]、输出 [N,3584,1,1] 的条件下支持。原固定模型 1143 个逻辑图节点降到 1119（24 个 MLP 各减少一个）。对于该布局，通道组为主、每组覆盖所有 N 行，Gate 与 Up 分别位于连续的两半；新 GPU kernel 直接从两半读 float4，执行相同的 MNN native_exp/native_recip 公式并写出最终激活，不生成两个切片张量。

```c
float4 gate = convert_float4(vload4(i, input));
float4 up = convert_float4(vload4(i + global_dim0, input));
float4 out = up * (gate * native_recip((float4)1 + native_exp(-gate)));
vstore4(CONVERT_OUTPUT4(out), i, output);
```

不是单 Kernel 直接计算两个点积+SiLU（还没有实现那种更激进的融合）；当前减少的是独立投影提交和切片物化，不减少总权重读取的理论字节数，也不声称实现了共享输入在同一个 workgroup 的寄存器复用。

关键源码 [prepare_graph.py](prepare_graph.py)（唯一消费者、shape、量化格式、连续 slab、代码值逐项验证）、[repack_weights.py](repack_weights.py)（独立权重副本）、[build.py](build.py)（固定原库控制复链接、原生 Extra shape/creator/device Kernel 与 7168 输出宽度的 Stripe16 策略）。融合图依赖本实验的自定义 Extra runtime，不兼容未经修改的旧 MNN；普通原始图继续由原来的常规算子执行。CPU/RKLLM/原 GPU 默认部署未动。

## 3. 独立真实 MLP 图测量

不再是单一 GEMV：抽取 layer 0 的原 Gate、Up、MUL_SILU 与实际 Q4 权重，采用上一轮真实单 Token 输入和独立浮点 Q4 计算参考。增加 8 行不同输入的布局测试（由真实单行规则变换，**不是实际 Prefill 采集**）。三个 graph 都运行在同一个新 Profiling 库；各 10 次预热 + 10 次测量，两轮反序，读取真实 OpenCL Event START/END 并按步骤求和。新 benchmark 只增加 N 行和重复次数，原来的 Host Wall 边界仍是 onForward 至 readMap 返回。

| 输入 | 方案 | 设备 Event 合计中位数 / ms | 每步 GPU Event 数 | Host wall / ms（插桩库，仅诊断） |
| --- | --- | ---: | ---: | ---: |
| 1 行 | 原两投影 + MUL_SILU | 0.6701 | 3 | 1.5963 |
| 1 行 | 合并 + Slice | 0.6275 | 4 | 1.7373 |
| 1 行 | 合并 + Extra | 0.6148 | 2 | 1.5438 |
| 8 行 | 原两投影 + MUL_SILU | 2.7865 | 7 | 4.8674 |
| 8 行 | 合并 + Slice | 1.9370 | 6 | 3.4546 |
| 8 行 | 合并 + Extra | 2.9252 | 4 | 5.1800 |

1 行候选设备 Event 中位数减少约 8.25%，每步少 1 条命令，Split 反而出现两次 Raster，把原 3 条增加到 4 条；8 行候选减少命令但 Event 时间未改善，表明多行计算和 Kernel tuning 与单行不同。所有方案均通过相对 L2 < 1% 的数值检查，不能凭小图断言整模型加速；后续必须用实际 268-Token Prefill 与真实 Decode 验证。Event label 为 profiling 记录中的 `gemv_conv_c8_buf`、`Raster0`、`BinaryOp0`、`Extra0` 等；不将 Host 提交时间当设备执行时间。

## 4. 完整模型的检查及测量

两个 model 使用**同一新候选运行库**（base 原图/extra 融合图），隔离图差异；新算子与 7168 width kernel 经过独立 ARM64 Release 链接。原 32 WGS 的 lm_head 策略两路线均采用各自独立的合成缓存偏好（保留原测量成本记录），严格区分 cache cost 与实测设备时间。其余形状继续 MNN 自动调优。首次运行只用于缓存筛选和正确性：中文 98 Token 输出与此前基线逐字节一致，但融合图初次 Prefill 慢很多；不计入预热缓存测试。

### 4.1 完整模型设备 Event（中文通知，98 内容 Token）

单独插桩库；每版覆盖 98 个 Decode step，按准确的图算子名称分类，避免把注意力 `q_gate_proj` 混到 MLP Gate 统计里。

| 指标 | 原图 base | 合并 + Extra |
| --- | ---: | ---: |
| MLP Gate、Up GEMV 或合并 GEMV，每步命令 | 48 | 24 |
| MUL_SILU / Extra 每步命令 | 24 | 24 |
| **MLP Gate+Up+activation 每步命令** | **72** | **48** |
| 全图每步 GPU Event | 682 | 658 |
| 全 98 步 GPU Event | 66,836 | 64,484 |
| MLP 目标范围每步 Event 累计中位数 | 5.280 ms | 4.768 ms |
| 全图每步 Event 累计中位数 | 31.552 ms | 30.541 ms |

确实少了 24 条 GPU 命令/步，98 步实际少 2,352 条；目标范围设备 Event 时间下降约 9.70%，全图下降约 3.21%。两版中文输出一致。这个数据是 kernel 执行时间累计，不是总请求延迟，不能把 3.21% 视为一定可传递到应用。

### 4.2 正常 Release 版 ABBA

| 指标（各两轮中位数） | 中文原图 | 中文 Extra | 混合原图 | 混合 Extra |
| --- | ---: | ---: | ---: | ---: |
| 内容 Token 数（各轮） | 98/98 | 98/98 | 326/326 | 325/326 |
| Prefill / s | 2.240 | 2.364 | 2.315 | 2.090 |
| Decode / s | 3.585 | 3.659 | 11.476 | 11.389 |
| Decode / ms per content Token | 36.58 | 37.34 | 35.20 | 34.99 |
| 语言请求 / s | 5.930 | 6.135 | 14.150 | 13.840 |
| 进程墙钟 / s | 8.907 | 9.002 | 17.029 | 16.589 |
| 同图两轮正文/Token 均一致 | — | 是 | — | **否** |

**正确性阻断：** 混合页原图两轮 326 Token 与此前基线相同。Extra 第一轮生成 325 Token，第 9 个内容 Token（零基 step=8）从原 ID 9764 变为 39113，OCR 中 `(Let)` 变成 `(Tell)`，`(rowover)` 变为 `(recover)`，另有标题和选项字符变化。第二轮 326 Token 与原图完全一致。两轮均 EOG，输入 RKNN 特征逐字节一致，缓存写回 SHA 也完全相同，stderr 为空。不能用这种不一致的长页结果宣布等效 OCR 加速或认定内容变更一定是识别改善。现有 layer 0 单行与 8 行 Extra 输出均与原图逐字节一致，仍不足以保证 24 层模型的数值/生成一致性。具体原因待诊断。

决策：只保留隔离融合实验与回退路径；**不合入默认模型**。原正常和 Profiling 库构建成功，10 份正式运行的缓存条目均检查保留共同 head WGS32，未修改原库/模型、没有调整温度/频率。最高采样 SoC 44.384 °C。混合页未达到原定严格一致性门槛，普通请求性能不能视为验证通过。

### 4.3 12-Token 复现与 logit 排名诊断

为定位混合页失败，不使用正式性能 runner 的耗时作为比较。独立 [build_logits_probe.py](build_logits_probe.py) 生成的 ARM64 程序在**原 greedy sample 返回后**记录实际 248320 词表 FP32 读回 logits，不更改采样顺序。使用完全相同的归档混合页 RKNN 特征和相同 request，唯一诊断限制是新副本 `max_tokens=12`；四轮按 base/extra/extra/base，正常触发长度上限（预期 exit 2），不纳入正式 EOG 成功率或性能。前两次诊断构建分别缺少 rapidjson include、RTTI ABI 不匹配，第三次补齐原构建的 include 和 `-fno-rtti` 后成功；保留失败构建日志。

首个采样 step 0（Prefill 输出）：两次 base logits 逐字节一致，两次 extra 也彼此一致，但 extra 对 base 全词表相对 L2 为 **0.6747%**，top1 都是 Token 18。即在第一次 Decode 前已有数值差异，并非仅从自回归后期扩大。前 8 个内容 Token 四轮一致；step 8 第 9 个内容 Token 再现正式运行的分叉：

| 诊断轮次 | 9764 的 logit | 39113 的 logit | greedy 选中 |
| --- | ---: | ---: | ---: |
| a-base | 18.953125 | 18.890625 | 9764 |
| a-extra | 18.921875 | 18.937500 | **39113** |
| b-extra | 18.968750 | 18.937500 | 9764 |
| b-base | 18.968750 | 18.890625 | 9764 |

两次 base 在 step 8 的全词表相对 L2 也约 0.3599%，说明底层路径本身并非所有步骤严格可重复，但没有产生 Token 分叉；两次 extra 在此步相对 L2 约 0.1822%，却因 top1/top2 极近而产生排名反转。step 9 之后输入 Token 已经不同，不能继续将差异解释为同输入的算子误差。诊断证明了输出分叉的直接机制是近似 logits 的排序敏感性，并找到 Prefill 首步已产生差异的证据，尚未独立定位究竟是 7168 GEMM 的计算路线、共享 scale/offset 存储缩放、浮点归约顺序、底层运行时不确定性或其他具体机制的组合。因此不能通过仅提高 Decode 精度或调整采样器来宣称已修复。

下一步优先隔离 Prefill：对更多实际层捕获 268 行的真实中间激活，比较原始与合并投影输出和后续激活；如无法保持原图 Prefill 的数值口径，则研究**仅在单 Token Decode 中实施 graph/backend fusion**，多行请求沿用原投影路径。正式等效验收仍以多轮完整 OCR 和保留样本为准。

## 5. 计算图继续审计（只读，未实施其他融合）

[audit_graph.py](audit_graph.py) 遍历所有 Conv input tensor 与 consumer，基于真实 1143 个节点，匹配上一轮 Selected 的 98 步 GPU Event 精确图名。结果不是理论加速估算：

| 共享输入的图结构 | 层数 | 输出宽度（输入均 1024） | 上轮实际投影 Event 累计/步 |
| --- | ---: | --- | ---: |
| 线性注意力 QKV/A/B/Z | 18 | 6144, 16, 16, 2048 | 5.360 ms |
| MLP Gate/Up | 24 | 3584, 3584 | 5.173 ms |
| 标准注意力 Q/K/V/QGate | 6 | 2048, 512, 512, 2048 | 1.303 ms |

全部匹配的投影属于 Q4/64。优先审查 `in_proj_a` / `in_proj_b`（每层 16 输出，再分别进入 Add、Sigmoid），可以探索让同一个 Q4 projection 处理两组小输出、在消费者侧直接分区读取；这比“一律合并四个矩阵并立即复制切片”更可控。但应注意 18 层的 FusedLinearAttention 已经存在，不重复融合其内部逻辑；QKV/Z 消费者分别为 LinearAttention 与 Reshape，改变顺序可能增加张量驻留。标准注意力 Q/K 同供 FusedRoPE，V 供 FusedAttention，QGate 另供 Sigmoid；适合研究 QKV 合并和分区输出，不直接跨越异步状态与缓存边界。

本轮还确认图已经包括 `MUL_SILU`、6 个 Attention、18 个 LinearAttention、6 个 RoPE 和残差/RMSNorm 合并的 LayerNorm 形式，避免重复实现现有融合。优先修复 MLP 生成一致性，在更多样本重复验证之前，不把上述候选全量接入。

## 6. 归档、构建与重算

归档 [真机数据目录](../results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/)：398 项板端文件 SHA256 验证通过。含两版原生库、完整 graph 二进制和 JSON、fixture 权重、真实 GPU 原始 Event、两图各轮正文/Token/特征、正式缓存、48 个 248320 维诊断 logits 文件、源代码及构建日志。约 404 MiB 的完整合并权重未重复传输：通过原始权重及 [repack_weights.py](repack_weights.py) 在 PC WSL 中独立重建，大小 423364762 字节、SHA256 `140e868db29b7a124ae21961fd25bba68d7132b95b3594a2da0caf8745fbd87f` 与板端完全一致，实际文件保存在 `/home/siersier/.cache/edgedoc-xiaomi-vlm/gpu-mlp-fusion.uL34BJNY/reconstructed/llm-fused.weight`；其他原始共享文件的 SHA 在 `provenance/shared-artifacts.sha256`。板端 checksum 清单排除此重建大文件，单独保存其 SHA 和逐层合并 manifest。

- [正式性能与数值摘要](../results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/summary.json)
- [第 9 Token 分叉 logits](../results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/logit-diagnostic-summary.json)
- [图审计记录](../results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/graph-audit.json)
- [OpenCL 新 activation kernel diff](../results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/build-evidence/normal/binary_buf.cl.diff)
- [MNN creator diff](../results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/build-evidence/normal/creator.diff) · [shape diff](../results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR/build-evidence/normal/shape.diff)

普通候选 runtime SHA256 `333c3bc257965c94146d1c7097207c3c90e34a94d4101d6eff1fd91add67da95`，新 Extra 模型图 SHA256 `da3f8fb14d36fcf4caff9e439428d0e4237579328983e848a0d13dc7609963c1`。该候选存在 OCR 等效性失败，**仅供实验**，不能替换原模型包或默认运行库。

从 PC 项目根目录的 WSL 重算原始数据：

```bash
archive=s5/results/board-gpu-mlp-fusion-2026-12-01-dEPkF7KR
prior=s5/results/board-gpu-decode-kernels-2026-12-01-cDP9ud8W
(cd "$archive" && sha256sum --quiet -c SHA256SUMS)
python3 -B s5/gpu-mlp-fusion/summarize_probe.py "$archive" "$prior/fixtures"
python3 -B s5/gpu-mlp-fusion/summarize_full.py "$archive"
python3 -B s5/gpu-mlp-fusion/summarize_logits.py "$archive"
```
