# S5：Mali-G610 Decode 设备端性能剖析

2026-11-28，沿用鲁班猫 4 / RK3588S / 4 GB / eMMC Debian 11 / Linux 5.10.160 与固定的 MNN 3.6.1（`d407447ed56c4121a11ccbd266dc184ca1ead0c2`）四比特语言模型。目标不是首先改算子，而是回答：**生成一个 Token 时，GPU 真正执行了哪些核函数，它们各自花费多少时间？**

## 1. 为什么 CPU 的计时方法不能直接照搬

```text
CPU 主线程
  Llm::forwardRaw() ── Pipeline::execute()
      ├─ onExecute(QKV)  ── 提交一个或多个 GPU 命令
      ├─ onExecute(MLP)  ── 提交一个或多个 GPU 命令
      └─ onExecuteEnd() ── 已有剖析路径在这里等待、读取 Event
                         │
GPU 命令队列             ▼
  QUEUED → SUBMIT → START → END
                   └──┬───┘
                设备端执行时间
```

`onExecute()` 的主机时钟可能只记录入队时间。OpenCL Event 的 `START` 和 `END` 是设备端时间戳，其差值反映该条命令的实际设备执行时间。不在各次命令提交之后立即 `clFinish()`，避免人为打断整条异步执行链。

`QUEUED→SUBMIT`、`SUBMIT→START` 也记录下来，但不能简单相加所有命令的排队时间，因为它们会和前序命令执行重叠。统计每次前向内所有有效设备执行区间的并集与首尾跨度。首尾跨度与端到端前向的差别还可能包含未记录设备操作、CPU fallback、采样外的主机工作和剖析开销，不能直接等同于同步耗时或数据复制耗时。

## 2. 如何接入真实源码

不覆盖用户原来的部署库。新建独立的固定版本 Git worktree，打开上游 `MNN_GPU_TIME_PROFILE`、`MNN_GPU_PROFILE_SILENT`，由 [instrument_mnn.py](instrument_mnn.py) 对该 worktree 施加可核验的源码修改。

| 文件 | 作用 |
| --- | --- |
| `Pipeline.cpp`（MNN） | 在不改变原执行顺序的情况下，为每次 `onExecute()` 记录模型算子名、命令类型、实际 backend、主机时间及唯一命令 ID。 |
| `OpenCLRuntime.hpp`（MNN） | 在现有 `pushEvent()` 时将步骤与命令 ID 和 Event 配对。 |
| `OpenCLRuntime.cpp`（MNN） | 在原有剖析清空边界读取四种设备时间戳、时间戳状态与命令队列；记录创建核函数时的名称。 |
| [trace_state.cpp](trace_state.cpp) | 暂存主机命令和设备事件，生成结束后统一写两个 TSV，避免逐事件打印到磁盘。 |
| [replay.cpp](../mnn-hybrid/replay.cpp) | 宏 `EDGEDOC_GPU_TRACE_RUNNER`，仅在选定的 Decode 前向范围设置 step；动态查找剖析库的 C 接口；统一记录真实 Token ID。 |
| [summarize.py](summarize.py) | 校验 Token 序列和事件时间戳，按类型、算子、核函数标签及 Transformer block 聚合。 |

关键逻辑（示意）：

```cpp
edgedoc_op_begin(/* 当前图算子名、命令类型和后端 */);
auto status = cmd.execution->onExecute(cmd.workInputs, cmd.workOutputs);
edgedoc_op_end();
```

上游 Q4 OpenCL 执行把命令提交到队列，并保留一个 `cl::Event`。`pushEvent` 附上当前命令 ID，后续在 `onExecuteEnd()` 等既有剖析边界查询 `CL_PROFILING_COMMAND_START`、`END`，再按 ID 回溯到具体的模型线性层。Q4 `ConvBufLowMemoryExecution` 记录创建核函数时 MNN 传入的实际函数名；其余执行使用 MNN 原有的事件标签（不保证就是 OpenCL 入口名）。

首轮构建上板时新增的 `clGetKernelInfo` 查询触发动态符号错误；本板的 MNN 使用自己的 OpenCL 动态封装，而该封装没有导出这个接口。修复方法是在 `buildKernelWithCache()` / `buildKernelFromSource()` 中按核函数句柄记录已知名称，不再查询不存在的封装符号。失败记录也保留。

## 3. 测试设计

固定图像特征 `196×1024`（已验证的 RKNN 输出），同一 268 Token 图文提示和 greedy 配置。仅测试语言链路，**不重跑视觉模型**。所有运行使用同一个 ARM64 测试程序、四大核亲和性；GPU 每次复制已存在的 MNN OpenCL 调优缓存到新目录。主比较为通知单：CPU 原库、GPU 原库、GPU 剖析库不记录、GPU 剖析库完整记录，各两轮。混排页使用同一个二进制和相同嵌入额外检查 Token 序列。每轮记录采样 Token ID（含 EOG）、正文、原始运行时间、设备是否打开和内存/温度采样。

剖析构建会改变 MNN 的队列事件和部分编译分支，因此不能把设备剖析的请求速度当作正常部署速度。原库用于延迟基线，完整记录用于排序热点；不同序列、不同计时边界均必须单独标注。

## 4. 真机结果

### 4.1 同一 Token 序列的速度基线

| 语言推理模式 | 两轮 Decode | 中位数 | 平均每内容 Token（以中位数耗时 / 98） |
| --- | ---: | ---: | ---: |
| 原库 CPU，4 大核 | 2.757 / 3.387 s | 3.072 s | 31.35 ms |
| 原库 Mali OpenCL | 4.260 / 4.066 s | 4.163 s | 42.48 ms |
| 剖析库，不记录事件明细 | 4.400 / 4.507 s | 4.454 s | 45.44 ms |
| 剖析库，完整事件记录 | 4.310 / 4.586 s | 4.448 s | 45.39 ms |

原库 CPU 第二轮比第一轮慢，未查明该波动原因。完整剖析相比原库 GPU 约慢 6.85%，相较剖析库不记录明细则没有观察到稳定的额外降速。样本轮数少，因此不能据此精确分离构建差异、计时代价和运行波动。

全部八次通知单运行正常结束于 EOG，98 个内容 Token、99 个采样 ID（包含结束符）逐项一致，正文 SHA256 与既有 PC 参考一致。混排页用本轮同一个可执行程序、同一特征分别运行原库两次和剖析库一次，326 个内容 Token 的序列与正文也完全一致，并匹配 11 月 26 日旧版基线。此前两个不同测试程序产出的混排页正文曾不同，本轮只证明同一 runner 的这三次可重复，没有定位此前差异的根因，也没有证明所有页面的 OCR 准确率相同。

### 4.2 生成一个 Token 的设备时间

两轮通知单共 196 次 Decode 前向，133,672 条 OpenCL Event、109,172 条有标签的主机命令（每次前向 682 个 Event、557 个命令）。每条 Event 的四个时间戳均有效，均关联到对应命令；一个命令队列。混排页另外记录 222,332 条有效 Event。三轮合计 **356,004 条 Event**，无无效时间戳、无未归属事件。

| 计时范围 | 每 Token 均值，固定页两轮 |
| --- | ---: |
| 整次 `forwardRaw()` 主机墙钟 | 45.31 ms |
| 首个设备 Event START 到末个 END 的跨度 | 42.41 ms |
| 已记录设备执行区间并集 | 38.84 ms |
| 设备跨度中未被记录 Event 占据的区间 | 3.56 ms |
| 主机命令 `onExecute()` 时间累计 | 14.98 ms（与设备执行重叠，不与以上值相加） |

核函数累计时间两轮分别 37.59、40.09 ms/Token，区间并集与累计时间近似相等。设备事件覆盖前向墙钟约 85.7%，但这不是硬件利用率：GPU 端执行期间仍可能在等待 DDR、访存或同步，且所有未记录设备操作不能归类为“空闲”。全部 557 条有计时的主机命令实际 backend 为 OpenCL（3）；不代表采样、提交、输入/输出映射等不在 CPU 上完成。

| 操作类别 | GPU 设备累计时间 / Token | 占已记录核函数时间 |
| --- | ---: | ---: |
| MLP 线性投影 | 10.84 ms | 27.9% |
| Attention 线性投影 | 10.70 ms | 27.5% |
| `lm_head` | 8.28 ms | 21.3% |
| LinearAttention | 4.94 ms | 12.7% |
| RoPE | 1.17 ms | 3.0% |
| Attention（非线性投影部分） | 0.85 ms | 2.2% |
| Raster、LayerNorm 等 | 2.06 ms | 5.3% |
| **合计** | **38.84 ms** | **100%** |

三个线性投影类别合计 29.82 ms，占约 76.8%。所有 193 个 `Convolution` 图算子都确认是 1×1 量化线性投影，Decode 事件的实际入口名均为 `gemv_conv_c8_buf`（源文件 `source/backend/opencl/execution/cl/gemv_conv1x1_buf.cl`，由 `ConvBufLowMemoryExecution.cpp` 构造）。第二大单独核函数标签是 `linear_attn_gated_delta_rule`，4.25 ms/Token。混排页的核函数合计 39.12 ms/Token，投影和 LinearAttention 的比例类似，普通 Attention 时间由约 0.85 增至 1.04 ms；未发现长输出的热点结构根本改变。

### 4.3 下一阶段优先优化哪些矩阵

按实际图中同类投影的所有层加总，并与 11 月 26 日 CPU 剖析名义上的同名投影对照。CPU 值包含其同步执行回调范围，GPU 值只涵盖设备核函数，不能将差值当作严格的等边界速度差。

| 投影 | 矩阵（输入宽×输出宽） | 调用次数 / Token | CPU 旧剖析 | GPU 设备时间 |
| --- | ---: | ---: | ---: | ---: |
| lm_head | 1024×248320 | 1 | 7.89 ms | 8.28 ms |
| in_proj_qkv | 1024×6144 | 18 | 3.71 ms | 4.58 ms |
| MLP gate_proj | 1024×3584 | 24 | 3.15 ms | 3.74 ms |
| MLP up_proj | 1024×3584 | 24 | 3.07 ms | 3.73 ms |
| MLP down_proj | 3584×1024 | 24 | 3.11 ms | 3.38 ms |

建议先以 `in_proj_qkv` 和 `gate_proj/up_proj/down_proj` 的三种真实矩阵形状复现 `gemv_conv_c8_buf` 的独立算子性能，分析工作组形状、权重布局、访存和融合反量化。这里的 18/24 层复用使每次的微小改进被累积放大。如果只针对 MLP 与 Attention 投影（21.54 ms）取得 20% 核函数耗时下降，则按当前剖析时间预算预计节省约 4.31 ms/Token；这仅是预算，不是实测优化成果。应先对真实 Q4 权重和隐藏向量验证相对误差与输出，再将有效实现接入 MNN 后端，复测端到端。

本轮只完成剖析和正确性基线，没有更换计算算法、推理精度或宣称 GPU 提速。

## 5. 复跑

在 WSL 项目根目录调用 [build_profile.sh](build_profile.sh)（需既有 ARM64 Debian 11 构建环境）：

```sh
cache="$HOME/.cache/edgedoc-xiaomi-vlm"
bash s5/gpu-decode-profile/build_profile.sh "$cache/s5-mnn-3.6.1" \
  "$cache/s5-mnn-arm64-debian11" "$cache/s5-gpu-profile-new"
```

同一个 runner 同时适用于原库和剖析库，在前次 CPU 剖析构建参数上增加 `-DEDGEDOC_GPU_TRACE_RUNNER` 和 `-ldl`：

```sh
source="$cache/s5-mnn-3.6.1"
build="$cache/s5-mnn-arm64-debian11"
sysroot="$cache/debian11-cross/sysroot"
"$sysroot/usr/bin/aarch64-linux-gnu-g++-10" --sysroot="$sysroot" \
  -B/usr/aarch64-linux-gnu/bin/ -O2 -std=c++17 -fno-rtti -Wall -Wextra -Werror \
  -DEDGEDOC_GPU_TRACE_RUNNER -isystem "$source/include" \
  -isystem "$source/transformers/llm/engine/include" -isystem "$source/transformers/llm/engine/src" \
  -isystem "$source/3rd_party" -isystem "$source/apps/frameworks/3rd_party/include" \
  s5/mnn-hybrid/replay.cpp -L"$build" -lMNN -lpthread -ldl -o /tmp/mnn_image_replay_trace
```

板上新目录保存 `mnn_image_replay_trace`、`run_trace.sh` 和 `profile-lib/libMNN.so`。测试示例（`bundle` 使用既有混合部署包）：

```sh
bundle="$HOME/ai/edgedoc-xiaomi-vlm/s5-npu-mnn-2026-11-24.eAgvzp"
python3 "$bundle/run_board.py" --timeout 180 example-opencl sh "$PWD/run_trace.sh" \
  "$bundle" "$PWD/mnn_image_replay_trace" "$bundle" opencl "$bundle/archive_img_vec.bin" --trace-tokens
python3 "$bundle/run_board.py" --timeout 180 example-profile sh "$PWD/run_trace.sh" \
  "$bundle" "$PWD/mnn_image_replay_trace" "$PWD/profile-lib" opencl "$bundle/archive_img_vec.bin" --profile-gpu
```

诊断开关只能用于配套后端：CPU 或未修改的 OpenCL 库请求 `--profile-gpu` 都应在加载模型之前返回错误，不产生正文。

## 6. 数据归档与复核

完整板端数据 [board-gpu-decode-profile-2026-11-28-dgiPX9VZ](../results/board-gpu-decode-profile-2026-11-28-dgiPX9VZ) 保存了两版剖析库、ARM64 runner、真实输出、原始事件和命令 TSV、逐步 Token ID、每步前向耗时、环境/运行记录、两个边界测试、失败日志和 SHA256SUMS。114 个板端文件均在 PC 校验通过；额外保存实际源码补丁、trace 源码及交叉编译配置与日志。[汇总 JSON](../results/board-gpu-decode-profile-2026-11-28-dgiPX9VZ/summary.json)。

在 PC 项目根目录可重建统计：

```sh
python3 s5/gpu-decode-profile/summarize.py \
  s5/results/board-gpu-decode-profile-2026-11-28-dgiPX9VZ \
  s5/results/board-decode-profile-2026-11-26-xXFBJ3io/summary.json \
  s5/results/board-decode-profile-2026-11-26-xXFBJ3io/model-projections.json
```
