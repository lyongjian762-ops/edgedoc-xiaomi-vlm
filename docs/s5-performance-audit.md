# S5 性能测量体系审计与指标统一

**审计日期：2026-12-01｜对象：EdgeDoc Cam / Xiaomi-OCR-0｜性质：离板、只读源码与实验归档审计**

> 本文不是新一轮性能测试。未重新运行板端模型、未改动任何计时器、推理源码、权重、Prompt 或采样配置。以下区分 **事实**（已有源码/原始数据）、**推断**（由事实得出的有限解释）、**建议**（尚未实施）。本文的统一 Schema 是设计，不表示旧实验已经按该 Schema 重新采集。

## 0. 执行摘要

1. **已有较完整的 S5 性能观测体系，不需要另起一套计时框架。** 已覆盖进程墙钟、模型常驻初始化、预处理、视觉编码、语言端 Prefill/Decode/采样、首段文本、CPU 算子回调、GPU Event、真实 Q4 单层、数据传输/等待、内存及热状态、多页流水线等。它们分属不同 runner、时钟、工作负载和统计层级。
2. **最重要的缺口是边界统一，不是缺少计时器。** `src/edgedoc_cli.cpp` 只有整请求的结构化计时；S5 MNN 和 RKLLM 是独立程序，不应把它们已经具有的字段归到原始 llama.cpp CLI 上。RKLLM 内部日志的 Prefill/Generate 边界无法从现有 SDK 源码验证；不能和 MNN 的 `prefill_us/decode_us` 直接互换。
3. **首 Token ≠ 首段可见文本。** RKLLM resident 的 `first_text_ms` 从读图前开始，MNN replay 从语言生成初始化开始，hetero resident 从语言状态重置开始。三者均没有在第一枚实际内容 Token 选出的瞬间记录时间，当前不能直接填统一的 TTFT。
4. **CPU、GPU 的 Decode 剖析不可按相同设备时间理解。** CPU 回调是同步算子的主机时间；Mali 设备事件是记录到的命令 `START→END`，主机提交、读回与队列等待另有边界，事件和/并集/跨度不是全请求时间，也不是硬件利用率。
5. **自定义 Q4 head 的修正确实存在，且已核对原始记录。** 不能用移除 head 后的 `raw_mnn_decode_ms` 宣称提速。按同一生成请求或进程墙钟比较，并验证 Token/输出一致性；混排页历史不同 runner 的正文差异尚未完全归因。
6. **当前推荐实验主线：原图 → GPU 抗混叠双三次 → RKNN 视觉 → MNN CPU Q4/64 → 有界流水线。** 先用现有程序完成统一配置和保留集对照，再根据完整请求热点决定是否做下一轮算子优化。此前开发集 CER 改善是真机小样本结果，不是完整泛化验证。

## 1. 范围、版本与证据索引

入口：[S5 总记录](../s5/README.md)、[历史 C++ CLI](../src/edgedoc_cli.cpp)、[固定版本检查](../CMakeLists.txt)。本次检查了 S5 所有实验模块中涉及性能的入口、汇总脚本、对应 `summary.json`，并抽取原始 JSON/CSV/JSONL/TSV、日志和部分源码快照核对计时范围及样本计数。**不是对全部板端二进制反编译、每一个归档文件及每一个权重重新做 SHA-256 的完整资产审计。** 当前工作目录没有 `.git`，项目自身 commit 无法从本地 HEAD 核实；保留原有运行库提交号、二进制/资产哈希与归档路径，不能把依赖 commit 写成项目 commit。

| ID | 归档（各路径指向已有数据） | 说明 |
| --- | --- | --- |
| R01 | [首轮 TF 系统](../s5/results/board-2026-11-23-Rx8Pse/summary.json)、[eMMC 复测](../s5/results/board-emmc-2026-11-23-ZcXVOr/summary.json) | 不同 OS/输入，历史通路和资源验证 |
| R02 | [同图 CPU/NPU 对照](../s5/results/board-comparison-2026-11-23-ow5SEL/summary.json) | 448×448 同一通知单，ABBA，各两轮；含 vendor 源码快照 |
| R03 | [RKNN→RKLLM 常驻](../s5/results/board-resident-2026-11-24-1YZuKC/summary.json) | 开发集 5 页，每页独立/常驻，各一种运行；另有状态错误测试 |
| R04 | [原图双线性预处理](../s5/results/board-gpu-preprocess-2026-11-24-6FnYRe/summary.json) | 5 页 × 2 线程配置 × 2 进程 × 30 对 |
| R05 | [视觉 QKV](../s5/results/board-mali-matmul-2026-11-24-4vs7mI/summary.json)、[多后端 QKV](../s5/results/board-qkv-backends-2026-11-24-l0E4mu/summary.json) | 独立真实操作数，不是完整视觉编码 |
| R06 | [RKNN→MNN CPU/OpenCL](../s5/results/board-npu-mnn-2026-11-24-eAgvzp/summary.json) | 整页接力与语言重放分开；MNN 3.6.1 |
| R07 | [MNN linear](../s5/results/board-mnn-linear-2026-11-24-CQVuiW/summary.json) | Q4 `up_proj` 真操作数，1/8/32/128/268 行；使用修正了布局的 verified 轮次 |
| R08 | [散热复测](../s5/results/board-cooling-2026-11-26-Vn8Rr81e/summary.json) | 温度、频率、风扇、持续负载；不归因于单一 kernel 改动 |
| R09 | [CPU Decode 剖析](../s5/results/board-decode-profile-2026-11-26-xXFBJ3io/summary.json) | plain/profile 各两轮，保存每步/每算子 |
| R10 | [lm_head](../s5/results/board-lm-head-2026-11-26-Ue2nidO0/summary.json) | CPU、OpenCL、OpenCL 显式 wait，各两轮 |
| R11 | [batch / bandwidth](../s5/results/board-batch-bandwidth-2026-11-26-HejYdFnl/summary.json) | 1/2/4/8 行 head 和独立 128 MiB 读取 |
| R12 | [自定义 Q4 GEMV](../s5/results/board-q4-gemv-2026-11-26-fXwmLVXJ/summary.json) | 9 种配置 × 2 进程，每进程 30 次 |
| R13 | [自定义 head 整链路](../s5/results/board-head-integration-2026-11-26-ss30kNw3/summary.json) | 3 页、主比较 15 次整页及额外诊断，另有独立算子检查 |
| R14 | [GPU Decode 设备剖析](../s5/results/board-gpu-decode-profile-2026-11-28-dgiPX9VZ/summary.json) | 固定页四模式各两轮，混排 3 次，保存设备事件 |
| R15 | [量化](../s5/results/board-quantization-2026-11-30-FgIWZjFH/summary.json) | Q4/64、Q4/128 语言重放；Q3 仅单层 |
| R16 | [常驻异构流水线](../s5/results/board-hetero-pipeline-2026-11-30-lnGD9Lc6/summary.json) | 原图双线性，单进程、1/2 slot，ABBA |
| R17 | [抗混叠预处理与流水线](../s5/results/board-resample-quality-2026-11-30-9XVNP3w6/summary.json) | 6 图像素核对，开发集质量及新模式 ABBA |

**版本事实：** llama.cpp `8642541b255bfb5dc39cd351a178be09013a55d6`，对应本地 `output/xiaomi_ocr_setup/llama.cpp`；MNN `d407447ed56c4121a11ccbd266dc184ca1ead0c2`，对应 WSL `~/.cache/edgedoc-xiaomi-vlm/s5-mnn-3.6.1`（本次只读确认 HEAD）；rknn-llm 示例源码 `f7390530443bf84f0394255a449d7cbe81e69d1c`（本地 `output/xiaomi_ocr_setup/rknn-llm` 的 HEAD 已核对，**不是封闭运行库本身的 commit**）；RKNN runtime 2.3.2、RKNPU 驱动 0.9.8、RKLLM runtime 1.3.1 见 [R03](../s5/results/board-resident-2026-11-24-1YZuKC/summary.json)。初始 CPU/NPU 测试包含 Debian 12 TF 和 Debian 11 eMMC，后续主要为 eMMC；散热状态亦改变。**同一模型名称不代表相同资产、量化、视觉输入、驱动或硬件执行。**

### 1.1 性能测量架构图

![S5 性能测量架构：进程、请求、阶段、主机调用与设备事件](s5-performance-measurement.svg)

图中实线表示业务数据流，蓝框为主机计时边界，橙框为设备事件。各横向阶段是同一请求上的概念位置，不代表所有 runner 同时存在这些字段。`process_wall_ms`、`request_ms`、`language_ms`、`gpu_wall_ms` 和 `gpu_kernel_ms` 不在同一层；重叠阶段不能相加。原图 GPU 预处理是 R16/R17 新路线；历史 R02/R03/R06 多为 PC 预生成的 448px 文件；R09/R14/R15 直接复用已保存的图像特征。

## 2. 性能测量全景表（源码与起止边界）

阅读约定：`传` 表示测量区间包含主机/加速设备之间或运行时内部数据传输/映射；文件 I/O 另说明。`等` 表示等待计算完成、队列或子进程；不代表已独立量出等待成本。`载` 指模型/权重加载（OpenCL context、调优、缓冲配置按说明）。`是/否/部分/?` 分别表示明确包含、不包含、依路线/实现而定、封闭运行时无法判定。CPU 同步计算归入计算本身，不虚构设备同步。所有原始单位标注 **ms/us/s/ns**，展示时统一换算 ms。表中 R 编号见 §1；原始数据栏列出代表性文件或模式，非仅引用 README。

### 2.1 整请求、初始化、视觉与语言阶段

| 指标（原名 / 适用路线） | 源码位置 | 具体起点 → 终点 | 时钟 / 单位 | 传 / 等 / 载 | 原始数据；测试轮数 |
| --- | --- | --- | --- | --- | --- |
| `request_ms`，原始 llama.cpp CPU | [edgedoc_cli.cpp:181–231](../src/edgedoc_cli.cpp#L181)，`recognize()` | 图片加载前 → `generate()` 返回（含读图、模板、tokenize、memory clear、全部 chunk prefill、生成及 UTF-8 末尾处理）；不含生成输出文件、构造 `OcrEngine` 和释放模型 | `steady_clock` / ms | 否 / CPU 同步 / 否 | R01/R02 [cpu-a/result/page-1.json](../s5/results/board-comparison-2026-11-23-ow5SEL/cpu-a/result/page-1.json)；R02 两轮、R08 复测和持续 3 页、[S1 验收](../s1/results/pc-cpu-acceptance/acceptance.json) |
| `generated_content_tokens`,`finish_reason`,`prompt_tokens`（非耗时） | [edgedoc_cli.cpp:206–230,323–361](../src/edgedoc_cli.cpp#L206) | `mtmd_helper_get_n_tokens`；非 EOG token 转正文时递增，EOG/达到上限分别保存 `eog`/`max_tokens`；max 达到后不再前向 | 计数/枚举 | — | 同上，含坏图、上限和 A→B→A；没有直接记录 `decode_steps`/TPS |
| 初次 `wall_seconds`,`peak_rss_kib` R01 | [board_cpu_smoke.sh](../s5/board_cpu_smoke.sh)、[run_xiaomi_npu_once.sh](../s5/run_xiaomi_npu_once.sh)；外层计时实现未完整归档 | 归档描述的整体启动/退出；CPU smoke 包含模型 SHA 校验及输出 cmp；不等同纯模型推理 | `time.json` s / KiB；原计时器实现未核实 | 部分 / 是 / 是 | R01 [cpu-run/time.json](../s5/results/board-2026-11-23-Rx8Pse/cpu-run/time.json), [ocr-run/time.json](../s5/results/board-emmc-2026-11-23-ZcXVOr/ocr-run/time.json)；每种初次通路，不能作为同口径反复基线 |
| `wall_seconds`，历史 CPU vs RKNN→RKLLM / 散热 | [R02 compare.py:28–78](../s5/results/board-comparison-2026-11-23-ow5SEL/compare.py#L28)、[cooling/benchmark.py:55–101](../s5/cooling/benchmark.py#L55) | `Popen(timeout …)` 前 → `wait` 得退出码；冷却等待在外，含启动、读图、初始化、推理、输出、退出；监测器有轮询/调度影响 | Python `time.monotonic()` / s | 部分 / 是 / 是 | R02 `*/time.json`，CPU/NPU各2；R08 `baseline`, `sustained`, `gpu-confirm` |
| `vision_log_interval_seconds`（CPU proxy） | [R02 compare.py:21,44–52](../s5/results/board-comparison-2026-11-23-ow5SEL/compare.py#L21)、[cooling/benchmark.py:59–76](../s5/cooling/benchmark.py#L59)，[summarize.py:58–68](../s5/cooling/summarize.py#L58) | stderr 消费线程接收 `clip_encode: copying image` → `clip_encode: output embedding shape`；不含前置图像处理、模板或语言特征注入；受日志缓冲/读线程调度影响 | 主机 `monotonic()` / s | 否 / CPU 同步窗口 / 否 | R02 [cpu-a/events.json](../s5/results/board-comparison-2026-11-23-ow5SEL/cpu-a/events.json)，两轮；R08 再测；**代理测量** |
| `image decoded (batch i/n) in … ms`（llama.cpp 内部日志） | 固定 llama.cpp [mtmd-helper.cpp:120–201](https://github.com/ggml-org/llama.cpp/blob/8642541b255bfb5dc39cd351a178be09013a55d6/tools/mtmd/mtmd-helper.cpp#L120)、[ggml.c:570–579](https://github.com/ggml-org/llama.cpp/blob/8642541b255bfb5dc39cd351a178be09013a55d6/ggml/src/ggml.c#L570)；CLI [prefill_image:319](../src/edgedoc_cli.cpp#L319) | 每个图像嵌入 batch 的 `llama_process(DECODE)` 及可选 callback 周边；这是**图像特征注入语言模型**，不是 JPEG 解码或视觉 encoder；CLI 调用 callback=null | `ggml_time_ms` 在Linux用 `CLOCK_MONOTONIC` / 整数ms | 否 / CPU同步 / 否 | R02 [cpu-a/stderr.log](../s5/results/board-comparison-2026-11-23-ow5SEL/cpu-a/stderr.log) `batch 1/1 in 4662 ms`；[S1 single.stderr](../s1/results/pc-cpu-acceptance/single.stderr) 4批日志；尚未形成结构化汇总，不代表全部 Prefill |
| `language_load_seconds`,`vision_load_seconds`,`total_reported_load_seconds`（vendor） | R02 vendor main.cpp:222–264（本地档案 `../s5/results/board-comparison-2026-11-23-ow5SEL/code/rockchip/main.cpp`） | 各自 `rkllm_init`、`init_imgenc` 前后；两者之和为报告的初始化，不等于整个进程时间或 SDK `Model init time` | `high_resolution_clock` / 日志 ms，汇总 s；不保证单调 | 部分 / API 返回 / 是 | R02 [npu-a/stdout.log](../s5/results/board-comparison-2026-11-23-ow5SEL/npu-a/stdout.log) 两轮；R01/R08 |
| `vision_encoder_ms` / `vision_encoder_seconds`（vendor） | vendor main.cpp:291–299（本地档案 `../s5/results/board-comparison-2026-11-23-ow5SEL/code/rockchip/main.cpp`），image_enc.cc:130–180（本地档案 `../s5/results/board-comparison-2026-11-23-ow5SEL/code/rockchip/image_enc.cc`） | `run_imgenc` 前 → 返回；含 `rknn_inputs_set`、`rknn_run`、`rknn_outputs_get`、FP32 输出复制及 release，不含 JPEG/PNG 解码、resize/通道处理和 init | vendor `high_resolution_clock` / ms | 是（API/输出复制） / 是（结果可读） / 否 | 同 R02 stdout，两轮；R01 独立 `vision-run`/`vision-repeat`；R06 `vision.stdout.log` 是独立 `imgenc` 日志 |
| `Model loaded in`、`Encoder the image cost`（独立 imgenc / 接力） | 固定 SDK 示例 img_encoder.cpp:71–111（本地档案 `../../output/xiaomi_ocr_setup/rknn-llm/examples/multimodal_model_demo/deploy/src/img_encoder.cpp`）；[run_pipeline.sh:23–30](../s5/mnn-hybrid/run_pipeline.sh#L23) | 前者包住 `init_imgenc`；后者包住 `run_imgenc`；两者之间读图、转色、expand2square/resize，模型特征写 img_vec.bin 在计时外但在进程墙钟内 | vendor `high_resolution_clock` / ms | 部分 / API返回 / 分别是与否 | R01 vision-run/vision.log（本地档案 `../s5/results/board-emmc-2026-11-23-ZcXVOr/vision-run/vision.log`）、R06 pipeline-mnn-cpu/vision.stdout.log（本地档案 `../s5/results/board-npu-mnn-2026-11-24-eAgvzp/runs/pipeline-mnn-cpu/vision.stdout.log`），CPU/GPU各两轮接力；例899.60 ms encoder/409.89ms init |
| `Prefill` 时间/输入 tokens、`Generate` 时间/输出 tokens、各自 ms/token/TPS | RKLLM SDK 封闭运行时；vendor main.cpp:479（本地档案 `../s5/results/board-comparison-2026-11-23-ow5SEL/code/rockchip/main.cpp`） 调用 `rkllm_run`，解析见 [cooling/summarize.py:79–87](../s5/cooling/summarize.py#L79) | SDK 自报阶段，确切开始/结束、首 token 所属、采样/传输是否被计入未公开；`Generate` 不是已证实等同 MNN Decode | SDK 自报 / ms、tokens/s | ? / ? / 日志与 init 分列 | R02 `npu-*/stdout.log`、R03 `trials/*/stdout.log` 中逐页 log、R08；R02 两轮，R03 每页一对 |
| SDK `Model init time (ms)`,`Peak Memory Usage (MB)`（vendor） | 同上日志 | SDK 内部统计口径未知，不能替代 host `rkllm_init` 或 OS RSS | SDK 自报 / ms、MB | ? / ? / init 为是 | R02 `npu-a/stdout.log` 等；SDK init 676.59 ms 与外层 RKLLM init 约 2 s 不是一个边界；Peak Memory 亦不是 RSS |
| `model_load_ms`（RKLLM resident，两模型合计） | [npu-resident/main.cpp:81–103,185–187](../s5/npu-resident/main.cpp#L81) | `Models::load` 前 → RKLLM/RKNN 初始化、shape 核对、feature resize 完成 | `steady_clock` / ms | 部分 / API 返回 / 是 | R03 [trials/resident/result/init.json](../s5/results/board-resident-2026-11-24-1YZuKC/trials/resident/result/init.json)；fresh 5 次/常驻 1 次，非单页重复 5 轮 |
| `read_rgb_ms`（resident RKLLM） | [npu-resident/main.cpp:39–44,105–113](../s5/npu-resident/main.cpp#L105) | `Page` 构造读图前 → `imread`、尺寸检查、BGR→RGB；输入必须已是 448×448 | `steady_clock` / ms | 否（有文件读） / 否 / 否 | R03 `trials/*/result/page-*.json`，每个有效样本一对 |
| `vision_ms`（resident RKLLM） | [npu-resident/main.cpp:115–119](../s5/npu-resident/main.cpp#L115) | `run_imgenc` 前 → 返回；同 vendor 包含 API、输出复制/release | `steady_clock` / ms | 是 / 是 / 否 | R03 同上 |
| `language_ms`（resident RKLLM） | [npu-resident/main.cpp:121–153](../s5/npu-resident/main.cpp#L121) | 输入结构已组好；同步 `rkllm_run` 前 → 返回，涵盖整语言 API、回调文本 | `steady_clock` / ms | ? / 是 / 否 | R03 同上；与 SDK Generate/Prefill 不可直接相加作为独立成本 |
| `first_text_ms`（resident RKLLM） | [npu-resident/main.cpp:39–63](../s5/npu-resident/main.cpp#L39) | 读图前 `Page.started` → `RKLLM_RUN_NORMAL` 第一次非空 `result->text` 回调；不含模型初始化 | `steady_clock` / ms | 部分 / 包括此前视觉和语言等待 / 否 | R03 同上；非严格 TTFT，未记录 token ID 瞬间 |
| `request_ms`（resident RKLLM） | [npu-resident/main.cpp:105–153](../s5/npu-resident/main.cpp#L105) | `Page` 创建 → `rkllm_run` 返回；含读 RGB、vision、输入构建、language；结果写盘之前 | `steady_clock` / ms | 部分 / 是 / 否 | R03 [resident/page-1.json](../s5/results/board-resident-2026-11-24-1YZuKC/trials/resident/result/page-1.json) |
| `wall_seconds` / `peak_child_rss_kib_so_far`（RKLLM resident） | [npu-resident/benchmark.py:25–51](../s5/npu-resident/benchmark.py#L25) | `Popen(timeout)` 前 → wait 后，含一/多页、资源释放、文件输出；RSS 取整个 Python 进程历次子进程 `ru_maxrss` 高水位，而非可靠单 case 峰值 | `monotonic()` / s，`getrusage(RUSAGE_CHILDREN)` / KiB | 部分 / 是 / 是 | R03 `trials/*/time.json`；fresh 5 次合计 vs resident 1 次，不是两组多轮中位数 |
| `process_wall_ms`（通用 S5 runner） | [mnn-hybrid/run_board.py:39–84](../s5/mnn-hybrid/run_board.py#L39) | 创建输出目录后、打开日志/启动子进程前 → `Popen` 退出/kill+wait 后；包含日志文件打开、进程启动、内部模型加载（若有）、读写/退出和约100ms的轮询间隔（退出观测额外延迟取决于调度）；不含写 `process.json` | Python `monotonic()` / ms | 依命令 / 是 / 依命令 | R06 [pipeline-mnn-cpu/process.json](../s5/results/board-npu-mnn-2026-11-24-eAgvzp/runs/pipeline-mnn-cpu/process.json)、R07–R17 大量 `process.json`；整页/语言-only/独立算子须分 scope |
| `model_load_ms`（MNN replay） | [mnn-hybrid/replay.cpp:475–502](../s5/mnn-hybrid/replay.cpp#L475) | 创建 `ImageFeatureReplay`、设置 callback → `llm.load()`；自定义模式额外包含 head 创建（`custom_head_load_ms` 子集）；config、request、embedding 文件读取较早 | `steady_clock` / ms | 部分 / API / 是（仅语言及可选 head） | R06、R09、R13–R15 `metrics.json`；各二/三轮，冷 OpenCL cache 单列 |
| `request_ms`（MNN replay） | [mnn-hybrid/replay.cpp:450–453,509–514](../s5/mnn-hybrid/replay.cpp#L509) | `FirstText`/`generate_init` 前 → `llm.generate(llm.prompt(visual),max_tokens)` 返回；含 prompt embeddings、语言 Prefill/生成，**不含图片读取、RKNN 视觉、外部特征读取、模型加载、写正文** | `steady_clock` / ms | GPU 路线部分 / 是，readMap / 否 | R06 [metrics.json](../s5/results/board-npu-mnn-2026-11-24-eAgvzp/runs/pipeline-mnn-cpu/metrics.json)、R09/13/14/15 各轮 |
| `first_text_ms`（MNN replay） | [mnn-hybrid/replay.cpp:204–227,509–514](../s5/mnn-hybrid/replay.cpp#L204) | 语言请求起点 → streambuf 第一次收到 >0 字节；不含视觉，首段文本不一定等于第一次采样 | `steady_clock` / ms；初始哨兵 -1（缺失时规范化 null） | GPU 部分 / 是 / 否 | R06/09/13/14/15 `metrics.json`，多轮 |
| `prefill_ms`（原 MNN） | MNN 固定 commit `transformers/llm/engine/src/llm.cpp:984–1006`；[replay.cpp:523–544](../s5/mnn-hybrid/replay.cpp#L523) | 已组好的 input embeds 进入 `forwardVec` → `updateContext(seqLen,0)`；包含 mask/position、图执行、输出 readMap，末尾 GC 不在此计时；**不含 visual、prompt 构造和第一次 sample** | MNN `Timer::durationInUs()` / us → ms | OpenCL 是/可能 / readMap / 否 | R06/09/13/14/15 `metrics.json`，多轮 |
| `decode_ms`（原 MNN AR） | MNN `transformers/llm/engine/src/speculative_decoding/generate.cpp:44–102`；[replay.cpp:523–544](../s5/mnn-hybrid/replay.cpp#L523) | 每次非 stop token 已 `sample` 和 `updateContext(0,1)` 后开始 → tokenizer_decode、stream 写入/flush、`forwardVec({token})`、`updateContext(1,0)` 完成；累加，EOG 无后续前向；不是单纯 forward，也不含采样 | MNN Timer / us → ms | OpenCL 结果 map / 是，CPU同步或GPU readMap / 否 | R06/09/13/14/15，`metrics.json`；多轮 |
| `sample_ms`（MNN 原生 sampler） | MNN `transformers/llm/engine/src/sampler.cpp:170–177,219–226` 及 `llm.cpp:786–795`；[replay.cpp:543](../s5/mnn-hybrid/replay.cpp#L543) | `Sampler::sample` 入口 → createState（readMap、复制 logits）和策略步骤结束；不包含所有 wrapper/外置 head；EOG 采样也可计入 | MNN Timer / us → ms | 部分 / 可能 map / 否 | R09 起等较新 `metrics.json`；R06 初版 [metrics.json](../s5/results/board-npu-mnn-2026-11-24-eAgvzp/runs/pipeline-mnn-cpu/metrics.json) 无此字段，不能补 0 |
| `decode_tokens_per_sec`（MNN replay 派生） | [replay.cpp:521–545](../s5/mnn-hybrid/replay.cpp#L521) | `content_tokens*1000/decode_ms`；自然结束扣 EOG，limit 不扣；以累计 Decode 阶段而非包含采样的生成墙钟为分母 | tokens/s | 同分母 | 同上；不同字符/OCR 文本、token 数或 head 修正方式不可盲比 |
| `raw_mnn_prefill_ms`/`raw_mnn_decode_ms`（custom head） | [replay.cpp:303–328,523–557](../s5/mnn-hybrid/replay.cpp#L303) | 同 MNN 阶段，但模型图输出 hidden，head 已移走；原值不含外置 head | MNN Timer / ms | 部分 / 是 / 否 | R13 [mixed-b-custom/metrics.json](../s5/results/board-head-integration-2026-11-26-ss30kNw3/runs/mixed-b-custom/metrics.json)，通知/混排各 2 主轮、票据 1 |
| `custom_head_prefill_ms`,`custom_head_decode_ms`,`head_total_ms` | [replay.cpp:293–328](../s5/mnn-hybrid/replay.cpp#L293) | 覆写 `sample()` 中 `head_start` → 获取 hidden、有限值检查、打包、上传、GPU GEMV、阻塞读回、有限值检查或分组最大值 CPU 选择；完整 logits 路径在 `Llm::sample` 前停止；step 0 归首步，其他归 Decode | `steady_clock` / ms | 是 / 是 / 否 | R13 `runs/*/custom-head.jsonl` 与 metrics；主轮同上 |
| 校正 `prefill_ms`/`decode_ms`（custom head） | [replay.cpp:523–557](../s5/mnn-hybrid/replay.cpp#L523)，[summarize_integration.py:22–45](../s5/lm-head-opencl/summarize_integration.py#L22) | raw Prefill + step0 head；raw Decode + step>0 head；是加总的阶段成本，**不是新的连续墙钟区间**；argmax head 内包含部分采样 | 混合 MNN Timer + steady / ms | 是 / 是 / 否 | R13 同上，原始与修正分列；不是独立额外加一次的成本 |

**MNN 时钟及完成边界核对（事实）：** 在固定 commit 的 `source/core/AutoTime.cpp:21–58`，Linux 计时使用 `gettimeofday`（微秒、非保证单调），不是 `steady_clock`；`llm.cpp:810–832` 的 `generate_init` 将 Prefill/Decode/sample 累计清零。`llm.cpp:534–586` 的 `forwardRaw` 调 `onForward` 后对 outputs `readMap<float>()`，`!mAsync` 还调用 `Tensor::wait`；默认 `mAsync` 由 `config_.value("async", true)` 决定（`llm.cpp:130`）。`forwardVec` 还含 embedding、mask、position（667–689）。因此原 MNN LLM 阶段不是仅入队时间，也不是设备纯核函数时间；不额外断言所有未记录命令都已经完成。`Tensor::wait`（`source/core/Tensor.cpp:489–496`）→ `OpenCLBackend::onSync`（`source/backend/opencl/core/OpenCLBackend.cpp:884–889`）在 `toCpu` 下 `commandQueue().finish()`。这些源文件为固定版本缓存，项目归档的 [代码和版本记录](../s5/lm-head/README.md) 可辅助定位。

### 2.2 CPU / GPU Profiling

| 指标 | 源码位置 | 起点 → 终点 | 时钟 / 单位 | 传 / 等 / 载 | 原始数据；轮数 |
| --- | --- | --- | --- | --- | --- |
| `decode-forwards.jsonl:duration_us` CPU | [replay.cpp:64–98,358–365](../s5/mnn-hybrid/replay.cpp#L64)，[R09 归档 runner](../s5/results/board-decode-profile-2026-11-26-xXFBJ3io/replay.cpp) | `gen_seq_len>0` 时 `Llm::forwardRaw` 入口前→返回；不含整个 AR loop，首轮 prefill 不记录 | `steady_clock` / us | CPU / 同步 / 否 | R09 `profile-a/b/decode-forwards.jsonl`，各98步，2轮 |
| `decode-ops.jsonl:duration_us` CPU | [replay.cpp:69–89,477–487](../s5/mnn-hybrid/replay.cpp#L69) | MNN debug callback `before(info)` → `after(info)`，仅 step>0；贡献父 forward 内的同步算子/回调区间 | `steady_clock` / us | CPU 内部 / 同步 / 否 | R09 `profile-a/b/decode-ops.jsonl` 各54,586条（98×557）；[summarize:37–74,113–126](../s5/decode-profile/summarize.py#L37) |
| CPU `ms_per_token` / `percent_of_profiled_decode` | [decode-profile/summarize.py:61–74,113–126](../s5/decode-profile/summarize.py#L61) | 同名或同类型 duration 求和 / 总内容 token /1000；占比的分母是剖析版本 MNN `decode_ms` 之和，**不是 normal decode 或 kernel sum** | 派生 / ms/token、% | 同上 | R09 [summary](../s5/results/board-decode-profile-2026-11-26-xXFBJ3io/summary.json) 两轮合并；plain 每轮均值取中位数 |
| `gpu-forwards` host 时间（实际文件见归档） | [replay.cpp:332–348](../s5/mnn-hybrid/replay.cpp#L332)，R14 runner（本地档案 `../s5/results/board-gpu-decode-profile-2026-11-28-dgiPX9VZ/replay.cpp`） | 设 step 前→`forwardRaw` 返回后清 step；含 readMap 及现有剖析等待、记录开销 | `steady_clock` / us | 部分 / 是 / 否 | R14 `runs/fixed-profile-a/b/` 的逐前向 JSONL，2轮；混排 1轮 |
| `gpu-host.tsv:host_ns`（命令主机时间） | [gpu-decode-profile/instrument_mnn.py:94–105](../s5/gpu-decode-profile/instrument_mnn.py#L94)，[trace_state.cpp](../s5/gpu-decode-profile/trace_state.cpp) | `edgedoc_op_begin` → `edgedoc_op_end`，包住 `onExecute`，可能主要是提交，含 CPU fallback 则为其主机工作 | `steady_clock` / ns | 可能提交/内部 / 不保证完成 / 否 | R14 fixed-profile-a/gpu-host.tsv（本地档案 `../s5/results/board-gpu-decode-profile-2026-11-28-dgiPX9VZ/runs/fixed-profile-a/gpu-host.tsv`），两固定轮 109,172 条命令合计 |
| `gpu-events.tsv:queued_ns,submit_ns,start_ns,end_ns,status` | [instrument_mnn.py:48–81,110–111](../s5/gpu-decode-profile/instrument_mnn.py#L48)，[trace_state.cpp:79](../s5/gpu-decode-profile/trace_state.cpp#L79) | GPU runtime 现有 profiling 收集边界 `event.wait()` 之后读取 4 timestamp；命令 ID、step、queue、label 关联。设备时间 `END-START`；排队 `SUBMIT-QUEUED` 和 `START-SUBMIT` 不属于核函数时间 | OpenCL Event / ns | 设备事件反映实际被记录命令，不是 host 传输总账 / 取事件前等待，但不计入设备 START→END / 否 | R14 fixed-profile-a/gpu-events.tsv（本地档案 `../s5/results/board-gpu-decode-profile-2026-11-28-dgiPX9VZ/runs/fixed-profile-a/gpu-events.tsv`）；2固定+1混排，356,004 条有效事件 |
| `kernel_sum_ms_per_token`、`device_active_ms`、`first_to_last_event_span_ms`、`first_event_*`、`host_submission_by_backend` | [gpu-decode-profile/summarize.py:100–146](../s5/gpu-decode-profile/summarize.py#L100) | 各事件时长累加；同 step 所有执行区间并集；最早 START→最晚 END；每步最早 queued 事件的排队/提交间隔；主机命令时长累加（可能重叠） | 设备 ns/主机 ns → ms；按有效 step/token 平均 | 仅被记录部分 / 不等同全同步时间 / 否 | R14 同上及 summary，两固定轮；混排额外1轮；不是硬件活跃计数器 |
| `token-ids.jsonl` / step / EOG | [replay.cpp:252–269,331–348,565–567](../s5/mnn-hybrid/replay.cpp#L252) | 采样序列逐步记录；自然结束通常 `content+1` 个 ID，含 stop；GPU 设备 trace 仅后续 Decode forward | 计数 | — | R14 原库/剖析库 8 次固定页与3次混排；R15 16次语言主测；R16/R17 转为每页 tokens.json |

### 2.3 独立算子、读回、带宽与预处理

| 指标 | 源码位置 | 计时起点 → 终点 | 时钟 / 单位 | 传 / 等 / 载 | 原始数据；轮数 |
| --- | --- | --- | --- | --- | --- |
| `wall_us`、`forward_us`（MNN linear / lm_head / batch） | [mnn-linear/bench.cpp:68–112](../s5/mnn-linear/bench.cpp#L68) | 每次 input `writeMap`+NC4HW4 打包完成后→`onForward` 返回 (`forward_us`)，→主机 `readMap<float>` 返回 (`wall_us`)；输出顺序恢复/保存、模型加载/预热在外 | `steady_clock` / us | wall 含内部搬运/读回；forward 仅调用范围 / wall 是，forward 未必 / 否 | R07 [verified-a-opencl/timing.csv](../s5/results/board-mnn-linear-2026-11-24-CQVuiW/runs/verified-a-opencl/timing.csv)，R10 [a-opencl/timing.csv](../s5/results/board-lm-head-2026-11-26-Ue2nidO0/runs/a-opencl/timing.csv)，R11 `batch-runs/*/timing.csv`；每形状5 warmups、30×2有效 |
| `wait_us`、`readmap_us`（MNN linear 细分） | [mnn-linear/bench.cpp:91–108](../s5/mnn-linear/bench.cpp#L91) | 可选 `Tensor::wait(MAP_TENSOR_READ,true)` 起止；`readmap_us=wall-forward-wait`，含其他少量 host 检查/映射/复制，不是纯 readback。普通模式 wait=0 表示**未单独计时**，不表示 GPU 无等待 | `steady_clock` / us | wait 不含独立读回；残差含可能传输 / 是 / 否 | R10 [wait-a-opencl/timing.csv](../s5/results/board-lm-head-2026-11-26-Ue2nidO0/runs/wait-a-opencl/timing.csv)、wait-b；5+30×2；普通两GPU轮另列 |
| `read_gb_per_s`,`compute_ms`,`wall_ms`（独立带宽） | [batch-bandwidth/read_bandwidth.cpp:35–56,115–141](../s5/batch-bandwidth/read_bandwidth.cpp#L35) | CPU OpenMP 4核读全 128 MiB+规约；GPU `enqueue`→`clWaitForEvents` 为 wall，START→END 为 compute；最终校验和读回在 wall 之外；`bytes/(ms*1e6)` 十进制 GB/s | CPU/GPU wall steady；GPU Event ns→ms | 初始化/最后读回不含；设备直接读/写部分和 / wall 含 wait / 否 | R11 [bandwidth-runs/a-opencl/bandwidth.csv](../s5/results/board-batch-bandwidth-2026-11-26-HejYdFnl/bandwidth-runs/a-opencl/bandwidth.csv) 等各2轮×30，有 checksum；不是 DDR 硬件计数 |
| `upload_ms`,`kernel_ms`,`readback_ms`,`wall_ms`（自定义 Q4 GEMV） | [lm-head-opencl/q4_gemv.hpp:44–49,87–170](../s5/lm-head-opencl/q4_gemv.hpp#L155)，[bench.cpp:19–27](../s5/lm-head-opencl/bench.cpp#L19) | wall 从上传 token+组和前→blocking logits read；`upload` 为首个上传 START 到组和上传 END（含两命令间隔），kernel 一个 Event START→END，readback 为 read Event；权重配置/预热、输入 host 重排在外 | `steady_clock` wall；Event ns→ms | wall 是 / blocking read 是 / 否 | R12 `runs/a-tile-fp32/timing.csv` 等 18 进程，每配置2×30；[summarize.py:17,67–75](../s5/lm-head-opencl/summarize.py#L67) |
| `head_wall_ms` vs `head_total_ms`、`trunk_ms` | [q4_gemv.hpp:173–206](../s5/lm-head-opencl/q4_gemv.hpp#L173)、[replay.cpp:287–328,350–356](../s5/mnn-hybrid/replay.cpp#L287) | head wall 是上述 `compute()`；head total 外层还含 hidden readMap、CPU pack/检查、argmax 时 CPU 选最大；trunk 是 `Llm::forwardRaw` 前后，不是 raw MNN Decode 全区间 | steady/Event / ms | 是 / 是 / 否 | R13 `custom-head.jsonl`，逐 step（含 step0）；2/1 主轮 |
| `payload_equivalent_gb_per_s` | [lm-head-opencl/summarize.py:34,75](../s5/lm-head-opencl/summarize.py#L75) | 序列化 Q4 载荷（143,032,320 B）÷核函数字段中位数；不是物理 DDR 读写量 | 派生 / GB/s | — | R12 summary；不同权重布局、缓存/重复读取无法测量 |
| `decode_ms`,`gpu_configure_ms`,`cpu_ms`（旧 standalone resize） | [gpu-preprocess/compare.cpp:197–243](../s5/gpu-preprocess/compare.cpp#L197) | `imread` 前后（独立一次/图）；GPU 尺寸表/缓冲配置一次/图；CPU `resize(INTER_LINEAR_EXACT)`+cvtColor 前后；写 PNG 在外 | steady / ms | decode 有磁盘、configure 有 GPU buffer、CPU 无设备传 / CPU同步/config API / 无模型 | R04 [run-a/timing.csv](../s5/results/board-gpu-preprocess-2026-11-24-6FnYRe/run-a/timing.csv)，4进程各150行；decode/config 每图一次而非每行一次 |
| `gpu_wall_ms`,`gpu_kernel_ms`（旧 standalone resize） | [gpu-preprocess/compare.cpp:117–145](../s5/gpu-preprocess/compare.cpp#L117) | GPU wall 从原图上传前→blocking RGB read 完成；kernel START→END；同算法配置/初始化不含 | steady/Event / ms | wall 是；kernel 不单算传 / wall 是 / 否 | R04 同；每图5 warmups+30对，默认8线程及1线程各两进程；像素与 PNG核验 |
| `cpu_ms`,`gpu_wall_ms`,`gpu_upload_ms`,`gpu_kernel_ms`,`gpu_readback_ms`（视觉 QKV） | [gpu-matmul/compare.cpp:43–57,139–189,259–312](../s5/gpu-matmul/compare.cpp#L139)，[bench_io.hpp](../s5/gpu-matmul/bench_io.hpp) | CPU BLAS 调用；GPU 输入上传→blocking read；独立 upload/read/kernel Event；CLBlast 使用前后 marker **设备跨度**而非单 kernel，可能包含多个命令/间隙；输入转换/权重上传/初始化另记 stderr | steady/Event ms | GPU wall 是 / 是 / 否 | R05 `timing.csv` 15对；多后端每配置30次，单层结果；不同 shape/算法不可与整模型直接比 |
| `npu_wall_ms`,`npu_upload_ms`,`npu_run_ms`,`npu_readback_ms`（独立 NPU MatMul） | [gpu-matmul/compare_npu.cpp:75–89,126–142](../s5/gpu-matmul/compare_npu.cpp#L75) | input copy→`rknn_matmul_run`→output copy；三个 host 边界分段，非 NPU device counter；context/权重 packing 在外 | steady / ms | 是 / API 返回/读回 / 否 | R05 多后端 `npu-core0` 30次；不能等同 RKNN vision 模型耗时 |
| `isolated_projection` wall / GPU probe event（Q4/64、128及Q3） | [quantization/probe_projection.cpp:37–72](../s5/quantization/probe_projection.cpp#L37)，[mnn-linear/bench.cpp:68–112](../s5/mnn-linear/bench.cpp#L68) | 同 MNN 单层 wall；probe 只对第6次调用挂 step1，输出 readMap 后保存事件；非全模型 | steady/Event / us/ns | 同单层 / 是 / 否 | R15 `runs/linear-*/timing.csv` 两轮×30；`probe-*/gpu-events.tsv` 单次诊断；Q3 数值未通过 |

### 2.4 当前异构常驻路线的独立观测

| 指标 | 源码位置 | 起点 → 终点 | 时钟 | 传 / 等 / 载 | 原始数据；轮数 |
| --- | --- | --- | --- | --- | --- |
| `language_load_ms`,`vision_load_ms`,`preprocessor_load_ms` | [hetero-pipeline/main.cpp:389–419](../s5/hetero-pipeline/main.cpp#L389)，[ResidentLanguage:181–194](../s5/hetero-pipeline/main.cpp#L181) | 语言构造（含固定文字 embedding/工作区）→完成；前端视觉构造→完成；GPU context/queue/program/初始 buffer 创建→完成。按当前代码顺序先语言后前端，非完整冷启动时间 | steady / ms | 部分 / API / 是（前两模型，第三为预处理初始化） | R16/R17 `runs/*/result/init.json`，每进程一次 |
| `image_decode_ms` | [hetero-pipeline/main.cpp:328–339](../s5/hetero-pipeline/main.cpp#L328) | `imread` 前→返回/捕获失败；原图 PNG/JPEG；颜色转换在后续段 | steady / ms | 磁盘读 / CPU调用 / 否 | R16/R17 `result/page-*.json`，多页/多轮 |
| `preprocess_ms`,`gpu_configure_ms`,`cpu_configure_ms`,`gpu_kernel_ms` | [main.cpp:340–359](../s5/hetero-pipeline/main.cpp#L340)，[preprocess.hpp:108–160](../s5/hetero-pipeline/preprocess.hpp#L108)，[resample.hpp:160–201](../s5/hetero-pipeline/resample.hpp#L160) | resize start→结束，GPU/CPU AA 配置子段，GPU 包含 upload、submit、blocking read，AA 是两核 event 时间相加；CPU 路径 resize/颜色转换；不含 imread/模型；同尺寸配置可能0 | steady/Event ns→ms | GPU wall 是 / 是 / 否 | R16/R17 每页；R17 8 混排筛选、开发三模式、ABBA；**和 R04 复用后 benchmark wall 不等同** |
| `vision_ms` / `vision_start_ms`,`vision_end_ms` | [main.cpp:124–148,363–367](../s5/hetero-pipeline/main.cpp#L124) | `vision.encode` 调用范围，含 RKNN sets/run/get/output memcpy/release（含有限值检查）；不是 NPU pure kernel | steady / ms | 是 / 是 / 否 | R16/R17 每页 |
| `fingerprint_ms` | [main.cpp:360–371](../s5/hetero-pipeline/main.cpp#L360) | RGB FNV 与 visual FNV 两段 host 时间相加，**不是连续区间**；为正确性观测成本 | steady / ms | 否 / CPU / 否 | R16/R17 每页 |
| `prepare_start_ms`,`ready_ms`,`language_start_ms`,`language_end_ms`,`finish_ms` | [main.cpp:325–372,448–460](../s5/hetero-pipeline/main.cpp#L325) | 共享 origin（进入 main 验证后）到：acquire 后开始、特征准备好、消费语言前后、正文/Token 写出后（page JSON 写入前）；跨线程同一主机计时域 | steady / ms 相对戳 | — / 各边界见下 / — | R16/R17 每页 timeline，串行/流水线各两轮 |
| `language_ms`,`first_text_ms`（resident MNN） | [main.cpp:158–176,217–244](../s5/hetero-pipeline/main.cpp#L217) | visual 大小检查后→reset、generate_init、复用 prompt embedding 拼接、generate 完成并清 stream；first_text 同起点→streambuf 首非空，**不含前端/排队** | steady / ms | CPU 路径/主机拷贝 / CPU 同步 / 否 | R16/R17 `page-*.json`；与 replay `request_ms` 接近但新增 reset/复用路径，不能称严格等同 |
| `prefill_ms`,`decode_ms`,`sample_ms`,`generated_tokens`,`status` | [main.cpp:232–244](../s5/hetero-pipeline/main.cpp#L232)，固定 MNN 源码同§2.1 | MNN context 同阶段计时，当前 CPU、每页重置；自然结束 `ok`、上限 `limit`，token count 减 EOG | MNN Timer / ms，计数/状态 | CPU内部 / 同步 / 否 | R16/R17 每页和 `page-*.tokens.json`；`decode_ms_per_token` R16 汇总派生 |
| `page_latency_ms` / queue wait / overlap | [main.cpp:448–460](../s5/hetero-pipeline/main.cpp#L448)，[summarize.py:25–62](../s5/hetero-pipeline/summarize.py#L25) | page latency=`finish-prepare_start`（含准备、ready 等语言、语言与写正文/Token，不含 slot acquire 之前等待或 page JSON）；queue wait=`language_start-ready`（R16）；下一页 vision 与前页 language 交集 | steady 差值 / ms | 间接 / 是 / 否 | R16/R17 (R17 `vision_overlap_ms`)，各2轮，serial 交集0；不是设备占用率 |
| `app_wall_ms`,`active_span_ms`,`pages_per_sec` | [main.cpp:389,471](../s5/hetero-pipeline/main.cpp#L389)，[summarize.py:57–64,118–119](../s5/hetero-pipeline/summarize.py#L57)，[summarize_resample.py](../s5/hetero-pipeline/summarize_resample.py) | app origin→保存 run.json 前（不含此写入/模型销毁）；active=末页 finish−首 prepare；pages/s=有效完成页数×1000/active；进程墙钟另计 | steady / ms、pages/s | app/active含内部 / 是 / app是 active否 | R16/R17 `result/run.json`,`page-*.json`,`process.json`；ABBA 两轮，不能拿单页延迟倒数代吞吐 |
| AA `cpu_configure_ms`,`gpu_configure_ms`,`cpu_ms`,`gpu_wall_ms`,`gpu_kernel_ms`（standalone bench） | [resample_bench.cpp:24–52](../s5/hetero-pipeline/resample_bench.cpp#L24)，[resample.hpp:65–117,160–201](../s5/hetero-pipeline/resample.hpp#L65) | 配置单次每尺寸；重复 CPU/GPU run 前后，GPU 包含上传/读回、两Pass event sum；JPEG decode、配置、像素检验在重复计时外 | steady / ms、Event ns→ms | GPU wall 是 / 是 / 否 | R17 [bench.csv](../s5/results/board-resample-quality-2026-11-30-9XVNP3w6/bench.csv)、`bench-raw.log`、`rgb/` 及 [pillow-compare.json](../s5/results/board-resample-quality-2026-11-30-9XVNP3w6/pillow-compare.json)；6×2，每项5+20对，但**只归档中位数，没有逐次20个耗时或独立多进程重复** |

### 2.5 资源、质量与正确性（不能被延迟替代）

| 指标 | 源码/来源及范围 | 采样与单位 | 原始证据、限制 |
| --- | --- | --- | --- |
| `peak_process_rss_kib` | [run_board.py:70–82](../s5/mnn-hybrid/run_board.py#L70)，子进程退出后 `getrusage(RUSAGE_CHILDREN).ru_maxrss`；通用 runner 每次一个被观测命令，shell接力多子进程时不能理解为整链同时内存之和 | Linux KiB，系统峰值统计 | R06–17 process.json，独立多轮；**不是 GPU/NPU buffer、所有共享 DDR 分配或设备峰值显存**。R03 `peak_child_rss_kib_so_far` 是累积高水位；R01 `peak_rss_kib` 外层实现未完整留存；SDK Peak MB 口径未知 |
| `minimum_board_mem_available_kib` | [run_board.py:55–71](../s5/mnn-hybrid/run_board.py#L55)，轮询 `/proc/meminfo` 的 `MemAvailable` | 约100ms一次，KiB，最小样本；系统全局、非进程 | `samples.csv`/`process.json`；仅被采样到的最低点，不是精确所有分配峰值 |
| `soc_millic`、`gpu_hz`、`gpu_load`、`mali_fd` | [run_board.py:20–32,45–71](../s5/mnn-hybrid/run_board.py#L20)，sysfs thermal_zone0、devfreq、`/proc/<pid>/fd` | 约100ms一次；m°C/Hz/驱动 load 字符串/布尔 | R06–R17 `samples.csv`；打开 Mali 设备证明进程使用/打开设备，不能独立证明所有运算在哪个后端；负载不是事件比例 |
| 多热区温度、CPU频率、风扇 PWM、冷却状态 | [R02 compare.py:8–12,56–68](../s5/results/board-comparison-2026-11-23-ow5SEL/compare.py#L8)，[npu-resident/benchmark.py:16–40](../s5/npu-resident/benchmark.py#L16)，[cooling/benchmark.py:12–51,80–99](../s5/cooling/benchmark.py#L12) | R02/R03约1s、R08约0.5s，m°C/Hz/PWM/状态；启动温度、峰值、指定时间窗汇总 | R02/R03/R08 `thermal.jsonl`；SoC vs 大核热区最大值不是同一字段；散热前后资料要保留系统/频率/初始温度 |
| `prompt_tokens`、`generated_tokens`/`generated_content_tokens`、stop/status | S1 / RKLLM SDK log / MNN `gen_seq_len` / hetero metrics，见§2.1及§2.4 | 输入物理 Token 数 vs 输出非 EOG token；M-RoPE 位置跨度另有记录 | R02 268／98，R03 SDK逐页，R06–R17 metrics/token ID；SDK `FINISH` 不足以证明 EOG；达到 limit 是有效截断而非完整 OCR |
| 字节一致、SHA256/FNV、relative L2、cosine、max abs/field checks/CER | [compare_vision_output.py](../s5/compare_vision_output.py)、各算子 `summarize.py`、[quantization/summarize.py:37–58](../s5/quantization/summarize.py#L37)、[hetero-pipeline/summarize.py:66–113](../s5/hetero-pipeline/summarize.py#L66)、[resampling 的汇总脚本](../s5/hetero-pipeline/summarize_resample.py) | 文本/Token 逐项、RGB/FP32 特征指纹、相对误差、近似 CER（NFKC/去 Markdown/空白）、票据数值命中 | R01–17 各原始输出；指纹非数学等价证明，`CER` 参考范围为正文/标题而非正式 OmniDocBench 完整评分；票据不评价版面/字段关联；没有对保留集完整验收 |

**非性能项：** RKNN 小卷积 `rknn_board_smoke.c` 的 128 数值输出是 SDK 数值通路验证，而非模型 NPU 延迟；PC 模型导出/转换、设备探测向量加法、Q3 错误试验是准备/兼容性证据，不计入整页 OCR 性能。若未来记录转换耗时，应放构建阶段独立表，不能混入推理 `load_ms`。

## 3. 各路线测量覆盖情况

`✓` 实测结构化/可定位直接计时；`△` 代理/封闭 SDK 日志/辅助推导或只在特定 runner 测得；`—` 未获取，不填0。`L` 语言-only；`P` 每页；`W` 整进程或批次；`O` 独立算子。以下是已存在测量，不是每个历史版本都有同名字段。

| 路线 | 总时间 | load | 读图/预处理 | vision | Prefill | Decode/Generate | 首段文本 | 采样 | 算子细分/真实设备事件 | Token/质量与资源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp CPU（S1及S5 ARM） | ✓P `request_ms`、✓W | —（W−P 不是纯 load） | —独立 | △ `clip_encode`日志 | △只有图像注入的逐batch日志；整体无 | — | — | — | — | ✓ Token/stop/shape/正文；△ 外层温度/RSS，部分早期有 |
| RKNN→RKLLM vendor | ✓W | ✓ host 各init，△SDK init | —独立（固定448图） | ✓ host `run_imgenc` | △SDK log | △SDK Generate | — | — | — | △SDK counts+峰值MB、正文和资源；EOG原因未明 |
| RKNN→RKLLM resident | ✓P/✓W | ✓两模型合计 | ✓read_rgb，固定448 | ✓host | △SDK log | △SDK Generate | ✓从P开始到文本 | — | — | ✓有效/坏图和正文；△SDK counts，无逐Token ID/具体stop；RSS累计 |
| RKNN→MNN CPU (R06) | ✓W完整接力；✓L request | ✓语言load | △固定图 | ✓日志run_imgenc，仅接力有 | ✓L | ✓L AR定义 | ✓L | △初版无，R09等有 | ✓R09同步CPU callback；不含 NPU内核 | ✓内容/Token/stop、RSS/温度；R14/R15有ID |
| RKNN→MNN OpenCL (R06) | ✓W接力；✓L request | ✓语言load，冷/缓存需分 | △固定图 | ✓日志，仅接力有 | ✓L | ✓L AR定义 | ✓L | ✓后期 | ✓R14实际Event（仅语言重放剖析）；普通版本无 | ✓正文、后期Token ID、RSS/温度/设备观测 |
| 自定义 Q4 OpenCL lm_head（R12/R13） | ✓O wall，✓W整页，✓L request | ✓语言load内含 head load | △固定图 | ✓接力日志 | ✓raw/corrected | ✓raw/corrected | ✓L | △完整logits原sampler；argmax在head内 | ✓O upload/kernel/read；✓每步head/trunk | ✓单层误差/Top1、OCR正文；R13混排历史 runner 差异；不能声称全部 token 全部等价 |
| RKNN→MNN CPU + 板端 Mali 预处理（R16/R17） | ✓P latency/✓W/✓active span | ✓分部init | ✓原图解码，配置/CPU/GPU预处理 | ✓host | ✓L | ✓L AR定义 | ✓L（不含队列） | ✓L | ✓预处理Event；CPU Decode剖析来自R09固定特征，不是当前整流水线 | ✓每页Token/正文/shape/fingerprint、RSS、温度、队列和重叠 |

**无路线已经具备统一的严格 Page TTFT**（第一枚内容 token 产生的瞬间，从页开始算）；GPU profile 没有开放给所有 routes 的逐阶段端到端时间戳；RKNN/RKLLM 内核设备时间缺失。

## 4. 计时边界与数据一致性审查

### 4.1 `request_ms` ≠ `process_wall_ms` ≠ `page_latency_ms`

对同一固定 448px 页，R02 原始两轮 CPU `wall_seconds` 中位数 51.641 s，`request_ms` 中位数 50.091 s，差 1.550 s。差值含初始化/文件/退出，**不能把 1.550 s 填为 `load_ms`**。R02 NPU 对照 13.130 s 进程墙钟、报告 vision 0.755 s、两模型 init 2.422 s，SDK Prefill 2.580 s、Generate 6.206 s；同输出时 51.641/13.130≈3.93× 是**完整部署方案**对照（CPU Q4_K_M+BF16 vs RKNN FP16+RKLLM W8A8），不是相同精度单个 NPU 算子的加速比。CPU 37.152 s vision 日志窗口和 NPU run_imgenc API 两者只能近似观察视觉差异。

R06 同图：RKLLM 13.096 s、MNN CPU 7.507 s、MNN cached OpenCL 9.432 s（各两轮 process wall，中位数取归档值，均按三位小数呈现）。MNN 接力 `run_pipeline.sh` 先重新生成 `img_vec.bin`、`cmp`，再 `exec` 语言进程，缓存复制若启用也在进程边界内；同样的 `metrics.json.request_ms` **只计语言**。R06 `fixed-opencl`/`cached-opencl-*` 直接重放图特征，不能当作完整整页。R03 fresh 5次累计 94.013 s vs resident 81.298 s（−13.52%），两份模型初始化合计 12.442→2.487 s；请求合计 76.176→77.895 s（实际上变长），这证明主要收益来自常驻/进程开销，不是 Decode 算子变快。R03 各页一对，非统计显著性结论。

R16 新架构不写中间 embedding 文件，slot 深度1/2 相同设备/算法，ABBA 两轮 `process_wall_ms`中位数 25.391→21.300 s（−16.1%），active throughput 0.1303→0.1567 页/s。R17 高质量模式是另一算法/Token 序列：24.237→21.532 s（−11.16%），active throughput 0.1372→0.1550 页/s（+12.94%）。两次实验**各自内部**比较公平，不应把 R16 与 R17 的流水线时间差归因于插值 kernel 的加速。`active_span_ms` 去掉初始化/尾部退出，`page_latency_ms` 还含 ready 后排队，用户进入队列前的等待未计。在有重叠情况下，逐页延迟或各阶段累计不能求和得到批处理墙钟。

### 4.2 TTFT、first_text 与 Decode TPS

| 字段 | 实际起点 | 终点 | 可直接作 TTFT？ |
| --- | --- | --- | --- |
| S1 CLI | 无 | 无 | 否（输出一次性写文件） |
| RKLLM resident `first_text_ms` | 页读图前 | RKLLM 回调首次非空字符串 | 首段文本页时延，非真实首 Token |
| MNN replay `first_text_ms` | 语言初始化/拼接前 | streambuf 首次非空写入 | 语言首段文本时延，不含视觉/初始化 |
| hetero `first_text_ms` | 语言 reset 前 | streambuf 首次非空写入 | 语言首段文本时延，不含前端/等待 |

R17 `page-3` 例子：前端起点 7789.470 ms、语言起点 10848.741 ms、语言 `first_text_ms=1934.621` ms。可用两时差加首段文本（约4993.893 ms）估计页面首段文本，语言内起点与外层标记存在极小包装差；**不能将其填为真实首 Token**。从视觉就绪到语言启动约2084.111 ms 的等待（`language_start-ready`）。最终正文不是 token 实时传给最终用户，`first_text` 是内部回调/stream 观测。

Decode 的分母要写清：MNN `decode_tokens_per_sec = generated_content_tokens / (decode_ms/1000)`；该时间不含原生采样，却含 token 文本转换、输出到流、下一步 forward 和状态更新。`生成全部用时（含采样）`、`首段文本后尾部耗时`、SDK `Generate tokens/s` 与 `纯 forward steps/s` 是不同指标。自然 EOG 时 MNN 先采到内容 token，再运行 forward 得下一次 logits，最后采 EOG 并停止；R09/R14 98次 forward 对应98个内容 token、99次含 EOG 采样（R14 ID 逐项确认）。S1 `generate()` 的 max_tokens 分支在最后 token 前向之前 break，不能假设所有路线的 `decode_steps=output_tokens`；limit 情况尤其如此。实际未记录 forward steps 的旧记录使用 null，禁止从输出数无条件倒推。

### 4.3 Prefill、Decode 及 sampling 的包含关系

对于当前 MNN 普通 AR 路线，近似结构如下（实际区间以 §2.1 的源码为准）：

```text
语言请求 request_ms / language_ms
├─ generate_init + prompt embedding 组成（resident 还包括 reset）
├─ prefill_ms：forwardVec(整段 input_embeds) + updateContext(seqLen,0)
├─ Prefill 后 GC/其他框架工作（不在 prefill 计时）
├─ 第一次 sample（首 logits 来自 Prefill）
├─ 非 EOG 循环：
│    ├─ sample_us 在内部 sampler 范围（每次采样，含首次/EOG）
│    └─ decode_us 每内容 token：tokenizer_decode + stream + forwardVec + 状态更新
│          └─ forwardRaw host
│                ├─ CPU: debug callback 算子时间
│                └─ GPU: host onExecute / device Event（不同时间域）
└─ 生成退出/少量包装工作
```

原 MNN `prefill_us` 与 `decode_us` 的 AR timer 不重叠，`sample_us` 原生范围也在它们之外；合计不一定等于 `request_ms`（未计/不同钟、GC、包装、读特征在不同层）。剖析算子和 forward 属于 Decode 内，**不能把 forward 和 op sum 加到 Decode**；原 MNN 只记语言，不能把 RKNN vision 说成 MNN Prefill 的一部分。S1 llama.cpp `prefill()` 包括视觉编码和文本/图像 chunk 语言注入，但 CLI 不记录 Prefill 时间，不能从 R09 的 MNN 字段迁移一个“相同 Prefill”。

### 4.4 自定义 lm_head：修正及回归核对

`export_trunk.py` 从原模型图移除 head，让 output 成为 1024 维 hidden；[integration.md](../s5/lm-head-opencl/integration.md)、[R13 初版 runner](../s5/results/board-head-integration-2026-11-26-ss30kNw3/replay.cpp#L418) 与 [R13 分组选择版 runner](../s5/results/board-head-integration-2026-11-26-ss30kNw3/select-source/replay.cpp#L430) 明确把 head 移到 `sample()` 虚函数里。外置 head 单独 OpenCL context/queue，hidden 经主机交接。公式：

```text
corrected_prefill_ms = raw_mnn_prefill_ms + sum(head_total_ms where step==0)
corrected_decode_ms  = raw_mnn_decode_ms  + sum(head_total_ms where step>0)
```

**原始记录核验**：R13 [mixed-b-custom/metrics.json](../s5/results/board-head-integration-2026-11-26-ss30kNw3/runs/mixed-b-custom/metrics.json)、[custom-head.jsonl](../s5/results/board-head-integration-2026-11-26-ss30kNw3/runs/mixed-b-custom/custom-head.jsonl)。只读重算得到 327条 head（step0+326次 Decode）：

| 项目 | 原记录值 |
| --- | ---: |
| raw Prefill | 1992.207 ms |
| step0 head | 22.452 ms |
| 修正 Prefill | 2014.659 ms |
| raw Decode | 10899.466 ms |
| 后续 head 求和 | 2959.583 ms |
| **修正 Decode** | **13859.049 ms** |
| 原 sampler `sample_ms` | 354.713 ms |
| 修正两阶段 + sampler | 16228.421 ms |
| 语言 request | 16236.068 ms |

公式与原始数据一致（舍入差微小）。未修正 Decode 会漏约 2.96 s。**修正口径仍有限制：** 完整 logits 路径 head 的计算止于原 `Llm::sample` 前，故原 sampler 时间与 head 分开；argmax 路径直接返回选中的 ID，分组 GPU/CPU 选择属于 head，原 `sample_ms` 可能为0，不能说无取样成本。`trunk_ms` 是 `forwardRaw` host 子段，不等于 `raw_mnn_decode_ms`，加回时不能重复再加 `kernel_ms` 或 `head_wall_ms`（均包含于 head_total）。

R13 主比较 mixed 的原 GPU/自定义完整/argmax 整页 20.237/18.863/18.828 s，而校正 Decode 13.828/13.805/13.757 s。**事实：** 独立 head 更快，但整模型校正 Decode 尚无明显加速证据；混排原 MNN 历史两版 runner 输出存在差异。通知单、票据的一致性和其他诊断不替代混排等输出验收。R14 同一新 runner 的 3 次混排 token/text 相同，是后续可复现证据，不证明已定位 R13 差异根因。

### 4.5 GPU Kernel Time 与 Host Wall Time

| 比较实例 | 可比依据 | 不应作的解释 |
| --- | --- | --- |
| R04 GPU wall 4.434 ms vs kernel 0.515 ms | 同一输入、默认8线程配置、预热后；外层上传、阻塞读回，内层设备事件 | 差值不能全归为 DDR copy，亦含调度、等待、host开销 |
| R10 CPU 6.993 ms vs Mali 10.527 ms（host result 可读） | same Q4单层真实输入、5+30×2；CPU/GPU各精度路径已通过独立参考验证 | `onForward` GPU 0.193 ms ≠ 设备矩阵乘时间；不得拿它和CPU forward 6.846 ms作为完整GPU加速比 |
| R10 OpenCL wait 模式 | 显式 wait 11.664 ms，readmap residual 2.327 ms，wall 14.173 ms，各字段独立中位数 | 不是普通模式的精确拆分；wait测量插入新完成边界，包含队列调度、执行；各段中位数不能直接加和得 wall 中位数 |
| R12 tile FP32/64 kernel 7.670 ms，wall 8.648 ms | 同样 head、full logits，权重驻留；与 MNN OpenCL 10.402 ms 比较为 warm 单算子 host-ready 层级 | 16.9% 单层收益不是整个 OCR 提速；与 CPU 6.539 ms 相比仍慢；不能拿 kernel 对 CPU wall 声称公平加速 |
| R11 CPU 26.709 GB/s，GPU Event 21.050 GB/s，GPU host complete 19.458 GB/s | 独立顺序读取/规约，实测校验一致 | CPU/GPU 有效读取率，非物理 DDR 峰值或实际 Q4 权重事务；不能据此精确解释每层耗时 |
| R14 GPU forward 45.31、Event span 42.41、union≈sum 38.84、host命令sum 14.98 ms/Token | 同 step、同队列，设备时间戳可求并集；逐命令累计与主机时间可能重叠 | 不相加；span−union≈3.56 ms 只是未被记录事件覆盖，不代表纯GPU idle；union/forward不是利用率；不同设备时钟无统一绝对 epoch |
| R17 AA GPU wall 19.03 vs 两 kernel 合计 13.06 ms（mixed） | 同尺寸配置外、完整上传读回，6图CPU与GPU像素相同 | 与首次配置在内的 `preprocess_ms` 或旧双线性 kernel 字段不能直接当同算法对照；5.91×是当前CPU参考，不是完整模型 |

### 4.6 Profiling 扰动与重复性

**CPU R09：** plain 两轮每内容 Token Decode 中位数 27.433 ms；profile 两轮按累计 token 加权约31.028 ms（+13.106%）。profile forward≈30.987、命名算子和≈30.220 ms/Token，1×1投影25.78 ms/Token，占 profile Decode 83.1%。只读核对 `profile-a/b` 均有98条 forwards 和54,586条 ops（557/step）。本结果适合构建热点排序，不代表部署无剖析速度；额外回调、记录、调度开销存在。

**GPU R14：** 原 normal GPU Decode 中位数 4162.86 ms，profile library no-trace 4453.54 ms，profile + trace 4447.99 ms（相对普通约+6.85%）；两轮存在波动，no-trace 与 trace 接近不能精确推出记录零开销。独立剖析库启用原有 MNN profiling，`instrument_mnn.py` 在原 event 清理路径取时间，未每个提交后新增一次 finish，但编译分支/现有 wait 可能改变执行。R14 八次 fixed 统一 98内容 token、99采样ID，三次 mixed 326内容 token 序列一致。R14 的 356,004 条事件来自三次整页语言重放，不是 356,004 次互相独立实验。

**统计口径登记：**

| 实验 | 独立进程/轮次和内部样本 | 已使用统计 | 审计意见 |
| --- | --- | --- | --- |
| R02 对照 | 固定页 CPU/NPU 各2，ABBA，启动SoC≤45℃ | 两轮中位数 | 等内容但精度/路线不同，环境缓存非冷启 |
| R03 resident | fresh 5页各启进程一次 vs 单次5页常驻，另 state-check | 进程累计、初始化累计、跨页 first-text 中位 | 不是5轮相同页；R03 RSS 累计高水位不按页比较 |
| R04 resize | 每配置2进程×5图×30对（每图5 warmup） | 合并中位；配置/解码重复写 | 每配置真实解码/配置仅10次，而非300；本次核对四CSV各150行仅5个独立 decode/config tuple；按图/独立轮展示 |
| R05 QKV | 15对，扩展各30次 | 中位数（设备事件/host wall） | 独立算子，预热后；多后端非全部相同物理精度 |
| R06 hybrid | RKLLM/CPU/GPU each2；GPU 冷cache及重放分支另计 | 进程中位数；语言TPS | 语言和整页区分，早期无sample字段 |
| R07/R10/R11/R12 | 每配置2进程，5 warmup+30测量/形状或配置，合并60；R10 wait额外2 | pooled median、p95、round medians；batch除以行数 | 保留每轮与长尾；同进程重复30不等于30个独立模型启动；R07 初版错误布局不纳入 verified |
| R08 cooling | 4路线各两轮，CPU连续3页及GPU额外核验 | 中位，采样温度/频率 | 不从温度变化单独推断加速；初始状态和热区明确 |
| R09/R14 | plain/profile各2；R14四模式各2 fixed、mixed 2normal+1profile | plain两轮中位，profile加权/记录均值 | 不以 callback/event数作为独立样本；剖析正常模式分开 |
| R13 | fixed/mixed各路线2主轮，receipt各1；额外诊断排除主表 | 各模式中位，逐head mean | 票据无重复；mixed非严格等输出；非 greedy 边界另测 |
| R15 | fixed CPU每量化3、GPU每量化2，receipt GPU每量化1、mixed GPU每量化2，共16；冷cache/剖析排除 | 同页同backend中位、质量 | Q4/128 体积与CPU收益真实但质量/ GPU退化；Q3失败，不是全模型加速 |
| R16/R17 pipeline | serial/pipeline ABBA各2；R16独立页各1，R17开发三模式各一次、筛选模式各一次 | 两轮中位；总吞吐；开发 CER 微平均 | 多次内部页非独立基线；R17 microbench只保留每项20对的中位数，不能事后重建 p95；R17保留集尚未测 |

**统一统计建议（未实施）：** 每变体保持至少3对独立运行（预算不足时明示2或1，不伪造），ABBA或预先固定交替顺序；热态单请求、进程冷启动、编译/调优缓存冷启动、多页常驻分别报告。对 microbench 保留所有逐次值和 warmup 数，先报告各独立轮中位/范围，再合并样本的中位和 p95（注明分位数方法），不要仅挑最快值。对端到端先保存原始页时间和 Token/stop；同内容相同可比性再统计。不同内容/Token数时报告 CER、输出长度和绝对延迟，不能以少输出/截断当加速。对不同大小页面分层，CER 用 sum(edits)/sum(reference_chars) 标注 micro-average，票据按金额命中单列。

## 5. 可比性判定：哪些数据能放在同一张表？

**A：严格同口径**（同硬件/系统/散热、资料、模型和验证条件，单一目标变量；仍需承认少量轮次）；**B：系统路线/条件对照**（可以作为工程方案选择，不能严谨归因为单个算子或设备）；**C：不能直接比较**（需重新界定边界或标记未知）。

| 已有对照 | 判定 | 可使用的指标与限制 |
| --- | --- | --- |
| R02 同 448px CPU vs NPU | B | `wall_seconds` 相同外层计时+同正文；精度/运行库不同。CPU proxy vision vs RKNN host vision：C（只能近似解释瓶颈）。TF 原图 1100×790 vs eMMC 短图：C |
| R03 per-page launch vs resident | A（批次） | 同5页、权重、输出；进程累计/初始化/请求累计可比较；只有一次批次对照。不能从累计RSS 推每页内存 |
| R06 RKLLM vs MNN CPU vs MNN GPU cached | B（完整方案） | 同固定图、相同正文，`process_wall_ms`；language-only replay 与 SDK Generate 或 NPU整页：C。OpenCL cold cache 与 warmed：独立冷/热场景比较 B |
| R07 CPU vs Mali Q4 projection、R10/R11 同形状 | A（host-ready算子） | 同真实操作数/预热/结果校验；backend内部精度与布局不同，必须披露。不同 row 数可比较总耗时及 per-row 吞吐但不是单请求Decode。显式wait vs no-wait拆分：B |
| R12 same Q4 custom row/tile 与 MNN GPU | A/B（局部） | 自定义不同排列/同精度/host wall A；跨 MNN backend 结果容差对照 B。不能用 GPU kernel vs CPU wall（C） |
| R13 custom head vs original | B | `process_wall_ms`、`request_ms`、校正 Decode，固定/票据正文相同；mixed 不同 runner 及输出，**不满足严格A**；raw MNN Decode 与 normal（C） |
| R09 CPU profile 与 normal，R14 profile library 与 normal | B（剖析扰动） | 同 output、时间定义，但 profile构建/回调不同；热点排序可用，不当部署速度。R09 CPU ops vs R14 GPU Event（C） |
| R15 Q4/64 vs Q4/128 | B | 量化对照的语言-only Decode、RSS、权重体积和 CER；token/输出不总相同；Q3单算子failed 与全模型（C） |
| R16 串行/双槽、R17各自串行/双槽 | A（批次） | 同三张图、同各自算法、同binary、同输出Token，process wall 和 active throughput；R16↔R17 算法不同、不是单变量严格速度比较 |
| R04 CPU双线性 vs GPU双线性；R17 CPU-AA vs GPU-AA | A（预处理参考实现） | 同输入/算法、像素一致、相同计时起止；R04 OpenCV默认/单线程分别列；R17 GPU加速相对于未专门NEON优化的CPU参考。R04 与 R17 算法/配置不同（C） |

一条简历级结论必须和其证据层级一致：例如「开发组4张全文页近似 CER 30.16%→6.91%，6图与CPU/Pillow像素一致」是可审查的质量结果，不是完整数据集泛化；「新AA三页常驻流水线 24.237→21.532 s」是同算法的批次速度，不等价于单页 GPU 提速或端到端五倍。

## 6. 统一实验记录 Schema（设计，不更改现存记录）

### 6.1 两层存储及边界契约

保留现有所有原始文件（`process.json`,`metrics.json`,`page-*.json`,`init.json`,`time.json`,`*.csv`,`*.jsonl`,`*.tsv`,`stdout.log`）。后续只需一个离线映射器将已有字段统一成 JSONL/表格；不要覆盖旧字段，也不要为了列齐全重复测量。每条记录有 `scope`（`page` / `language_replay` / `process` / `batch` / `operator` / `device_event`）。聚合仅位于单独的 summary，严禁将批次 `process_wall_ms` 分摊给每页冒充时延或将 RSS 整进程峰值视作单页峰值。

**统一语义**（所有时间列单位毫秒；peak_rss KiB；temperature °C；未知为 JSON `null`，真实0与未测分开）：

| 字段 | 类型 / 规范定义及旧记录映射 |
| --- | --- |
| `schema_version`,`scope`,`run_id`,`sample_id` | 版本和层级；`run_id`=归档/子运行/页索引（或另加 page_index）；样本稳定ID、原图SHA与预处理图SHA/指纹分别存；operator sample_id 可是 fixture ID |
| `commit` | `{project, llama_cpp, mnn, rknn_llm_sdk}`；无本地项目git则 `project:null`。另加 `runner_sha256`,`runtime_hash`,`config_hash`,`prompt_hash`，平台、内核、线程/亲和、冷却条件；`commit` 使用实际目标版本，不以模型 checkpoint 替代 |
| `model_hash` | 对象，以资产角色为键（vision/model_graph/language_weights/tokenizer/processor），实际有 SHA-256 才填；自定义保存 trunk、kernel、重排权重，Q4/128另哈希；不把 RGB/FNV 或OCR输出SHA当模型hash |
| `backend`,`precision` | 对象分别记录 preprocess、vision、language、head；precision 记录 weight bits/group、scale dtype、实际 activation/runtime precision（未知null）、转换/输入dtype；`precision=low` 不意味着所有激活 INT4 |
| `cold_or_warm` | 对象：`process`(new/resident/null)、`model`(first/reused/null)、`tuning_cache`(cold/reused/not_applicable/null)、`os_cache`(unknown=null 或实测)、`warmups`、`trial_index`；first model request 不等于 OS page cache 冷；页多时保留页索引 |
| `input_shape` | 原始 HWC、模型输入 HWC、视觉特征形状、实际图像网格或 null；固定 PC 缩放图与板端原图分别存 |
| `prompt_tokens`,`output_tokens`,`decode_steps`,`sample_calls`,`finish_reason` | 内容 token 不含 EOG，steps 仅实测后续 forward 次数；sample_calls含EOG如有；`finish_reason`: `eog` / `max_tokens` / `error` / `cancelled` / `timeout` / null。RKLLM SDK log Generate count按日志语义存到 raw，若确认内容数才映射；只见 `FINISH`/`status=ok` 不自动断定 EOG |
| `load_ms` | **该 scope 的必要全部模型初始化**的 host wall（起点到 ready 后）；只知道语言或分部初始化则主字段 null，分别 `language_load_ms`,`vision_load_ms`,`preprocessor_load_ms` 原样保留。已知模型复用不分摊旧初始化；若未单独观测本页 load，则 null |
| `vision_ms` | 输入 RGB 已可用→完整视觉 encoder 的 host-request 返回且 feature 主机可读（包含相关 API/拷贝/完成边界）。RKNN `run_imgenc` 与直接 C API 可标 `vision_api_ready_host` 并记实现区别；CPU clip 日志窗口、语言-only sample 用 null（代理/外部特征放 raw） |
| `prefill_ms` | 已构建语言输入→首轮语言前向/状态更新完成（首 logits 已就绪）的 host阶段。MNN 原版 `prefill_ms` 可映射 `mnn_prefill_forward_update`，tag 明确包含输出map；custom raw/校正以独立 boundary_id 存，未知 SDK/CLI 只保留 raw。不把 vision 或 prompt 构建误计 |
| `ttft_ms` | 规范 page TTFT：该页处理起点（读图前/slot获取后，声明 admission）→首次内容 token 被选定并可提供消费；不含模型load，不把首段非空文本冒充 Token。目前全部为 null；额外 `first_visible_text_ms`、`first_text_origin` 直接保存既有真实观测，LLM-only TTFT 可独立定义 `language_ttft_ms` |
| `decode_ms` | 主机 AR 后续生成阶段的**定义必须有边界 ID**；现有 MNN 映射 `mnn_ar_text_forward_update_excl_sampler`（不包含原 sampler），custom 校正 `mnn_ar_plus_external_head`（argmax 含选择）；RKLLM SDK `Generate` 用 `vendor_generate_ms` 并在统一 `decode_ms` 留 null；CLI 未计 null。若未来要求严格「从首内容 token 后到停止含采样」的 `generation_tail_ms`，新增独立列，旧值不重命名。`decode_tokens_per_second` 的 denominator_id 必填；`forward_steps_per_second` 仅有 steps+forward耗时才算 |
| `total_ms` | page：本页实际开始（读取前/slot获取后）→文字生成在内存完成，**不含写结果文件、load、请求未进入 slot 前排队**。S1/RKLLM resident 的 `request_ms` 满足相近语义但需标边界，R16/17 可用 `language_end_ms-prepare_start_ms`；语言重放/独立算子 page total=null。另存 `process_wall_ms`,`app_wall_ms`,`active_span_ms`,`page_latency_ms`,`language_request_ms`,`operator_wall_ms`，不混用 |
| `peak_rss` | Linux KiB；与 `rss_scope`（child/process/batch/cumulative_highwater）一起存。未知或不对应 record scope 用 null，进程峰值可在同 run_id 的 process 记录或关联字段 `process_peak_rss_kib`；禁止填写 SDK MB 到RSS |
| `temperature` | `{sensor, start_c, max_sampled_c, sample_interval_ms, scope}`；SoC和最大大核温度分列，不能自动把所有热区最大值当SoC；未知null。另存 min board MemAvailable、GPU频率/负载/FD、风扇和 CPU frequency，scope 同温度 |
| `OCR_correctness` | `{text_sha256, token_sha256, byte_identical_to_reference, reference_id, edits, reference_chars, cer_normalized, receipt_fields, split, numeric_error, checked}`；不把开发集CER当测试集；operator只记录数值误差，OCR主项 null；异常不生成成功记录，`exit_status`,`error` 必填 |
| `metric_boundaries` / `raw_metrics` / `evidence` | 每个规范耗时的 `{boundary_id,clock,includes_transfer,includes_wait,source,derivation}`，保留 raw 原名值/单位/含义、父层/子层关系；证据为相对归档与源位置；派生明确公式，`derived` vs `measured`；未测字段 null，无单位猜测 |

### 6.2 示例（真实 R17 原始页，以接近实际的数据演示，不新增实验）

下面是 `pipeline-a` 第3页（混排原图）**按建议结构手工映射**；时间来自 [page-3.json](../s5/results/board-resample-quality-2026-11-30-9XVNP3w6/runs/pipeline-a/result/page-3.json)，进程属性来自 [process.json](../s5/results/board-resample-quality-2026-11-30-9XVNP3w6/runs/pipeline-a/process.json) 但放在关联范围字段，初始化来源 [init.json](../s5/results/board-resample-quality-2026-11-30-9XVNP3w6/runs/pipeline-a/result/init.json)。模型哈希见 R17 environment（本地档案 `../s5/results/board-resample-quality-2026-11-30-9XVNP3w6/environment.txt`）；旧 graph/tokenizer 哈希见 R06 final-SHA256SUMS（本地档案 `../s5/results/board-npu-mnn-2026-11-24-eAgvzp/final-SHA256SUMS`），该页只填本轮明确再核验的 vision/weights 两项，其他留 null。温度从样本文件可离线映射，这个示例不假定精确页温度故 null。质量分数取 R17 mixed 对照中与本页验证同输出的参考，明确是开发集。

```json
{
  "schema_version": "s5.performance.v1-proposal",
  "scope": "page",
  "commit": {
    "project": null,
    "llama_cpp": null,
    "mnn": "d407447ed56c4121a11ccbd266dc184ca1ead0c2",
    "rknn_llm_sdk": null
  },
  "runner_sha256": "e3f6bd01f2ad32ce1af8ad11636a2785991ee9827a7e420d10d4e6b3f942aef8",
  "model_hash": {
    "vision": "568e86405d26a601c62787dc0b321e3e2f3a6894a397a9726c93dd049ab6c438",
    "language_weights": "603a2025baa1e4c5ae23b88129f398c0fac682a4892ec78d00da960f8b73b8d9",
    "language_graph": null,
    "tokenizer": null
  },
  "backend": {"preprocess": "Mali OpenCL aa-cubic", "vision": "RKNN NPU", "language": "MNN CPU A76", "head": "MNN CPU"},
  "precision": {"language_weight_bits": 4, "quant_block": 64, "runtime_precision": "low", "activation_dtype": null},
  "sample_id": "omni-mixed-single",
  "run_id": "board-resample-quality-2026-11-30-9XVNP3w6/pipeline-a/page-3",
  "cold_or_warm": {"process": "resident", "model": "reused", "tuning_cache": null, "os_cache": null, "warmups": null},
  "input_shape": {"original_hwc": [2033, 1334, 3], "model_rgb_hwc": [448, 448, 3], "visual_features": [196, 1024]},
  "prompt_tokens": 268,
  "output_tokens": 326,
  "decode_steps": null,
  "load_ms": null,
  "vision_ms": 892.162339,
  "prefill_ms": 1934.013,
  "ttft_ms": null,
  "decode_ms": 8511.352,
  "total_ms": 13607.694826,
  "peak_rss": null,
  "temperature": null,
  "finish_reason": "eog",
  "OCR_correctness": {"split": "dev", "edits": 47, "reference_chars": 737, "cer_normalized": 0.06377204884667571, "byte_identical_to_reference": null},
  "metric_boundaries": {
    "vision_ms": {"boundary_id": "rknn_direct_vision_host_ready", "clock": "steady_clock"},
    "prefill_ms": {"boundary_id": "mnn_prefill_forward_update", "clock": "MNN_Timer_gettimeofday"},
    "decode_ms": {"boundary_id": "mnn_ar_text_forward_update_excl_sampler", "clock": "MNN_Timer_gettimeofday"},
    "total_ms": {"boundary_id": "page_prepare_start_to_language_end", "clock": "steady_clock", "derivation": "language_end_ms - prepare_start_ms"}
  },
  "raw_metrics": {
    "first_text_ms": 1934.621403,
    "first_text_origin": "language_reset_start",
    "sample_ms": 100.417,
    "image_decode_ms": 56.668506,
    "preprocess_ms": 20.730502,
    "gpu_configure_ms": 1.224125,
    "gpu_kernel_ms": 12.94872,
    "language_ms": 10548.406644,
    "page_latency_ms": 13607.886159000001,
    "rgb_fingerprint": "d7b74dce9e50e24c",
    "visual_fingerprint": "8bfc441c16723a1e"
  },
  "related_process": {"process_wall_ms": 21786.014022999552, "peak_rss_kib": 935376, "rss_scope": "entire_batch_process"},
  "exit_status": 0,
  "evidence": ["s5/results/board-resample-quality-2026-11-30-9XVNP3w6/runs/pipeline-a/result/page-3.json"]
}
```

`total_ms=21397.164358−7789.469532=13607.694826`，不偷偷用 `page_latency_ms`（多约0.191ms 的写出/包装）。`decode_steps` 不由 token 数猜测；此页没有逐 forward trace。`peak_rss=null` 并不隐去实际进程的 peak 935376 KiB，而是按范围保留在 related_process。

### 6.3 离线统一的最小规则

1. 先按归档和 runner 版本识别原字段；`request_ms` 先判断 page/LLM-only；`decode_ms` 先判断 MNN raw/corrected/SDK，不全局 rename。
2. s→ms ×1000、us→ms ÷1000、ns→ms ÷1e6；资源 KiB/MiB 和十进制 GB/s 明示单位；temperature m°C→°C。记录换算公式和原字段。
3. 采样/计时不符合预期、缺失/非有限、returncode非成功、`max_tokens` 截断分线保留。不存在的字段写 `null`（而非填 0/推断 stop）。异常/坏图独立状态，不生成完整成功记录。注意历史 `status` 数字（MNN LlmStatus）、字符串（hetero）、进程 exitcode 是不同概念。
4. 仅在比较键匹配时计算加速比：`scope + boundary_id + sample_hash + prompt/config + runtime/model + device/threads + cold/warm + correctness gate + statistic`；作为不同部署方案对照时显式允许量化/route差异，并在报告标B。以 `baseline_time/candidate_time` 为速度比，以 `(baseline-candidate)/baseline` 为下降百分比；不要把独立优化比相乘。
5. 验收统一数据先校原始行数/计数/哈希/时间关系；对 `parent >= child` 仅用于同一计时域真包含区间，不要求 GPU event sum/host sum 简单等于 parent；修正字段只与各自原始阶段加总校验。统一 schema 的生成不需要连接板卡或新增 C++ Timer。

## 7. 测量缺口与下一阶段计划

| 分类 | 内容 | 依据/限制 |
| --- | --- | --- |
| **已实现且有数据支撑** | 进程级延迟，S1整请求；RKNN host视觉、RKLLM常驻，MNN语言阶段/首段文本/Token；CPU/GPU Decode剖析、Q4单层及自定义head分段、GPU预处理Event、资源/热状态、双槽时间线/吞吐 | §2全部源位置与 R01–R17；保留指标边界而非重复实现 |
| **已实现但验证不充分** | MNN normal/profile 差异两轮、R13混排输出差异、RKLLM常驻首轮、R17开发集CER及独立 AA benchmark 单进程、不同环境/温度不可全部对齐；RKNN视觉与PyTorch cosine=0.9989592 低于0.999原门槛 | R03/09/13/14/17、R01/R02；需少量重复及保留集；CPU/RKLLM首段文本不是严格 TTFT |
| **仅独立算子** | 视觉 QKV、Q4 up_proj/batch、lm_head matrix、128 MiB带宽、Q3单层、tile 工作组，AA microbench | R05/07/10/11/12/15/17；head 除了 standalone 已有 R13整链路，但收益有限；batch算子不能证明多请求 Decode batching；Q3相对L2约128%未通过，不能部署或宣称Q3速度 |
| **尚未实现/记录缺口** | 跨runner统一Schema；精确首Token/页面TTFT；原S1内独立template/tokenize/reset/vision/prefill/Decode/采样时间；完整 page TTFT/forward steps对所有路线；NPU设备实际事件、DDR/缓存物理读写计数；完整进程实时内存分配（设备/共享/状态）；摄像头采集-队列-结果时间戳；固定多页保留集验收、持久微基准逐次JSON | §2和§3缺失字段；不是现有 S5 API 时间的改名。封闭RKLLM阶段口径只能保留日志或在公开支持的接口内验证，不猜内部 |
| **当前不值得投入** | 重写所有已有计时器；仅为名词齐全在RKLLM私有运行时重复/猜测 stage；在尚未完成保留集前铺开 GPU kernel/所有 workgroup 参数；继续把20ms级缩放优化当主要OCR瓶颈；在固定静态页上为伪零拷贝堆复杂框架；为 Q3 未通过数值校验强行整模型实验 | R17 mixed 26.41ms prep、900.72ms vision、10917.07ms LLM 单例；R09/R14 projection 热点；R12局部GPU没有超CPU；R15 Q3失败；S5 主要目标是可靠完整VLM |

### 7.1 以最少重复劳动推进四个小步（建议）

| 优先级 | 实验/动作 | 复用现有工作 | 验收与停止条件 |
| --- | --- | --- | --- |
| P0（离板，先做） | 用 §6 schema 封装一个**离线数据映射器**（本任务不实现），先导入 R02/R06/R09/R13/R14/R16/R17，有 `boundary_id`/scope/source 的长表，按路线可比性生成图 | 所有既有 JSON/CSV/TSV，不改推理、无板实验 | 人工核对一个完整样例、R13修正、R16/17批次百分比，所有未知null；不回填虚构TTFT，不从一次bench统计p95 |
| P1（下次上板） | 冻结当前高质量 `gpu-aa-cubic + RKNN + MNN CPU Q4/64`，用保留组5页原图在相同 serial/pipeline runner 上先做质量/Token核验，必要时与旧gpu双线性各一回；再选固定3页ABBA或3对吞吐，无须重测全部算法 | `hetero-pipeline/main.cpp`、`run_resample_suite.sh`、`run_board.py`、原图/标注和既有state比较 | 真实原图、同版本模型、自然停止/数字字段、micro CER仅保留集单独报告；报告每轮、温度、RSS和等待；相同输出再计算速度；若不满足质量门槛先修复，不开始新kernel |
| P2（有需要才做） | 对同一最新高质量输入（固定页+长页）复用原 `replay.cpp` normal vs CPU profile（并用同一feature/Token序列核验），明确当前主要Decode投影仍占多少；只选 CPU **实际** 热点（如Q4 `up_proj`/QKV/`lm_head`）开展一个优化对照 | R09/R14 算子剖析、R07/10/11 fixture、R15量化 | 先算理论 Amdahl 上限，先数值正确再接回实际 OCR；同Token/正文+到主机可读的时间；吞吐/内存收益不足时停止，保留负结果；不强制GPU |
| P3（整系统阶段） | 摄像头接入后才重点研究 capture→前端→队列→结果的精确TTFT/输入等待/掉帧、共享内存 DMA-BUF/RGA、CPU并行负载；保留快照复制正确基线，再对照可撤销数据交接减少 | R16/R17 现成时间线/有界队列/时序，摄像头另立入口 | 同一实际快照和OCR正确性；先量端到端、CPU占用和实际搬运，再决定是否做零拷贝；避免仅减少kernel时间却增加同步 |

关于原 Task 01：如果将来需要 **S1 llama.cpp 的同口径基线**，针对其独有缺口补最小的阶段观测即可（例如 `recognize/prefill/prefill_image/generate` 真实边界）；并非 S5 进度的必要前置，也无需重写现有 S5 timers。本次明确没有修改 `src/edgedoc_cli.cpp`，不会以该建议冒充实现。

## 8. 本次审计的核对记录与阅读入口

本次在 PC 上按归档逐项阅读源码、汇总与代表性原始数据；额外只读复算/数目核对：

- R02 `cpu_median.wall_seconds=51.641110126`、`npu_median.wall_seconds=13.129889840` 等直接读取，所用来源见§4.1。
- R09 两个 `decode-forwards.jsonl` 与 `decode-ops.jsonl` 分别 98 / 54,586 行，与生成 token 和 557 op/step 一致；R14 本轮只读扫描三份原始 `gpu-events.tsv` 与对应 `gpu-host.tsv`：fixed-a、fixed-b 各66,836 条/98 step，mixed 222,332 条/326 step，总计356,004；逐事件校验 `0 < queued <= submit <= start <= end`、状态0、队列非0及 command_id→step 归属，异常/未归属均0，各轮1队列。设备 event sum/step 分别37.5947、40.0889、39.1165ms，与摘要一致；区间并集也复算一致。不是设备重跑。
- R13 指定 mixed-b-custom 的 head 327条记录、非0步累计 2959.583308ms、修正 decode 13859.049308ms 与 metrics 匹配；进一步扫描 R13 全部11个保存逐head记录的 case，step0/step>0分别求和再与各自raw相加，报告prefill/decode最大绝对差为0ms。
- 扫描 R06/R09/R13/R14/R15 所有含语言 request/prefill/decode/token 的 `metrics.json`：R06 10份均无 `sample_ms`，不补值；其余4+18+11+19=52份有 sampler 字段，`request_ms−prefill_ms−decode_ms−sample_ms` 在 0.986–7.694ms 范围、未发现负残差；`generated_tokens*1000/decode_ms` 与原 TPS 字段一致。此检验只是现存数据的合理性，不证明不同计时钟完全校准或 SDK 阶段同口径。
- R04 四种 `timing.csv` 各150条记录，按 `(image, decode_ms, gpu_configure_ms)` 去重后各5条；验证配置和解码在重复写，而非重复测量。
- R16/R17 对比值及CER读取归档 `summary.json`；独立核对两批各4轮×3页原始时间戳有序，按同页比对RGB/visual指纹、Markdown与Token JSON字节，全部相同。R17 示例使用真实page/进程文件计算 total，其余未知保留 null。
- 当前 `src/edgedoc_cli.cpp` SHA-256 `91b5e4c9c05b156a6f64d21647459d23acbc09e9d7eecc6dfe63faf782d8dfaa`；本次不修改。文档中的源码位置采用当前文件行号与关键函数名；较早 runner 的字段配置以各自归档源码/metrics 为准。

**建议学习/源码阅读顺序**：先看 [S1 recognize/prefill/generate](../src/edgedoc_cli.cpp#L181) 与 [S5 hetero pipeline](../s5/hetero-pipeline/main.cpp#L325) 的整请求边界 → [MNN replay](../s5/mnn-hybrid/replay.cpp#L509) 的语言输入与阶段时间 → [MNN linear benchmark](../s5/mnn-linear/bench.cpp#L68) 理解 onForward/readMap 等待 → [CPU Decode](../s5/decode-profile/README.md) 与 [GPU Decode](../s5/gpu-decode-profile/README.md) 的不同时间域 → [custom head integration](../s5/lm-head-opencl/integration.md) 的阶段修正。这样读代码，而不是再造新的观测框架。
