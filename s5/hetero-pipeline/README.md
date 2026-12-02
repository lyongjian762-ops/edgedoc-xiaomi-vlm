# S5.1–S5.3：原图端侧常驻异构流水线

> 后续板端抗混叠缩放优化见 [S5.4：保持 OCR 质量的 GPU 图像预处理](resampling.md)。本页保留原始双线性基线实验，`cpu` / `gpu` 模式未移除。

目标：将之前已独立验证的 CPU/GPU 图像预处理、RKNN 视觉编码和 Q4/64 MNN CPU 语言模型放进同一个 Linux ARM64 C++ 进程，验证多页状态隔离、模型/内存复用及前后端流水线。暂不接摄像头、不改变模型量化和运行库。

## 1. 当前实现

```text
                       同一个 C++ 进程
┌──────────────────────────┐          ┌─────────────────────────┐
│ 前端线程：CPU 0–3        │          │ 后端线程：CPU 4–7       │
│   原图 PNG/JPEG 解码     │          │  常驻 MNN Q4/64         │
│          ↓               │          │          ↑              │
│   Mali GPU 双线性缩放    │          │  268×1024 图文向量      │
│   和 BGR→RGB（可选 CPU） │          │  拼接 → Prefill         │
│          ↓               │          │          ↓              │
│   常驻 RKNN NPU 视觉编码 │          │  Decode → Token 采样    │
│          ↓               │          │          ↓              │
│   196×1024 FP32 特征     ├─内存队列→┤  输出文字和 JSON 记录   │
└──────────────────────────┘          └─────────────────────────┘
```

图像缩放采用已验证的 `INTER_LINEAR_EXACT` 等效双线性方法，直接使用已有 [resize_rgb.cl](../gpu-preprocess/resize_rgb.cl) 核函数。`preprocess.hpp` 中 GPU context、queue、program、输出缓冲只创建一次，同尺寸复用采样表与输入缓冲（更大尺寸才扩容输入缓冲）。CPU 选项也执行相同缩放规则和颜色转换。

[main.cpp](main.cpp) 直接调用板端 RKNN C API（`rknn_init`、`rknn_inputs_set`、`rknn_run`、`rknn_outputs_get`），请求三核视觉推理并检查实际张量尺寸、输出字节数和有限值。GPU 仍将 RGB 读回主机；RKNN 所有的 FP32 输出复制一次至固定大小的 slot，然后释放 RKNN 输出资源。语言模型也在同一进程内构造输入。不写中间 PNG、`img_vec.bin`，不宣称跨框架零拷贝。

## 2. 如何复用模型和内存

`ResidentLanguage` 继承 MNN `Llm`，保留前次 [replay.cpp](../mnn-hybrid/replay.cpp) 已验证的 M-RoPE 位置规则。每次初始化只加载一次语言权重，固定提示词的前后文字 embedding 也只计算一次，复用 `[268,1,1024]` 输入张量和视觉特征 slot。生成开始前调用 `Llm::reset()`、`generate_init()`，限制配置 `reuse_kv=false`、`prompt_cache=false`。`reset()` 清空逻辑历史并安排旧 KV 数据删除；旧底层分配可能留在运行时以供复用，不能把逻辑清零等同于物理内存立即释放。

每页保存采样 Token ID（含 EOG）、原始正文、输入图片及视觉特征的 FNV64 回归指纹、阶段计时。坏图片记录 `invalid_image` 并继续；模型运行错误则终止并唤醒等待线程。输出目录必须尚不存在，避免覆盖实验。

## 3. 为什么两个 slot 就可以做流水线？

`SlotPool` 管理两个队列（free / ready）和固定槽位：

```text
空槽 → 前端占有 → ready 队列 → 后端占有 → 归还空槽
```

一个 slot 只由当前拥有者访问，条件变量负责阻塞和唤醒。消费完成前不归还，因此不会覆盖正在被语言模型读取的特征。每个槽位的 196×1024×4 = 802,816 字节空间在启动时分配。两种模式使用相同线程、相同亲和性、相同模型和 GPU 预处理：

- `serial` 只有 1 个 slot，必须等后端完成 A 才能准备 B。
- `pipeline` 有 2 个 slot，后端处理 A 时前端可准备 B，准备完成后阻塞，避免无限积压；并不是同时生成两个页面的 Token。

因此比较的是流水线带来的重叠和共享 DDR 资源竞争，而不是不同 CPU 核数量或不同推理精度。主要指标为多页总耗时、初始化以后的处理跨度、每页 Decode 时间及下一页 NPU 与前一页 CPU 的实测重叠时间；不能用吞吐量改善代替声称单页延迟减少。

## 4. 真机结果（2026-11-30）

鲁班猫 4 / RK3588S / eMMC Debian 11，输入三张未经缩放的真实文件（S0 中文通知单、开发组票据和中英混排页），仅使用板上 GPU 缩放、RKNN NPU 视觉、MNN CPU Q4/64 语言模型。固定 448px 提示与 268 个输入 Token。首轮分别使用相同的 CPU/GPU 双线性预处理识别 1100×790 通知单，RGB/特征指纹及输出 Token ID、正文均一致。未改变模型权重。另用原来的 448×448 通知单做回归，板端特征指纹和旧归档一致，OCR 正文逐字节一致。

### 4.1 多页性能

三张图分别启动新进程各一次作为基线；常驻 `serial`、`pipeline` 使用相反顺序各两轮。所有使用同一程序、输入顺序、CPU 核亲和性及 GPU 预处理规则。

| 模式 | 3 页累计进程墙钟 | 初始化后处理跨度 | 峰值 RSS |
| --- | ---: | ---: | ---: |
| 每页独立进程（3 次累加） | 28.990 s | — | — |
| 常驻串行 | 26.209 / 24.573 s；中位数 **25.391 s** | 23.060 s | 908.7 MiB |
| 常驻流水线 | 21.912 / 20.688 s；中位数 **21.300 s** | 19.154 s | 909.6 MiB |

- 常驻串行相对独立进程累计减少 12.4%；独立基线每页只测一次，初始化、运行与退出开销均包含在内，不是严格独立归因于模型加载。
- 流水线相对同程序常驻串行减少 16.1%，从三次独立进程到常驻流水线合计减少 26.5%。两组常驻对照各两轮，运行波动仍存在，不应将全部差值解释为阶段重叠。
- 初始化后的吞吐量由约 0.1303 页/s 增至 0.1567 页/s（约 +20.3%），仅增加约 0.9 MiB 的进程峰值 RSS。流水线中，第二、三页视觉阶段与前一页语言阶段实际重叠时间分别为 854.74 / 867.03 ms（A 轮）及 849.98 / 914.64 ms（B 轮），串行两轮均为 0。这里是阶段墙钟时间的交集，不是硬件性能计数器。
- 流水线并不保证单页延迟下降。例如 A 轮第二页完成图像特征后等待约 4.02 秒才进入语言模型；同一语言实例仍然逐页处理。队列深度限制在 2，避免无限积压。

首个原图通知单的 GPU 处理示例：1100×790，CPU 解码 24.27 ms，GPU 含配置/传输的预处理 3.77 ms（核函数 0.493 ms），NPU 视觉 944.15 ms，MNN 语言 4647.37 ms，生成 98 个内容 Token。该单次数据用于说明真实分段，不代表各阶段的固定性能。

### 4.2 正确性、异常与预处理质量

三页单独运行及四轮多页常驻，RGB 与视觉特征 FNV64 指纹、Token ID 文件 SHA-256 和 OCR 正文 SHA-256 全部一致。三种原图分别生成 98、38、316 个内容 Token。`A → B → 坏图 → A` 返回状态码 3，第三页只保存 `invalid_image`，不生成正文；后面的 A 与独立运行逐字节一致。固定提示词的逻辑历史在每次生成前清零，后续页仍能观察到实际旧缓存长度并由 `reset` 安排删除。`result/` 中不存在中间图片或特征文件。

| 小型开发样本 | 本次原图双线性预处理的质量结果 |
| --- | --- |
| 通知单 | 0/132 字符错误 |
| 票据 | 总额、实付、找零三个标注数值全部命中 |
| 混排页（原图） | 129/737 字符编辑距离，近似 CER 17.50% |

鉴于混排页结果较差，额外使用**同一个新 C++ 程序和 MNN CPU 后端**跑旧的固定 `448×448` 混排图（此前按 RGB 双三次缩放制作），得到 47/737（近似 CER 6.38%）。旧固定图的视觉特征指纹与旧存档相符。再用当前 CPU 双线性处理原图，与当前 Mali 双线性的 RGB/特征指纹、Token ID 和正文完全一致。故质量差异与当前输入缩放策略有关，不应归咎于流水线或 GPU 实现的数值错误。

这里采用与前次量化实验一致的归一化近似 CER，参考覆盖标注的阅读范围，不是正式 OmniDocBench 评分；仅三张小样本，不足以认为质量已经完成验收。**不把当前双线性方案当作质量最终版**，下一步需在板端研究抗混叠缩放（如面积采样、双三次的实际实现），比较分辨率和质量，再固定默认预处理。

## 5. 复现

板端使用原 eMMC Debian 11 GCC10、OpenCV 4.5.1 和已有 RKNN/MNN 运行库。新实验目录用 MNN 3.6.1（`d407447ed56c4121a11ccbd266dc184ca1ead0c2`）的头文件与对应瑞芯微 RKNN 头文件。`build.sh` 复用它们，OpenCL 链接置于 MNN 前，避免直接调用 GPU 预处理 API 时被 MNN 的 OpenCL 包装符号抢占。

实验目录中将 `main.cpp`、`preprocess.hpp`、`resample.hpp`（更新版源码依赖）、`build.sh`、`run_suite.sh`、`resize_rgb.cl`、`rknn_api.h`、`headers/` 和三个原始图片放在一起。`headers/` 按 MNN 原始树结构保留 `include/`、`transformers/llm/engine/include/`、`transformers/llm/engine/src/{llmconfig.hpp,ujson.hpp}`、`3rd_party/{rapidjson,OpenCLHeaders/CL}` 和 `apps/frameworks/3rd_party/include/nlohmann/json.hpp`。

```sh
bundle="$HOME/ai/edgedoc-xiaomi-vlm/s5-npu-mnn-2026-11-24.eAgvzp"
vision="$HOME/ai/edgedoc-xiaomi-vlm/s5-emmc-2026-11-23.ZcXVOr/npu"
sh build.sh "$bundle" "$vision"
export LD_LIBRARY_PATH="$bundle:$vision/lib"
# 在新输出目录运行，输入原图无需提前缩放。
./edgedoc_pipeline pipeline gpu "$bundle/model-replay/cpu.json" "$bundle/request.json" \
  "$vision/xiaomi_vision_rk3588.rknn" resize_rgb.cl example-result \
  inputs/notice.png inputs/receipt.jpg inputs/mixed.jpg
```

编译过程遇到 RapidJSON 缺失及 OpenCL C 类型/函数指针属性告警；补齐正确头文件并使用无属性的 32 位坐标表和显式 RAII 释放对象，保留 `-Wall -Wextra -Werror`。旧库没有修改。

PC 实验归档 [board-hetero-pipeline-2026-11-30-lnGD9Lc6](../results/board-hetero-pipeline-2026-11-30-lnGD9Lc6) 中包含 241 个通过 SHA256 核验的板端文件、ARM64 程序、构建记录、输入、每页阶段记录及正文/Token、异常与质量诊断。旧模型和运行库不重复保存。[完整统计](../results/board-hetero-pipeline-2026-11-30-lnGD9Lc6/summary.json)。

主测试脚本 `run_suite.sh` 包含固定 448px 回归、剩余单页、ABBA 两轮常驻和错误边界（需先跑原图通知单 CPU/GPU 单页接受测试）。混排质量诊断可使用旧 `s5-resident-2026-11-24.1YZuKC/inputs/omni-mixed-single-dev.png` 和 `inputs/mixed.jpg` 分别复跑。重新聚合统计：

```sh
old=s5/results/board-head-integration-2026-11-26-ss30kNw3/runs/fixed-a-mnn
PYTHONDONTWRITEBYTECODE=1 python3 s5/hetero-pipeline/summarize.py \
  s5/results/board-hetero-pipeline-2026-11-30-lnGD9Lc6 \
  "$old/img_vec.bin" "$old/page.md" "$PWD"
```
