# EdgeDoc Cam · Xiaomi-OCR-0

在鲁班猫 4（RK3588S，4 GB）上部署 Xiaomi-OCR-0，用 C++ 串接 CPU、Mali-G610 GPU 和 NPU。仓库记录从 PC 功能基线到板端异构流水线的实现、逐阶段计时和 OCR 质量实验。

[示例输入](s0/samples/zh-notice.png) · [OCR 输出](s1/results/pc-cpu-acceptance/single/page-1.md) · [C++ 入门讲解](docs/reading-the-cpp-pipeline.md) · [实验索引](docs/experiments.md)

## 当前板端路径

```text
原图 → CPU 解码与 V3 区域规划 → Mali 抗混叠缩放至 448×448
    → RKNN NPU 视觉编码 → MNN CPU Q4/64 语言生成 → OCR 文本合并
```

S5 的 C++ runner 常驻模型，用两个特征槽交叠前端与语言生成。S6 在它前面验证自适应分块，当前复现实验通过 PNG 交接各区域。PC 上可独立使用 `edgedoc_cli` 和 llama.cpp/libmtmd 跑同一模型家族的功能基线。[异构流水线](s5/hetero-pipeline/README.md) · [自适应前端](s6/README.md)

## 真机结果

下表来自鲁班猫 4 V1 的 eMMC Debian 11 实测。各行使用对应实验的输入和计时范围。

| 实验 | 结果 | 测量范围 |
| --- | --- | --- |
| CPU 与 RKNN → RKLLM | **51.64 → 13.13 s** | 同一张 448×448 合成页的进程墙钟。使用各自的权重精度，正文一致。[记录](s5/results/board-comparison-2026-11-23-ow5SEL/summary.json) |
| 常驻异构流水线 | **25.39 → 21.30 s** | 三页串行常驻与两槽流水线的进程墙钟，两轮中位数，输出一致。[记录](s5/hetero-pipeline/README.md) |
| 五页 CPU / Mali 语言生成 | **38.16 / 26.70 Token/s** | 内容 Token 数除以累计 Decode 时间。两路视觉指纹一致，语言输出有差异。[记录](s5/holdout-cpu-gpu/README.md) |
| V3 自适应分块 | **34.80% → 10.19%** | 三文档微平均诊断 CER。五页视觉请求从 5 次增至 17 次。[记录](s6/README.md) |
| 最后一轮预处理 | **101.18 → 92.63 s** | 六页 ABBA 进程墙钟，18 个 ROI。输出从 2331 降至 2012 Token，每内容 Token 的 Decode 速度接近。[记录](s6/final-preprocess.md) |

V3 是当前复现基线。最后一轮的纵向采样与条件式亮度增强是独立实验选项，分别在文档组与票据组验证。质量数据来自小型诊断集，正式评测仍需结构化输出与标注范围对齐。[质量指标](docs/ocr-quality-metrics-v1.md) · [计时口径](docs/s5-performance-audit.md)

## 仓库导航

| 目录 | 内容 |
| --- | --- |
| [`src/`](src/) · [`s0/`](s0/) · [`s1/`](s1/) | C++ CLI、合成样本和 PC 验收 |
| [`s5/`](s5/) | RKNN/RKLLM 上板、MNN 量化、异构流水线与 Decode 优化 |
| [`s6/`](s6/) | 文档区域规划、预处理消融和质量评分核心 |
| [`docs/`](docs/) · [`data/`](data/) | 实验索引、计时边界、质量规范和公开数据来源 |

## 在 PC 上跑第一张图

在 Ubuntu 或 WSL 从仓库根目录执行。需要 Git、Git LFS、CMake 3.20+、C/C++ 编译器和 Python 3.11+。

```sh
mkdir -p third_party
git clone https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
git -C third_party/llama.cpp checkout --detach 8642541b255bfb5dc39cd351a178be09013a55d6

GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/prithivMLmods/Xiaomi-OCR-0-GGUF models
git -C models lfs pull --include="Xiaomi-OCR-0.Q4_K_M.gguf,Xiaomi-OCR-0.mmproj-bf16.gguf"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DEDGEDOC_LLAMA_SOURCE="$PWD/third_party/llama.cpp" \
  -DGGML_NATIVE=ON -DGGML_CUDA=OFF
cmake --build build --target edgedoc_cli -j 4

./build/edgedoc_cli --model models/Xiaomi-OCR-0.Q4_K_M.gguf \
  --mmproj models/Xiaomi-OCR-0.mmproj-bf16.gguf \
  --prompt-file s1/ocr_prompt.txt --image s0/samples/zh-notice.png \
  --output-dir runs/first-page
```

结果保存在 `runs/first-page/page-1.md`，运行记录同目录见 `page-1.json`。板端实验需要 ARM64 工具链、对应驱动、运行库及转换后的模型。[板端版本和命令](s5/README.md)

## 文件与来源

仓库提供实验源码、三张自制文档、选取的计时记录和统计汇总。完整板端档案保存在本地。复现实验时可按固定版本获取运行库、权重和第三方样本，再将生成的数据放入脚本所需的实验目录。[实验与复现索引](docs/experiments.md) · [测试集索引](data/ocr-eval-mini/README.md) · [小米模型](https://github.com/xiaomi-research/Xiaomi-OCR-0) · [GGUF 转换](https://huggingface.co/prithivMLmods/Xiaomi-OCR-0-GGUF) · [RKNN](https://github.com/airockchip/rknn-toolkit2) · [RKLLM](https://github.com/airockchip/rknn-llm) · [MNN](https://github.com/alibaba/MNN)
