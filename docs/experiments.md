# EdgeDoc 实验索引

## 代码与结果

| 主题 | 实现和复现 | 统计与结论 |
| --- | --- | --- |
| PC 功能基线 | [C++ CLI](../src/edgedoc_cli.cpp) · [构建与验收](pc-baseline.md) | [S1 验收](../s1/results/pc-cpu-acceptance/acceptance.json) |
| NPU 上板与常驻 | [RKNN/RKLLM 转换](../s5/README.md) · [常驻 runner](../s5/npu-resident/README.md) | [CPU/NPU 对照](../s5/results/board-comparison-2026-11-23-ow5SEL/summary.json) · [常驻五页对照](../s5/results/board-resident-2026-11-24-1YZuKC/summary.json) |
| 异构流水线和 GPU 缩放 | [两槽流水线](../s5/hetero-pipeline/README.md) · [抗混叠缩放](../s5/hetero-pipeline/resampling.md) | [常驻与流水线](../s5/results/board-hetero-pipeline-2026-11-30-lnGD9Lc6/summary.json) · [缩放验证](../s5/results/board-resample-quality-2026-11-30-9XVNP3w6/summary.json) |
| 量化与 CPU Decode | [Q4 块大小](../s5/quantization/README.md) · [CPU Decode 内核](../s5/cpu-decode-prefetch/README.md) | [量化对照](../s5/results/board-quantization-2026-11-30-FgIWZjFH/summary.json) · [访存与 NEON 采样](../s5/results/board-cpu-q4-prefetch-2026-12-01-XsO9wIU4/summary.json) |
| GPU Decode | [设备端 Profile](../s5/gpu-decode-profile/README.md) · [OpenCL GEMV](../s5/gpu-decode-kernels/README.md) · [访存布局](../s5/gpu-decode-memory/README.md) · [MLP 融合](../s5/gpu-mlp-fusion/README.md) | [五页 CPU/GPU 对照](../s5/holdout-cpu-gpu/README.md) · [五页统计](../s5/results/board-holdout-cpu-gpu-2026-12-01-I5ckFdWD/summary.json) |
| 自适应区域规划 | [V3 规划与合并](../s6/README.md) · [V4/V5 对照](../s6/budget-aware-layout.md) | [V3 统计](../s6/results/board-layout-2026-12-01-WoenlES8/summary.json) · [V4 ABBA](../s6/results/s6-layout-budget-2026-12-01-KNyP5pu6/summary.json) · [V5 试跑](../s6/results/s6-layout-guarded-2026-12-01-9npoPQNi/summary.json) |
| 纵向采样与亮度增强 | [C++ 变体生成](../s6/image_variant.cpp) · [六页实验](../s6/final-preprocess.md) | [逐轮统计](../s6/results/s6-final-preprocess-2026-12-01-1OIPdfDO/summary.json) · [变体生效记录](../s6/results/s6-final-preprocess-2026-12-01-1OIPdfDO/variant/manifest.json) |
| 性能与质量验收 | [性能审计](s5-performance-audit.md) · [质量指标](ocr-quality-metrics-v1.md) · [计分核心](../s6/quality_metrics_v1.py) | [测试集来源与版本](../data/ocr-eval-mini/README.md) |

## 复现材料

从仓库根目录的 PC 快速开始可使用自制图片跑通流程。板端实验文档记录设备、依赖、模式、输入和测量边界。`s5/results/` 和 `s6/results/` 保存供阅读的统计摘要。公开摘要保留统计、运行状态、编号和校验值，完整实验档案的路径以原文件名记录。需要重新计算统计时，应先恢复或生成实验脚本需要的原始日志、图片和标注。[PC 快速开始](../README.md#在-pc-上跑第一张图)

预处理候选在六页开发样本上完成 ABBA 对照。后续推理实验使用固定视觉输入，审计 MNN 单行 Q4 GEMV 的 packed 权重、scale 与 zero-point，先验证数值等价，再测量算子耗时。[推理阶段衔接](../s6/final-preprocess.md#5-回到推理下一轮先审计真实-q4-packed-权重)
