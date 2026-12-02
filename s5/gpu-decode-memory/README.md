# S5：Q4 Decode 访存索引与 Workgroup 调优

2026-12-01，在前一轮 [GPU Group GEMV 优化](../gpu-decode-kernels/README.md) 的基础上继续优化。基线为隔离构建的 Group 版 MNN（并非 11 月 28 日 CPU、原版 GPU 或 RKLLM）。仍使用固定 MNN 提交 `d407447ed56c4121a11ccbd266dc184ca1ead0c2`、原模型、Q4/64 权重、448×448 图像、原 Prompt 和 greedy 采样。板端系统为鲁班猫 4 RK3588S / Debian 11 eMMC。没有刷机、修改频率/温控、复量化、重排持久化模型、改动默认运行库。

## 1. 问题与新实现

真实线性层以 1×1 Convolution 形式交给 MNN；低内存 OpenCL 单行 GEMV 由 `source/backend/opencl/execution/buffer/ConvBufLowMemoryExecution.cpp::tuneGemvLowMemory` 选择局部尺寸，然后执行 `source/backend/opencl/execution/cl/gemv_conv1x1_buf.cl::gemv_conv_c8_buf`。Q4 模式每个 j 索引载入 16 字节，即 4 个输入与 8 个输出的 32 个权重。

原 Group 实现：每个线程负责量化组内连续 16 个输入，连续 4 个 j。量化组共有 64 个输入，即 16 个 j。以同一量化组为例：

```text
                 t=0  t=1  t=2  t=3
Group lane 0       0    1    2    3
Group lane 1       4    5    6    7
Group lane 2       8    9   10   11
Group lane 3      12   13   14   15

Stripe16 lane 0    0    4    8   12
Stripe16 lane 1    1    5    9   13
Stripe16 lane 2    2    6   10   14
Stripe16 lane 3    3    7   11   15
```

当相邻 lane 同时执行 t=0 时，Group 的每个相邻线程起始地址相差 64 字节，而 Stripe16 在该组内是 16 字节；Stripe8 则把一个 64 输入组分给 8 个 lane，每 lane 处理两次 j（8 输入），地址起点连续 8 个 j。所有 lane 合起来覆盖原组中的全部权重，不改打包权重和 scale/offset 布局。Group 的 FP32 dotq/xsum 融合公式不变，但由于任务分配改变，浮点累加顺序会改变。

```cpp
// Stripe16 的关键索引，Stripe8 只改变 lanes_per_block 与 t 上限
const int block = chunk / 4;
const int j0 = block * 16 + chunk % 4;
for (int t = 0; t < 4; ++t) {
    int j = j0 + t * 4;
    // vload16(j, weight + weight_offset), 读取原来的压缩权重
}
```

这是一项**访存索引/访问局部性优化**，不是重新打包模型。它的目标是改善相邻线程读取地址的连续性，但实际总线事务数、DDR 读取量及缓存命中率尚未测得，不能把地址模式直接等同于硬件访存改善百分比。

## 2. 真实数据与试验设计

- [prepare_head.py](prepare_head.py)：复用 11 月 26 日已有的真实 Q4/64 `lm_head.mnn` 和权重（1024→248320），验证原始 SHA256；从相同 BF16 模型生成两枚 greedy Token，捕获第一枚 token 550 后的下一次前向输入 `[1,1,1024]`，独立按块解包计算 Q4 参考，argmax 220。只新保存 4096 字节激活与约 1 MB 参考输出，避免重复保存 143 MB 词表权重。其他四个线性层复用上轮真实 BF16 Decode 激活和精确 MNN Q4 权重。
- [build_candidates.py](build_candidates.py)：复用原独立 Release 复链接流程，更改 OpenCL 源和 program MD5，原库不变；Profiling 版与普通版分别链接。Stripe16、Stripe8 均在原生 MNN Kernel 工作。
- [run_probe.sh](run_probe.sh)：五个真实层，三种方案，各两轮反序，5 次预热、5 次计时。设备 Event START→END，不使用 Host 提交时间。正常权重读取和输出，使用独立 per-mode Cache。
- [cache_policy.py](cache_policy.py)：从固定版 FlatBuffers CLCache 解析实际 autotune 条目，原始 `timeCost` 是 MNN 的设备 Event 微秒记录。该版本调优每个 WGS 只有一次 Event，冷态频率/缓存会干扰选择；通过在**新副本**中的该形状的 costs 设置显式 synthetic override 强制 native executor 的 min-cost 分支选择指定 WGS。原缓存与真实原始 costs 保留，synthetic cost 不参与性能统计。
- [run_wgs.sh](run_wgs.sh)：三种方案 × WGS 8、16、32、64、128、256 × 两轮反序，在真实 248320 词表上，每次 30 次预热、10 次计时。新 bench 仅改上轮 C++ 的 warmup 和 trace repeats；其余流程一致。所有计时使用设备 Event。
- [summarize_probe.py](summarize_probe.py)、[summarize_wgs.py](summarize_wgs.py)：从 raw events、输出 floats 重算。相对 L2 < 1%、头部 argmax 一致，两个匹配轮次均优于对照且汇总中位数至少减少 3% 才选择该优化。Gate/Up 相同形状，要求两者共同通过才使用同一个 shape policy。

首次调用 probe wrapper 时遗漏 runs 父目录，在推理开始前报 FileNotFoundError；已补 mkdir，未将它计入任何数据。

## 3. 真机独立算子诊断

| Layer | Group Event / ms | Stripe16 | Stripe8 |
| --- | ---: | ---: | ---: |
| lm_head | 16.0256 | 17.7386 | 17.2301 |
| QKV | 0.6565 | 0.5226 | 0.5454 |
| Gate | 0.4104 | 0.3217 | 0.3418 |
| Up | 0.4124 | 0.3266 | 0.3426 |
| Down | 0.3632 | 0.3145 | 0.3488 |

单算子中 Stripe16 的 QKV、Gate、Up、Down Event 中位数分别下降约 20.4%、21.6%、20.8%、13.4%。头部第一次 probe 的 warmup 较短、GPU DVFS 未锁定，不能将 16–17 ms 直接拿去与整模型 6–8 ms 的头部 Event 相比较，因此额外扫描真实 WGS。

30 次预热、两轮各 10 次 Event 的 lm_head 扫描：

| WGS | Group / ms | Stripe16 / ms | Stripe8 / ms |
| ---: | ---: | ---: | ---: |
| 8 | 16.355 | 8.714 | 9.023 |
| 16 | 14.082 | 7.840 | 7.603 |
| 32 | 11.959 | 7.462 | 6.912 |
| 64 | 7.511 | 7.110 | 6.264 |
| 128 | 10.354 | 10.094 | 8.763 |
| 256 | 18.430 | 18.811 | 15.756 |

注意：Group 的 32-thread 两轮中位数分别约 7.20 / 16.69 ms，Stripe8 的 64-thread 两轮约 8.46 / 6.26 ms，存在较大跨轮波动，不能简单选择最低合并中位数。按预定规则选 Stripe8 + WGS32（两轮分别 6.906 / 6.916 ms），全词表输出对独立 Q4 参考相对 L2 为 0.0363%，对原 Group 为 0.0478%，argmax 均为 220。

最终 shape policy：1024→248320 使用 Stripe8；1024→6144、1024→3584、3584→1024 使用 Stripe16；其余 Q4/64 原 Group fallback；不改 batch/Prefill 核函数处理。确认实际整模型性能前，不默认部署。

## 4. 完整模型设备诊断

通过原整页 Runner 的 `--profile-gpu`，同一中文通知的 98 个 Decode 步均采集到有效 OpenCL Event，每版 66,836 个 Event。分组按图算子名称匹配。以下为每步 Event duration 分类求和后取中位数，各分类中位数未必精确加总为总项。

| 类别 | 上轮 Group / ms | Selected / ms | 变化 |
| --- | ---: | ---: | ---: |
| QKV | 3.830 | 3.129 | −18.3% |
| Gate | 3.778 | 3.051 | −19.2% |
| Up | 3.329 | 2.597 | −22.0% |
| Down | 2.929 | 2.588 | −11.6% |
| lm_head | 6.761 | 6.480 | −4.2% |
| 其他 GEMV | 5.041 | 5.185 | +2.9% |
| 其他 GPU 命令 | 8.627 | 8.563 | −0.7% |
| **全部 Event 累计** | **34.292** | **31.590** | **−7.88%** |

在全模型中小/中宽矩阵的收益得到验证；lm_head 改善幅度要远低于短时独立 sweep 相对于波动的 Group/WGS32 基线的差距。这是同原模型真实调度下的诊断，不等同于整次 Decode wall time。两个 Profiling 过程均生成 98 个内容 Token、与 Group Token 序列及正文相同，最高采样 SoC 温度 43.461 °C，打开 Mali FD 的频率轮询样本主要落在 1 GHz。

## 5. 未插桩完整 OCR ABBA 复测

使用正常 Release 版库、活体 RKNN 编码、候选自己的已编译缓存副本，选择上述 shape/WGS policy。首次执行用于编译/调优筛查，与同页原 Group 输出及特征逐字节一致，不计入正式性能。两张开发页各按 Group → Selected → Selected → Group 运行，保留两轮实际数据。

| 指标（两轮中位数） | 中文通知 Group | 中文通知 Selected | 中英混合 Group | 中英混合 Selected |
| --- | ---: | ---: | ---: | ---: |
| 内容 Token | 98 | 98 | 326 | 326 |
| Prefill / ms | 2053.238 | 2066.336 | 2508.866 | 2182.791 |
| Decode / ms | 3909.807 | 3923.185 | 12790.392 | 11867.794 |
| Decode ms/内容 Token | 39.896 | 40.032 | 39.234 | 36.404 |
| 内容 Token / Decode s | 25.07 | 24.98 | 25.49 | 27.47 |
| Decode 变化 | — | **+0.34%** | — | **−7.21%** |
| 语言 request / s | 6.081 | 6.111 | 15.672 | 14.439 |
| 进程墙钟 / s | 9.055 | 8.668 | 18.526 | 17.061 |
| 墙钟变化 | — | **−4.27%** | — | **−7.91%** |

原始 Decode 两轮（毫秒）：

- 中文 Group 4002.29 / 3817.33，Selected 4172.97 / 3673.39；一慢一快，不能宣称短页 Decode 改善。
- 混合 Group 12816.66 / 12764.12，Selected 11245.63 / 12489.96；两轮均下降，但收益幅度有波动。
- 全部正文、Token ID（含停止 Token）及 RKNN 特征逐字节一致，均以 EOG 自然结束。观察到峰值 RSS 约 672 MiB，最高采样 SoC 温度 44.384 °C；GPU 没有锁定频率。两页均属于开发集，不能当作完整泛化验证。

**结论：** Selected 是更有希望的 GPU 实验候选，长页 Decode 和两页完整进程中位数有实测收益。短页 Decode 持平，设备累计执行时间与应用墙钟之间仍有差距；未进行同轮 CPU/NPU 对照，不能宣称已超过 CPU/NPU。也没有测到直接 DDR 硬件事务，不能把 Event 节省百分比写成带宽提升百分比。原部署继续保留，synthetic cache 只用于可复现实验，不作为生产自动调优记录。

## 6. 归档与复现

板端所有普通文件共 803 项经 SHA256 检查通过，板端目录和 PC 归档独立记录。PC 另外保存 Release 链接日志、生成 Kernel、修改 Diff 及原始代码；原始共享模型和小层 fixture 在前一阶段归档中，未重复打包。验证脚本重新解析了全部 36 个 WGS sweep 与 5 个完整候选运行写回的缓存（共 41 个），确认强制测试选择未失效。校验的是 min-cost 选择所需的缓存条目，而不把 synthetic cost 视为真实性能测量。

- [完整重算摘要](../results/board-gpu-decode-memory-2026-12-01-QJU7S4VT/summary.json)
- [候选真实源码 Diff](../results/board-gpu-decode-memory-2026-12-01-QJU7S4VT/build-evidence/normal-selected/group/kernel.diff)
- [WGS 扫描结果与选择规则](../results/board-gpu-decode-memory-2026-12-01-QJU7S4VT/selection.json)
- [写回缓存核验](../results/board-gpu-decode-memory-2026-12-01-QJU7S4VT/cache-verification.json)
- 板端环境与原文件 SHA256（本地档案 `../results/board-gpu-decode-memory-2026-12-01-QJU7S4VT/provenance/shared-artifacts.sha256`）

在项目根目录的 WSL Python 中，无需重新执行模型即可重算：

```bash
archive=s5/results/board-gpu-decode-memory-2026-12-01-QJU7S4VT
prior=s5/results/board-gpu-decode-kernels-2026-12-01-cDP9ud8W
(cd "$archive" && sha256sum --quiet -c SHA256SUMS)
python3 -B s5/gpu-decode-memory/summarize_probe.py "$archive" "$prior/fixtures"
python3 -B s5/gpu-decode-memory/summarize_wgs.py "$archive"
python3 -B s5/gpu-decode-memory/summarize_full.py "$archive"
```

如果需要重新构建，使用已验证 MNN ARM64 构建目录和固定提交：

```bash
python3 -B s5/gpu-decode-memory/build_candidates.py MNN_SOURCE ORIGINAL_RELEASE_BUILD NEW_OUTPUT \
    --variant selected --selection "$archive/selection.json"
```

候选普通库 SHA256: `60c987af6064e29d366e01d27b4ad00c5b433c5d35b1443d933d12bef7b32e40`。Profiling 必须使用单独构建的插桩库，不将其墙钟视为正式部署结果。前一轮 Group 及原 MNN 模型权重 SHA 参见 `provenance/shared-artifacts.sha256`。

## 7. 下一阶段

实际模型中 Gate 与 Up 使用同一个输入向量、权重矩阵形状相同，可研究是否共享输入读入/量化组统计或融合部分计算与后续激活，减少中间张量写回和算子调度次数。这需要跟现 MNN 图执行与内存生命周期结合验证，不是把两个独立 microbench 的节省直接相加。继续对 QKV/MLP 做稳定 Workgroup、低寄存器压力调优，并在真实 OCR 较长输出、保留样本、多轮/随机顺序下复测。最后再把确认的 WGS 选择做成显式按形状策略（而非 synthetic cache），作为可维护的工程实现。
