# 逐层 profiling 初步结果（2026-12-23）

## 1. 方法与构建

- 使用 ncnn 自带的 `NCNN_BENCHMARK=ON` 构建（`D:\tools\ncnn-src\build-insight`，Vulkan-enabled、Release、Ninja/MSVC），把该构建链接到自研 `nninsight_runner` 的 profile 版本（`runner/build-profile`）。
- 每次 forward 由 ncnn 打印每层耗时：CPU 为 `ms`（`benchmark.cpp` 的 `benchmark(layer, bottom, top, start, end)`），Vulkan 为 GPU query timestamp `us`；输出被 `nninsight collect` 原样存到 `stderr.log`。
- 新解析器 `nninsight.profile`（CLI：`python -m nninsight profile-report --run-dir ... --out-dir ...`）用正则识别 `type name <value><unit> |`，按首层重复切分每次 forward；剔除 `runner_summary.warmup` 次 warmup（本次 warmup=3），对剩余 5 次迭代取每层**中位数**，算 share 与层和，写入 `profile_layers.csv` 和 `profile_summary.json`。
- **重要口径**：NCNN_BENCHMARK 构建有逐层计时开销，绝对数值不等同于正常构建的官方性能数据；这里只用于**相对归因**。端到端 NSUM 与层和之间的差值包含框架/extractor/内存分配/计时噪声，未强行归到某一层。

## 2. CPU 初步结果（threads=8，5 次测量，已剔除 3 次 warmup）

| 模型 | 每层数/次 | 层和（每层中位数之和） | 端到端 NSUM mean | 层和/e2e | Top 热点（中位数、占层和） |
|---|---:|---:|---:|---:|---|
| resnet18 | 49 | 13.46 ms | 16.2134 ms | 83.0% | conv1 2.31 ms / 17.2%；res5a_branch2b、res5b_branch2a、res5b_branch2b 各 0.87 ms / 6.5%；res3a_branch2a 0.84 ms / 6.2% |
| vgg16 | 22 | 88.01 ms | 89.6426 ms | 98.2% | conv1_2 19.57 ms / 22.2%；fc6 9.43 ms / 10.7%；conv2_2 9.41 ms / 10.7%；conv1_1 6.28 ms / 7.1%；conv2_1 6.13 ms / 7.0% |

- resnet18 中首层 conv1 仍占 17.2%（warmup 剔除后由原 warmup=0 的 25.6% 下降），说明逐层计时/分配仍有首层效应；但后续残差块的多层卷积共同构成主要耗时，不能只看一层。
- vgg16 的层和几乎等于端到端（98.2%），热点为早期卷积 conv1_2 和全连接 fc6；支持后续围绕"哪类层/哪种算子"做瓶颈讨论与优化候选，但当前只测 CPU，不能推到 GPU。
- 数据：原始 run `results/v2/20261223-prof2-resnet18-cpu`、`20261223-prof2-vgg16-cpu`；派生 `results/v2/analysis/profiling-resnet18-cpu/profile_layers.csv|profile_summary.json`、`profiling-vgg16-cpu/...`。更早的 warmup=0 run（`20261223-prof-resnet18-cpu`、`20261223-prof-vgg16-cpu`）保留作对照。

## 3. Vulkan profiling 污染反例（不纳入结论）

`results/v2/20261223-prof-resnet18-vulkan` 已被标记 REJECTED：开跑首条遥测已是86°C、0x20已激活（桌面/浏览器等外部 GPU 负载；非我们 runner 残留）；且 warmup=0 把 shader/pipeline 初始化算进计时，NSUM mean 13.674ms（min3.147/max31.857）而 Vulkan GPU timestamp 层和仅0.638ms（4.67%）。不能用作层归因。Vulkan profiling 需要等 GPU 真正空闲冷却（检查起温和0x20）、使用 warmup>=3/loops>=5 后重测；不能为凑结果把污染数据写进结论。

## 4. 下一步

1. 在 GPU 冷却且无外部负载时，对 resnet18/vgg16（以及后续 qwen3_0.6b 若工具可得）做 Vulkan 逐层 profiling，与 CPU 热点对比；
2. 对热点层做类型/算子级汇总，并与 B 线冷热稳态差异结合：热稳态变慢的14.62%究竟来自哪些层/算子的时钟下降或带宽变化；
3. 更新报告/答辩图表时明确标注 NCNN_BENCHMARK 构建与 warmup=3、5次测量的口径。
