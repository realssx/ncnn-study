# 逐层 profiling 初步结果（2026-12-23 CPU；2026-12-24 Vulkan 有效重测）

## 1. 方法与构建

- 使用 ncnn 自带的 `NCNN_BENCHMARK=ON` 构建（`D:\tools\ncnn-src\build-insight`，Vulkan-enabled、Release、Ninja/MSVC），把该构建链接到自研 `nninsight_runner` 的 profile 版本（`runner/build-profile`）。
- 每次 forward 由 ncnn 打印每层耗时：CPU 为 `ms`（`benchmark.cpp` 的 `benchmark(layer, bottom, top, start, end)`），Vulkan 为 GPU query timestamp `us`；输出被 `nninsight collect` 原样存到 `stderr.log`。
- 新解析器 `nninsight.profile`（CLI：`python -m nninsight profile-report --run-dir ... --out-dir ...`）用正则识别 `type name <value><unit> |`，按首层重复切分每次 forward；剔除 `runner_summary.warmup` 次 warmup，对剩余迭代取每层**中位数**，算 share 与层和，写入 `profile_layers.csv` 和 `profile_summary.json`。CPU口径 warmup=3/测量5次；2026-12-24 Vulkan有效重测统一 warmup=5/测量7次（原始12个blocks，剔除前5次）。
- **重要口径**：NCNN_BENCHMARK 构建有逐层计时开销，绝对数值不等同于正常构建的官方性能数据；这里只用于**相对归因**。端到端 NSUM 与层和之间的差值包含框架/extractor/内存分配/计时噪声，未强行归到某一层。

## 2. CPU 初步结果（threads=8，5 次测量，已剔除 3 次 warmup）

| 模型 | 每层数/次 | 层和（每层中位数之和） | 端到端 NSUM mean | 层和/e2e | Top 热点（中位数、占层和） |
|---|---:|---:|---:|---:|---|
| resnet18 | 49 | 13.46 ms | 16.2134 ms | 83.0% | conv1 2.31 ms / 17.2%；res5a_branch2b、res5b_branch2a、res5b_branch2b 各 0.87 ms / 6.5%；res3a_branch2a 0.84 ms / 6.2% |
| vgg16 | 22 | 88.01 ms | 89.6426 ms | 98.2% | conv1_2 19.57 ms / 22.2%；fc6 9.43 ms / 10.7%；conv2_2 9.41 ms / 10.7%；conv1_1 6.28 ms / 7.1%；conv2_1 6.13 ms / 7.0% |

- resnet18 中首层 conv1 仍占 17.2%（warmup 剔除后由原 warmup=0 的 25.6% 下降），说明逐层计时/分配仍有首层效应；但后续残差块的多层卷积共同构成主要耗时，不能只看一层。
- vgg16 的层和几乎等于端到端（98.2%），热点为早期卷积 conv1_2 和全连接 fc6；CPU上支持围绕"哪类层/哪种算子"做瓶颈讨论与优化候选。GPU/Vulkan 有效重测见第3节（热点与CPU不同：vgg16 GPU侧 fc6 占比约40%）。
- 数据：原始 run `results/v2/20261223-prof2-resnet18-cpu`、`20261223-prof2-vgg16-cpu`；派生 `results/v2/analysis/profiling-resnet18-cpu/profile_layers.csv|profile_summary.json`、`profiling-vgg16-cpu/...`。更早的 warmup=0 run（`20261223-prof-resnet18-cpu`、`20261223-prof-vgg16-cpu`）保留作对照。

## 3. Vulkan 有效重测（2026-12-24，外部负载停止后）

**前置条件**：12:23:53 GPU 到63°C、util0、2.69W、0x1 idle；用户完全退出 cloudmusic 等占用后，先确认安静冷却再测。两条主数据（r2）统一 warmup=5/loops=7，collect记录telemetry/manifest；r1 warmup=3/loops=5保留作复测/长尾。

| 模型 | 每层数/次 | 测量次数 | 层和（中位数） | 端到端 NSUM mean / p50 | 层和/mean | Top热点（中位数/share） |
|---|---:|---:|---:|---:|---:|---|
| resnet18 · Vulkan r2 | 49 | 7 | **0.72139 ms** | **1.4673 / 1.4650 ms**（SD0.0158, max1.4920） | **49.16%** | res5b_branch2a 0.06144ms/8.52%；res5b_branch2b 0.06042/8.38%；res5a_branch2b 0.05837/8.09%；res5a_branch2a 0.04506/6.25%；conv1 0.04294/5.95% |
| vgg16 · Vulkan r2 | 22 | 7 | **2.46846 ms** | **3.0847 / 3.0940 ms**（SD0.0784, max3.1950） | **80.02%** | fc6 0.98611ms/39.95%；conv1_2 0.19798/8.02%；fc7 0.15974/6.47%；conv4_2 0.13722/5.56%；conv4_3 0.12902/5.23% |

- 起温/峰值：resnet18 r2 起温60°C、peak62°C、功耗max15.77W；vgg16 r2 起温61°C、peak63°C、功耗max25.33W；无0x20，符合冷/空闲起测。
- **GPU热点与CPU不同**：resnet18 的Vulkan GPU时间分散在后段残差卷积（res5a/res5b各分支共约31%层和），conv1只5.95%（CPU是conv1 17.2%）；vgg16 GPU时间最大头是 fc6（约40%），其次conv1_2 8.02%（CPU热点是conv1_2 22.2%、fc6 10.7%）。说明“哪层最贵”依赖后端/执行路径，不能把CPU热点直接推到GPU优化；但仅插桩下相对归因。
- **覆盖率解释**：Vulkan层时间来自GPU query timestamps，NSUM端到端还包含提交/队列/同步/CPU侧调度等，所以层和/mean仅49.16%（resnet18）与80.02%（vgg16），低于CPU；不能把余下差值强行归到某层，也不能与正式无插桩性能混用。Vulkan的覆盖率与CPU不可直接比，因为GPU层计时器/异步提交语义不同。
- **vgg16 r1长尾证据**：r1（warmup3/loops5，起温62°C/peak64°C）NSUM mean6.7834ms、p50 3.09ms、max21.419ms、SD8.1824；7个有效forward的层和均2.46–2.70ms（中位2.50304ms），没有任何单层异常——长尾在端到端host提交/同步侧，不在GPU层时间内。故主表使用r2；r1保留为长尾证据（用p50看层和覆盖约81%）。
- **resnet18 r1复测**：warmup3/loops5，mean1.6150/p50 1.5980/SD0.1114；层和0.71828ms/覆盖44.48%，与r2方向一致，作为复测保留。
- 原始run：`results/v2/20261224-prof-resnet18-vulkan-r2`、`20261224-prof-vgg16-vulkan-r2`（主数据）、`...-vulkan`（r1复测/长尾）；派生：`results/v2/analysis/profiling-{resnet18,vgg16}-vulkan-r2/`、`profiling-{resnet18,vgg16}-vulkan/`。`verify_results.py`已加入断言。

## 4. Vulkan profiling 污染反例（历史，不纳入结论）

`results/v2/20261223-prof-resnet18-vulkan` 已被标记 REJECTED：开跑首条遥测已是86°C、0x20已激活（桌面/浏览器等外部 GPU 负载；非我们 runner 残留）；且 warmup=0 把 shader/pipeline 初始化算进计时，NSUM mean 13.674ms（min3.147/max31.857）而 Vulkan GPU timestamp 层和仅0.638ms（4.67%）。不能用作层归因。该run仍保留作为反例；2026-12-24在冷却空闲条件下已另做有效重测（见第3节）。

## 5. 后续（2026-12-24更新）

1. 已补 resnet18/vgg16 Vulkan 有效逐层；下一步若GPU窗口允许，可把 hot layer 与冷/热稳态差异做进一步联合分析（当前只单次冷却状态，未做热稳态逐层）。
2. 将Vulkan有效结果同步到HTML报告、README、docs/08/09/14与答辩PPT/视频（注意旧视频草稿仍按12-23快照，需更新/重导出）。
3. 更新报告/答辩图表时明确标注 NCNN_BENCHMARK 构建、CPU warmup3/5次、Vulkan warmup5/7次与“仅相对归因”口径。
