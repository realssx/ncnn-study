# nninsight · ncnn 热稳态评测与配置选型系统

**热约束下消费级笔记本 ncnn 多后端推理的热稳态评测与配置选型系统**

> 开源作品赛项目（2027 春季报名以官方通知为准；**当前未报名、未获奖、非最终提交版**）。数据快照：2026-12-23。仓库以 MIT 许可发布，核心依赖 ncnn (BSD-3-Clause)。
>
> 一句话：同一个 vgg16 Vulkan 配置，冷机均值 **2.77392ms**、热稳态 **3.17942ms**，差 **+14.62%**。我们不止量这个差，还把测量协议、遥测证据、逐层归因、int8 精度与不虚构推荐的选型引擎串成可复算工具链。

## 1. 项目定位

消费级笔记本上的推理性能随温度/功耗/频率变化。只看冷机一次跑分可能选错配置；只看温度/单一事件位又可能把机制说错。**nninsight** 是面向 ncnn 的评测与选型工作台（CLI 优先，附自包含 HTML 报告）：

- **协议化测量**：冷机（clock-settled）/热稳态窗口、1Hz GPU 遥测、89°C 软件守护、失败/污染 run 保留并标注；
- **逐层归因**：NCNN_BENCHMARK 构建 + 解析器（CPU ms / Vulkan us、warmup 剔除、中位数 share、层和/端到端覆盖率；仅相对归因）；
- **精度评测**：不依赖 PyTorch 的 ncnn_llm C++ 评测——qwen3_0.6b fp32 vs int8_block64 的 PPL（两语料）、两套独立20题任务准确率、3条 greedy 生成样例；
- **证据门控选型**：`nninsight.evidence` 从 manifest/telemetry/PPL/task 自动建证据包 → `advise` 做状态/重复数门控、延迟/温度/PPL 硬约束、Pareto、偏好排序；**缺证据不补数，单候选不强推**。

## 2. 当前真实结果（快照 2026-12-23）

### 2.1 热稳态：vgg16 Vulkan 冷机 vs 热稳态（5+5）

| 组 | 各 run 均值（ms） | 组均值 ms | SD ms | CV | 范围 ms |
|---|---|---:|---:|---:|---:|
| 冷机（warmup300/loops500） | 2.7711, 2.8745, 2.7219, 2.7299, 2.7722 | **2.77392** | 0.06077 | 2.19% | 2.7219–2.8745 |
| 热稳态（warmup10+soak120s+measure60s） | 3.2521, 2.9947, 2.9696, 3.3026, 3.3781 | **3.17942** | 0.18579 | 5.84% | 2.9696–3.3781 |

热稳态均值高 **+0.40550ms（+14.62%）**；5条稳态均值全部高于5条冷机最大值（样本完全分离）。稳态末60s温度均值 86.26–86.79°C、功耗 58.57–62.95W、图形时钟 2318.95–2494.21MHz；`0x20`（SW Thermal Slowdown）首次 81.97–108.52s（在warmup内），5/5出现。冷机末温约70–71°C、无0x20。证据：[`results/v2/analysis/vgg16-vk-thermal-comparison.md`](results/v2/analysis/vgg16-vk-thermal-comparison.md)、[`vgg16-vk-steady-telemetry.svg`](results/v2/analysis/vgg16-vk-steady-telemetry.svg)（5条稳态遥测曲线）。

### 2.2 反例与边界：resnet18完整5+5（fp32/int8）、Vulkan profiling 有效重测

- **resnet18 Vulkan fp32 已补全5冷+5稳态（2026-12-24新增2冷+2稳态）**：冷机 **1.07910ms**（SD0.05955/CV5.52%）→稳态 **1.21542ms**（SD0.08581/CV7.06%），均值 **+0.13632ms/+12.63%**，run级p50 +14.49%（0.994→1.138ms）；**5条稳态仍全部无0x20**（末60s温度约81.14–84.53°C、42.42–47.75W、利用率约59–64%）；一条旧稳态含138.46ms长尾。**重要修正：补数后稳态最小值1.1183<冷机最大值1.1407，原3+3“完全分离”不再成立、CV增大；均值仍更高但分布重叠，机制未定，不能把vgg16的0x20因果外推。**
- **resnet18_int8 Vulkan 也完成5冷+5稳态（2026-12-24新测，ncnn内嵌模型）**：冷机 **1.28628ms**（SD0.02928/CV2.28%）→稳态 **1.40442ms**（SD0.00827/CV0.59%），均值 **+0.11814ms/+9.18%**，p50 +9.81%；稳态末60s温度82.09–82.84°C、功耗42.19–42.53W、时钟2670MHz、**全无0x20**。**它比fp32稳态1.21542ms慢约15.55%（冷机也慢约19.2%）——此模型/RTX4060 Vulkan配置上int8没有速度收益；resnet18任务精度未测。**
- **Vulkan profiling 2026-12-23污染尝试已 REJECTED**：开跑首条遥测已86°C/0x20且外部GPU进程占用；warmup=0把shader/管线初始化计入（NSUM13.674ms vs GPU层和0.638ms=4.7%）。原始run保留作反例，不用作归因；**2026-12-24已另做有效重测（见2.3）**。

### 2.3 CPU 重复性与逐层热点（CPU + Vulkan有效重测）

- CPU threads=8，benchncnn 35模型×5次：loop2 的 CV 中位6.51%/max25.22%，9/35>10%；loop10 中位4.68%/max9.82%，15/35>5%、0/35>10%。短loop只适合冒烟；差异在噪声内不得宣称更快。
- CPU逐层 profiling（NCNN_BENCHMARK构建，warmup3/测量5次取中位数）：resnet18 49层/次，层和13.46ms/端到端16.2134ms（83.0%），热点 conv1 17.2%、残差卷积各约6.5%；vgg16 22层/次，88.01ms/89.6426ms（98.2%），热点 conv1_2 22.2%、fc6 10.7%、conv2_2 10.7%。仅相对归因，绝对值≠正式性能。见 [`docs/06-逐层profiling初步.md`](docs/06-逐层profiling初步.md)。
- **Vulkan有效重测（2026-12-24，用户关闭占用后 GPU 63°C/2.69W/0x1 idle，起温60–62°C、peak≤64°C，无热降频；统一 warmup5/测量7次取每层中位数）**：resnet18 r2 49层/次，层和 **0.72139ms** / NSUM mean **1.4673ms**（p50 1.4650、SD0.0158、max1.4920）→ 覆盖 **49.16%**；GPU热点 res5b_branch2a 8.52%、res5b_branch2b 8.38%、res5a_branch2b 8.09%、res5a_branch2a 6.25%、conv1 5.95%。vgg16 r2 22层/次，层和 **2.46846ms** / mean **3.0847ms**（p50 3.0940、SD0.0784、max3.1950）→ 覆盖 **80.02%**；GPU热点 fc6 39.95%、conv1_2 8.02%、fc7 6.47%、conv4_2 5.56%、conv4_3 5.23%。GPU热点与CPU不同（resnet18后段残差卷积为主，vgg16 GPU侧fc6最大）；Vulkan覆盖率低于CPU体现提交/同步等端到端开销，仍仅插桩相对归因。vgg16 r1（warmup3/5）出现一次21.419ms端到端host长尾：mean6.7834、p50 3.09，7个层块和2.46–2.70ms无单层异常，保留为长尾证据、主表用r2；resnet18 r1与r2方向一致作为复测。

### 2.4 qwen3_0.6b fp32 vs int8_block64 精度（CPU-only，小样本 pilot）

实际int8：`weight_block_quant bits=8 block_size=64 minmax quantized_parts=[decoder]`（非 benchmark 的 int8g32/int8g128；decoder bin 840.25→446.50MiB，embed_token 两者296.75MiB）。

| 指标 | fp32 | int8_block64 | 差值/解读 |
|---|---|---|---|
| PPL v1 348tok，seq512 | 68.833029 | 69.207260 | +0.5437%；seq128 93.375107→93.289075（−0.0921%），方向翻转 |
| PPL v2 738tok，seq512 | 48.706732 | 49.166922 | **+0.9448%**，两窗均略高 |
| PPL v2 738tok，seq256 | 51.804329 | 52.255171 | **+0.8703%**，三窗全部略高 |
| 任务准确率 v1（20题） | 13/20=65.0% | 15/20=75.0% | +10pp，McNemar p=0.5 |
| 任务准确率 v2（独立新20题） | 13/20=65.0% | 12/20=60.0% | int8少对1题（−5pp），p=1.0 |
| 任务准确率合并40题 | 26/40=65.0% | 27/40=67.5% | **+2.5pp（仅多1题），p=1.0不显著**；Wilson区间大幅重叠 |
| 3条greedy生成样例 | Paris、391答对；中文解释 | 前2条答案完全一致 | 第3条语义同措辞异；仅定性，不是准确率基准 |

**结论边界**：v2 PPL 显示 int8 有很小但方向一致的代价（约+0.9%），v1 小语料方向翻转；任务准确率方向随题集翻转、合并40题仅差1题不显著；生成样例仅3条。**不能宣称 int8 无损，也不能宣称更准/显著变差。** 见 [`accuracy/README.md`](accuracy/README.md)、[`qwen3-int8-ppl-v2-pilot.md`](results/v2/analysis/qwen3-int8-ppl-v2-pilot.md)、[`qwen3-task-accuracy-v2-pilot.md`](results/v2/analysis/qwen3-task-accuracy-v2-pilot.md)、[`qwen3-generation-pilot.md`](results/v2/analysis/qwen3-generation-pilot.md)。

### 2.5 热感知 advisor：首个真实比较型推荐（仅性能/热，accuracy未测）

证据包 `evidence/evidence_pack_v1.json`（通用 ingest + wishlist）当前8候选：`vgg16/vulkan/fp32/t8` valid n5；`resnet18/vulkan/fp32/t8` valid n5；新增 `resnet18/vulkan/int8/t8` valid n5（`_int8`模型名自动规范为同模型+precision=int8）；qwen3 有PPL/任务但无稳态速度（pending），CPU/其他未测项 pending。

- vgg16 约束 lat≤3.5ms、temp≤88°C、n≥5 → `status=single_valid_option_only`、`recommended=null`；仅列唯一实测选项，pending CPU fp32/Vulkan int8。
- **resnet18 约束 lat≤2ms、temp≤86°C、n≥5、balanced → `status=recommendation_available`、`recommended=resnet18/vulkan/fp32/t8`**；frontier={fp32 p50 1.138ms/峰值84.53°C，int8 p50 1.3248/峰值82.84°C}；fp32更快、int8峰值略低，互不支配；balanced分数0.7295 vs0.7940。两个都是valid n5。**输出 `evidence_warnings=accuracy_not_measured_for_compared_precisions`：推荐仅基于延迟/热行为，resnet18精度未测，不能称整体准确率最优。** 结果文件 `results/v2/analysis/advisor_demo_resnet18_fp32_vs_int8_real.json`；注意int8在该Vulkan配置上没有速度收益。
- qwen3 约束 PPL退化≤1%、n≥5 → `status=insufficient_evidence`、`recommended=null`（主证据delta+0.9448%在预算内，但缺热稳态速度/热证据）。
- 合成fixture只用于测试多候选算法路径（fast_hot vs slow_cool等），**不是实测结果**。

## 3. 快速开始 / 离线一键演示

依赖 Python 3（标准库即可运行采集/分析/选型/报告；精度评测另需本地构建的 `accuracy/ppl_eval.exe` 等，见 accuracy/README）。无需GPU/联网即可重放已提交证据：

```powershell
cd <repo>
python -m unittest discover -s tests -p "test_nninsight.py"     # 17 tests OK（截至快照）
python scripts/verify_results.py     # 120项关键数字/状态自检（当前快照）；ALL CHECKS PASSED
python scripts/demo_offline.py     # 重建证据包(8候选)+三个真实advisor输出+HTML报告；秒级、无需GPU/联网
python scripts/advisor_sensitivity_real.py     # 真实resnet18 fp32/int8：四偏好/温度/延迟约束敏感性
python scripts/thermal_permutation_bootstrap.py     # 三组冷/热及跨配置int8−fp32：精确置换252+bootstrap20000
# 打开：results/v2/analysis/nninsight_report.html（自包含，13张表+内嵌SVG）
```

直接跑 CLI：

```powershell
python -m nninsight advise --evidence evidence/evidence_pack_v1.json --model vgg16 --latency-max-ms 3.5 --temp-max-c 88 --min-runs 5
python -m nninsight advise --evidence evidence/evidence_pack_v1.json --model qwen3_0.6b --ppl-max-pct 1.0 --min-runs 5 --preference accurate
python -m nninsight report --root . --out results/v2/analysis/nninsight_report.html
```

采集新数据（需要可用 GPU；当前环境GPU被外部负载占用时不运行）：

```powershell
python -m nninsight doctor
python -m nninsight collect --outdir results/v2 --run-id <id> --interval 1.0 --max-temp-c 89 -- <command>
python -m nninsight parse --run-dir results/v2/<id>
python -m nninsight analyze --out-prefix results/v2/analysis/<name> --run-dir ... 
python -m nninsight profile-report --run-dir results/v2/<profile-run> --out-dir results/v2/analysis/<name>
```

旧 `results/benchmark*.csv` 是旧脚本冷机探索基线，只作背景；正式数据在 `results/v2/<run_id>/`（manifest、stdout/stderr、telemetry.csv、parsed等）。旧脚本曾 `2>&1` 把PowerShell ErrorRecord混入stderr；新采集器分开保存、原始不手改。

## 4. 仓库结构 / 文档地图

| 路径 | 内容 |
|---|---|
| `nninsight/` | Python包：collector/telemetry/parse/analyze/cli/profile/advisor/evidence/report |
| `runner/` | 单模型C++ runner（CPU/Vulkan，warmup/measure窗口）；构建见 runner/README |
| `accuracy/` | qwen3 PPL/任务/生成评测器、语料/题集、ncnn_llm patch、README |
| `results/v2/` | 真实run（原始+派生），`analysis/`汇总/图/报告/advisor演示 |
| `evidence/` | `evidence_pack_v1.json` + `wishlist_v1.json`（未测候选显式pending） |
| `tests/test_nninsight.py` | 17 tests：解析/统计/守护/profile/advisor/ingest/report |
| `docs/01-环境搭建.md`、`docs/03-开源作品赛项目宪章.md` | 环境/选题范围/交付物 |
| `docs/04-实验协议v1.md` | 协议 v1/v1.1：冷机/热稳态/冷却/统计/安全（**现行规则见此处，非旧75°C**) |
| `docs/05-实验日志.md` | 全时间线实测记录/反例/决策 |
| `docs/06-逐层profiling初步.md` | CPU热点/覆盖率 + 2026-12-24 Vulkan有效重测/长尾 + 12-23污染反例 |
| `docs/07-热感知选型引擎原型.md` | advisor/ingest/真实输出/局限 |
| `docs/08-作品申报书_技术底稿_v0.1.md` | 作品申报书技术底稿（Word版在个人答辩目录；非官方模板） |
| `docs/09-答辩提纲与演示脚本.md`、`docs/10-HTML报告生成.md` | 答辩脚本/Q&A/演示；HTML报告生成器 |
| `docs/11-LRN偶数窗口手算练习.md`、`docs/12-学生自测题与参考答案.md` | 学生理解材料（LRN已由上游#7070修复，仅自练；docs12新增G1–G8：5+5修正/int8更慢/accuracy警告/敏感性/置换bootstrap/Vulkan覆盖/长尾/边界） |
| `docs/13-演示视频分镜与录制清单.md` | 视频分镜/录制清单；已有带TTS合成旁白的幻灯片视频草稿（非实机屏录/非真人，未听审） |
| `docs/14-数据字典与复现指南.md` | run/manifest/telemetry/analysis字段、口径速查、关键快照、复跑注意事项 |
| `docs/15-2026-12-24补测与真实推荐_工作汇报.md` | 2026-12-24补测总览：有效Vulkan逐层、resnet fp32/int8各5+5、真实双配置推荐、敏感性/统计、修正与边界 |

## 5. 已知限制 / 未完成（不冒充成果）

1. 单机i7-14650HX+RTX 4060 Laptop；vgg16 fp32 5+5；resnet18 fp32与int8各5+5（均无0x20，机制未定；fp32 5+5补数后分布不再完全分离、CV增大，int8反而更慢且精度未测）；仍无多机型/多室温重复。 run级精确置换/ bootstrap仅小样本辅助：vgg16双侧p=0.0079/相对差95%CI +8.96%~+19.96%；resnet18 fp32 p=0.0317/+5.25%~+20.12%（分布重叠）；int8 p=0.0079/+7.18%~+10.78%。 跨配置int8−fp32：稳态+0.18900ms/+15.55%（p=0.00794，bootstrap相对差95%CI +10.01%~+20.99%），冷机+0.20718/+19.20%（p=0.00794，CI +14.49%~+24.13%），两批均完全分离。
2. 已有 resnet18/vgg16 Vulkan有效逐层重测（2026-12-24，主表r2）及CPU热点；全部为NCNN_BENCHMARK插桩构建、仅相对归因。vgg16 r1出现端到端host长尾，12-23污染run仍REJECTED；尚未做热稳态逐层（只在冷却空闲时测）。
3. CPU/多后端热稳态候选缺失、无可靠CPU核心温度遥测；真实advisor已有resnet18 fp32 vs int8性能/热比较推荐（accuracy未测、不能称整体最优），vgg16仍单候选、qwen3仍证据不足；已做真实敏感性分析（四种预设偏好均fp32、打平阈值latency份额≈12.4%；温度上限83–84°C仅int8可行时仍不比较推荐）。
4. 精度全是自撰小样本（v1/v2语料、两套20题、3条生成）；无标准任务集、无重复置信区间（仅小样本Wilson/McNemar初算）；实际int8仅block64变体，无int8g32/g128。
5. 交互式前端/在线演示界面未做；已有随Vulkan有效结果重导出的带合成中文旁白幻灯片视频草稿（369.74s；非实机屏幕录制、非真人配音、TTS未人工听审），真实实机Demo视频仍需按分镜补录；正式申报书需按官方模板填写真实姓名学号/学校/指导教师/日期/签章；**未报名、未获奖**。

## 6. 上游贡献（真实排障，不以数量为目标）

| PR | 内容 | 状态 |
|---|---|---|
| [#7416](https://github.com/Tencent/ncnn/pull/7416) | Crop 单输入 outc 缺省输出修复 + 回归测试（issue #7285） | 已提交，等待 review |
| [#7417](https://github.com/Tencent/ncnn/pull/7417) | benchncnn_llm 在 Windows CRLF 内嵌param下 int8解析崩溃修复 | ✅ 已合并（nihui，2026-12-15，merge commit f5500390，最终+4/−1） |
| [#7418](https://github.com/Tencent/ncnn/pull/7418) | python nms() docstring 参数修正（issue #7242） | 已提交，等待 review |
| [#7439](https://github.com/Tencent/ncnn/pull/7439) | MatMul 跨输入 K 维与批维校验（issue #7034，防堆越界读） | 已提交，等待 review |
| [#7440](https://github.com/Tencent/ncnn/pull/7440) | MemoryData 非法/溢出形状校验（issue #6686，防整数溢出） | 已提交，等待 review |
| [#7490](https://github.com/Tencent/ncnn/pull/7490) | shape 表达式求值器空栈下溢修复（issue #7456 finding 2，防崩溃/越界读） | 已提交，等待 review |

## 7. 产物/证据与许可证

- **报告**：`results/v2/analysis/nninsight_report.html`（自包含、无CDN/JS，13张表+内嵌SVG）；`docs/08`技术底稿；`docs/09`答辩脚本。
- **精度工具**：`accuracy/` 下 `ppl_eval.cpp`/`task_eval.cpp`/`gen_samples.cpp`、`ncnn_llm_ppl.patch`（本地 ncnn_llm `f2f29e4` 最小扩展：raw tokenizer + all-position logits）；CPU-only；模型只本地读取不随仓库分发。
- **许可**：本仓库 `LICENSE` MIT；ncnn BSD-3-Clause；pnnx/ncnn_llm/模型/分词器按各自来源/许可；引用第三方内容仅在文档/报告注明。
- 原始 run 无个人隐私；个人/团队姓名学号、指导教师等只由本人确认后填写。
