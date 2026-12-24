# HTML 报告生成（`nninsight report`）

## 命令

```powershell
python -m nninsight report --root . --out results/v2/analysis/nninsight_report.html
```

生成 `results/v2/analysis/nninsight_report.html`：**单文件、自包含、无 CDN/外部字体/JS**，Python 标准库即可；11KB 级 CSS + 内嵌遥测 SVG + 真实数据表，约 55KB。

## 报告包含

1. 顶部概览卡片：vgg16 冷热 +14.62%、qwen PPL +0.5437%/−0.0921%、任务13/20→15/20（不显著）、CPU profiling 覆盖83.0%/98.2%、advisor 单候选无比较推荐。
2. 证据包与真实 advisor：7个候选状态/稳态 n/均值/p50/峰值/PPLΔ/任务；vgg16 与 qwen3 真实 advisor 演示（状态、recommended、frontier、pending）。
3. vgg16 Vulkan 冷热对比表 + 5条稳态遥测内嵌SVG（温度/功耗/时钟、0x20标线）+ 解释。
4. resnet18 fp32/int8各5+5（fp32 +12.63%但分布重叠/无0x20/138ms离群；int8 +9.18%但比fp32慢15.55%/无0x20/精度未测）。
5. CPU loop2/loop10 重复性（从 CSV 实时统计 min/median/max、>5%、>10% 个数）。
6. CPU 逐层 profiling 摘要与 Top 层、覆盖率、插桩口径；Vulkan profiling 的 REJECTED 说明。
7. qwen3 PPL（512/128）与20题任务准确率、Wilson/McNemar、不夸大声明。
8. 自动 ingest 审计（被排除的起温污染 run）、局限清单与下一步。

所有数字由 `results/v2/analysis/` 下的 JSON/CSV/SVG 读取后生成，不是 HTML 里手写；证据路径随各节列出。

## 顺带修复

`scripts/plot_thermal_telemetry.py` 的 SVG 背景属性原先把 `100%` 写成字面 `100%%`（该行没走 `%` 格式化），已修为 `100%`，并用5条真实稳态 run 重生成 `results/v2/analysis/vgg16-vk-steady-telemetry.svg`（XML 可解析，111个元素）。

## 实现与测试

- `nninsight/report.py::generate_report(root, out_path)`；CLI 增加 `report` 子命令；
- `ReportTests.test_report_generation_from_real_evidence`：从真实仓库生成到临时目录，断言 HTML 起止、内嵌 SVG、关键真实数字/状态/边界词存在、无 `100%%`；全套 **17 tests OK**，verify_results **119 checks**，HTML **13张表**。
- 设计边界：报告只是当前证据的只读汇总，不做新测量；数据快照/局限随报告显示，不能替代正式申报书/官方模板。
