# ncnn-study

基于 [Tencent/ncnn](https://github.com/Tencent/ncnn) 的开源实践项目：在消费级硬件（RTX 4060 Laptop 8GB）上研究
**量化等级（fp32 / fp16 / int8）与后端选择（CPU / Vulkan）对推理性能的影响**。

## 目录

- `docs/01-环境搭建.md` — Windows + MSVC + Ninja 双后端构建实录（含国内网络绕行）
- `docs/04-实验协议v1.md` — 实验问题、变量、冷机/热稳态定义、遥测字段与排除规则
- `docs/03-开源作品赛项目宪章.md` — 作品赛题目、交付物、创新点、里程碑与验收标准
- `docs/06-逐层profiling初步.md` — CPU resnet18/vgg16 逐层热点初步结果与 Vulkan 污染反例
- `accuracy/` — qwen3_0.6b fp32 vs int8（block64）PPL、20题任务准确率与3条生成样例评测器、语料/题集、复现说明与结果（`results/v2/analysis/qwen3-int8-ppl-pilot.md`、`qwen3-task-accuracy-pilot.md`、`qwen3-generation-pilot.md`）
- `evidence/evidence_pack_v1.json` + `nninsight/advisor.py` — 热感知配置选型引擎原型与证据包（`docs/07-热感知选型引擎原型.md`）
- `docs/08-作品申报书_技术底稿_v0.1.md`、`docs/09-答辩提纲与演示脚本.md` — 申报书技术底稿与答辩/演示脚本（官方模板/团队信息待填）
- `docs/10-HTML报告生成.md` — `nninsight report` 自包含 HTML 证据报告生成器说明（输出 `results/v2/analysis/nninsight_report.html`）
- `docs/11-LRN偶数窗口手算练习.md` — LRN #7069/#7070 偶 local_size 窗口手算练习与验算（学生自练，不提交PR）
- `docs/12-学生自测题与参考答案.md` — 协议/遥测/profiling/精度/advisor/开源 自测题与答案
- `docs/13-演示视频分镜与录制清单.md` — 4–5分钟/90秒演示视频分镜与录制自查
- `scripts/run-bench.ps1` — benchncnn / benchncnn_llm 热稳态基准脚本（温度控制 + CSV 记录）
- `results/` — 实验数据（CSV + 原始输出）

## nninsight 采集器（v0.1）

纯 Python 标准库，无第三方依赖。每条运行保存 `manifest.json`、未混合 shell 报错的 `stdout.log`/`stderr.log`、以及 1 Hz GPU 遥测 `telemetry.csv`（温度/功耗/利用率/图形与显存频率/显存/clock event reasons）。

```powershell
python -m nninsight doctor
python -m nninsight collect --outdir results/v2 --run-id demo --interval 1.0 -- <benchmark command>
python -m nninsight analyze --out-prefix results/v2/analysis/demo --run-dir results/v2/demo ...
python -m nninsight profile-report --run-dir results/v2/<profile-run> --out-dir results/v2/analysis/<name>
python -m nninsight advise --evidence evidence/evidence_pack_v1.json --model vgg16 --latency-max-ms 3.5 --temp-max-c 88 --min-runs 5
python -m nninsight report --root . --out results/v2/analysis/nninsight_report.html
python scripts/demo_offline.py     # 一键离线演示：重建证据包 + 两个真实 advisor 输出 + HTML报告（无需GPU/联网）
python -m unittest discover -s tests -p "test_nninsight.py" -v
```

注意：现有 `results/benchmark*.csv` 是旧脚本的冷机探索基线；正式数据放 `results/v2/<run_id>/`。

`runner/` 提供单模型 C++ benchmark（同一 Vulkan-enabled ncnn 构建同时跑 CPU/Vulkan），支持 `--warmup-sec` / `--measure-sec` 做热稳态测量；构建与用法见 `runner/README.md`。

逐层 profiling 需要把 ncnn 以 `-DNCNN_BENCHMARK=ON` 构建（本次本地目录 `D:\tools\ncnn-src\build-insight`），再把 `runner` 以 `-DNCNN_BUILD_DIR=.../build-insight -B runner/build-profile` 配置，得到 `runner/build-profile/nninsight_runner.exe`；用 `nninsight collect` 正常录制 stdout/stderr 后，跑 `nninsight profile-report` 汇总。注意该构建的逐层计时只用于相对归因，不作为正式端到端性能数据。

## 上游贡献

| PR | 内容 | 状态 |
|---|---|---|
| [#7416](https://github.com/Tencent/ncnn/pull/7416) | Crop 单输入 outc 缺省空输出修复 + 回归测试（issue #7285） | 已提交，等待 review |
| [#7417](https://github.com/Tencent/ncnn/pull/7417) | benchncnn_llm 在 CRLF 参数下 int8 基准崩溃修复（Windows 专属） | ✅ 已合并（nihui，2026-12-15） |
| [#7418](https://github.com/Tencent/ncnn/pull/7418) | python nms() docstring 参数修正（issue #7242） | 已提交，等待 review |
| [#7439](https://github.com/Tencent/ncnn/pull/7439) | MatMul 跨输入 K 维与批维校验（issue #7034，防堆越界读） | 已提交，等待 review |
| [#7440](https://github.com/Tencent/ncnn/pull/7440) | MemoryData 非法/溢出形状校验（issue #6686，防整数溢出） | 已提交，等待 review |
| [#7490](https://github.com/Tencent/ncnn/pull/7490) | shape 表达式求值器空栈下溢修复（issue #7456 finding 2，防崩溃/越界读） | 已提交，等待 review |

## 实验规程（沿用上学期）

- 热稳态：起跑温度 ≤75°C，运行中 nvidia-smi 采样
- 数据记录起跑温度与时间戳；CSV 字段含逗号/引号时用双引号包裹
