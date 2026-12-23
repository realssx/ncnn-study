# ncnn-study

基于 [Tencent/ncnn](https://github.com/Tencent/ncnn) 的开源实践项目：在消费级硬件（RTX 4060 Laptop 8GB）上研究
**量化等级（fp32 / fp16 / int8）与后端选择（CPU / Vulkan）对推理性能的影响**。

## 目录

- `docs/01-环境搭建.md` — Windows + MSVC + Ninja 双后端构建实录（含国内网络绕行）
- `docs/03-开源作品赛项目宪章.md` — 作品赛题目、交付物、创新点、里程碑与验收标准
- `scripts/run-bench.ps1` — benchncnn / benchncnn_llm 热稳态基准脚本（温度控制 + CSV 记录）
- `results/` — 实验数据（CSV + 原始输出）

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
