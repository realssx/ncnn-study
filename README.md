# ncnn-study

基于 [Tencent/ncnn](https://github.com/Tencent/ncnn) 的开源实践项目：在消费级硬件（RTX 4060 Laptop 8GB）上研究
**量化等级（fp32 / fp16 / int8）与后端选择（CPU / Vulkan）对推理性能的影响**。

## 目录

- `docs/01-环境搭建.md` — Windows + MSVC + Ninja 双后端构建实录（含国内网络绕行）
- `scripts/run-bench.ps1` — benchncnn / benchncnn_llm 热稳态基准脚本（温度控制 + CSV 记录）
- `results/` — 实验数据（CSV + 原始输出）

## 上游贡献（进行中）

| 分支 | 内容 | 状态 |
|---|---|---|
| `fix/crop-outc-7285` | Crop 单输入 outc 缺省空输出修复 + 回归测试 | 本地全绿，待提交 |
| `fix/nms-docstring-7242` | python nms() docstring 参数修正 | 待提交 |

## 实验规程（沿用上学期）

- 热稳态：起跑温度 ≤75°C，运行中 nvidia-smi 采样
- 数据记录起跑温度与时间戳；CSV 字段含逗号/引号时用双引号包裹
