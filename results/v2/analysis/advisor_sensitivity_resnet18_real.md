# resnet18 Vulkan fp32 vs int8：真实advisor敏感性分析（2026-12-24）

数据：`evidence/evidence_pack_v1.json`，两者均 valid n=5；resnet18 任务精度未测，所以仅比较性能/热行为。

## 1. 四种预设偏好（lat≤2ms、temp≤86°C、n≥5）

| 偏好 | 权重(lat/thermal/acc) | status | recommended | fp32 p50 ms / peak °C / score | int8 p50 ms / peak °C / score |
|---|---|---|---|---|---|
| latency | 0.80/0.10/0.10 | recommendation_available | resnet18/vulkan/fp32/t8 | 1.1380 / 84.53 / 0.7872 | 1.3248 / 82.84 / 0.8980 |
| balanced | 0.50/0.30/0.20 | recommendation_available | resnet18/vulkan/fp32/t8 | 1.1380 / 84.53 / 0.7295 | 1.3248 / 82.84 / 0.7940 |
| accurate | 0.25/0.20/0.55 | recommendation_available | resnet18/vulkan/fp32/t8 | 1.1380 / 84.53 / 0.4148 | 1.3248 / 82.84 / 0.4460 |
| cool | 0.25/0.55/0.20 | recommendation_available | resnet18/vulkan/fp32/t8 | 1.1380 / 84.53 / 0.7648 | 1.3248 / 82.84 / 0.7890 |

## 2. 温度上限敏感性（balanced，lat≤2ms）

| temp_max °C | status | recommended | feasible frontier |
|---:|---|---|---|
| 82.8 | insufficient_evidence | None |  |
| 83.0 | single_valid_option_only | None | int8 |
| 84.0 | single_valid_option_only | None | int8 |
| 84.6 | recommendation_available | resnet18/vulkan/fp32/t8 | fp32, int8 |
| 86.0 | recommendation_available | resnet18/vulkan/fp32/t8 | fp32, int8 |

## 3. 延迟上限敏感性（balanced，temp≤86°C）

| latency_max ms | status | recommended | feasible frontier |
|---:|---|---|---|
| 1.1 | insufficient_evidence | None |  |
| 1.2 | single_valid_option_only | None | fp32 |
| 1.4 | recommendation_available | resnet18/vulkan/fp32/t8 | fp32, int8 |
| 1.6 | recommendation_available | resnet18/vulkan/fp32/t8 | fp32, int8 |
| 2.0 | recommendation_available | resnet18/vulkan/fp32/t8 | fp32, int8 |

## 4. 权重翻转阈值

因为两者accuracy都缺失（不参与得分），把latency/thermal按前沿最大值归一后，fp32分数−int8分数=w_lat×(0.858998−1.000000)+(1−w_lat)×(1.000000−0.980012)。
令其为0：**latency权重份额 w_lat ≈ 0.1242（12.4%）**时打平；只有latency份额低于此（几乎只看温度，thermal share>约87.6%）int8才在效用上胜出。
四种预设的latency份额按(latency+thermal)归约为：latency 88.9%、balanced 62.5%、accurate 55.6%、cool 31.2%，均高于阈值 → **四种预设都推荐fp32**。

## 5. 约束边界观察

- temp_max=82.8 → 两者都超限：insufficient_evidence，无推荐。
- temp_max≈83–84 → 只有int8可行：single_valid_option_only、recommended=null（不把唯一可行包装成比较胜者）。
- temp_max≥84.6 → 两者可行：balanced推荐fp32。
- latency_max=1.10 → 无可行；1.20 → 只有fp32；≥1.40 → 两者可行，balanced推荐fp32。
- 结论：fp32在预设偏好下稳健推荐；int8仅在几乎只按温度的极端偏好，或温度上限卡在int8峰值的窄区间时才成为唯一可行；**accuracy未测，不能称整体最优**。

结果JSON：results\v2\analysis\advisor_sensitivity_resnet18_real.json
