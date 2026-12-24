"""Self-contained HTML report for nninsight actual evidence (stdlib only)."""

import csv
import html
import json
import statistics
from datetime import datetime
from pathlib import Path


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _e(value):
    return html.escape("" if value is None else str(value), quote=True)


def _fmt(value, n=3):
    if value is None:
        return "—"
    if isinstance(value, (int,)):
        return str(value)
    return ("%." + str(n) + "f") % float(value)


def _badge(status):
    cls = {"valid": "ok", "exploratory": "warn", "pending": "pend"}.get(str(status), "other")
    return '<span class="badge %s">%s</span>' % (cls, _e(status))


def _table(headers, rows, cls=""):
    out = ['<table class="%s">' % cls, "<thead><tr>"]
    out += ["<th>%s</th>" % h for h in headers]
    out += ["</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join("<td>%s</td>" % c for c in row) + "</tr>")
    out += ["</tbody></table>"]
    return "\n".join(out)


def _repeat_stats(path):
    rows = list(csv.DictReader(Path(path).open(newline="", encoding="utf-8")))
    cv = [float(r["cv_pct"]) for r in rows]
    return {
        "models": len(rows), "cv_min": min(cv), "cv_median": statistics.median(cv), "cv_max": max(cv),
        "gt5": sum(1 for x in cv if x > 5.0), "gt10": sum(1 for x in cv if x > 10.0),
    }


def generate_report(root, out_path):
    root = Path(root).resolve()
    an = root / "results" / "v2" / "analysis"
    vgg = _load(an / "vgg16-vk-thermal-comparison.json")
    rs = _load(an / "resnet18-vk-thermal-comparison.json")
    rs_int8 = _load(an / "resnet18-int8-vk-thermal-comparison.json")
    qp = _load(an / "qwen3-int8-ppl-pilot.json")
    qp2 = _load(an / "qwen3-int8-ppl-v2-pilot.json")
    qt = _load(an / "qwen3-task-accuracy-pilot.json")
    qtv2 = _load(an / "qwen3-task-accuracy-v2-pilot.json")
    qg = _load(an / "qwen3-generation-pilot.json")
    ev = _load(root / "evidence" / "evidence_pack_v1.json")
    adv_v = _load(an / "advisor_demo_vgg16_real.json")
    adv_q = _load(an / "advisor_demo_qwen3_real.json")
    adv_r18 = _load(an / "advisor_demo_resnet18_fp32_vs_int8_real.json")
    sens = _load(an / "advisor_sensitivity_resnet18_real.json")
    stat = _load(an / "thermal_permutation_bootstrap.json")
    prof = {m: _load(an / ("profiling-%s-cpu" % m) / "profile_summary.json") for m in ("resnet18", "vgg16")}
    prof_vk = {m: _load(an / ("profiling-%s-vulkan-r2" % m) / "profile_summary.json") for m in ("resnet18", "vgg16")}
    rep2 = _repeat_stats(an / "cpu-baseline-t8-l2-repeatability.csv")
    rep10 = _repeat_stats(an / "cpu-baseline-t8-loop10-repeatability.csv")
    svg_path = an / "vgg16-vk-steady-telemetry.svg"
    svg_text = svg_path.read_text(encoding="utf-8") if svg_path.exists() else ""

    parts = []
    add = parts.append
    add('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">')
    add('<meta name="viewport" content="width=device-width, initial-scale=1">')
    add("<title>nninsight 热稳态评测与配置选型报告</title>")
    add("""<style>
:root{--ink:#1f2937;--muted:#5b6472;--line:#d9dee7;--bg:#f4f6f9;--card:#fff;--accent:#0f5d8c;--ok:#166534;--warn:#92400e;--pend:#475569;--bad:#991b1b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.65 "Microsoft YaHei","Segoe UI",Arial,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:28px 26px 56px}
header{background:linear-gradient(120deg,#0d3b57,#0f5d8c);color:#fff;padding:28px 30px;border-radius:12px}
header h1{margin:0 0 8px;font-size:27px;line-height:1.35}header .sub{opacity:.9;font-size:15px}header .meta{font-size:12px;opacity:.8;margin-top:10px}
h2{font-size:21px;margin:30px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--accent)}h3{font-size:16px;margin:20px 0 8px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:18px 0}
.card{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:8px;padding:12px 14px}
.card .num{font-size:21px;font-weight:700;line-height:1.35}.card .lab{color:var(--muted);font-size:12.5px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:4px 20px 18px;margin:16px 0}
table{border-collapse:collapse;width:100%;margin:9px 0 14px;font-size:13px}th,td{border:1px solid var(--line);padding:6px 8px;vertical-align:top;text-align:left}thead th{background:#eef3f8;font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
code{background:#eef2f6;border-radius:4px;padding:1px 5px;font:12px Consolas,monospace;overflow-wrap:anywhere}
.note{background:#f8fafc;border-left:3px solid #94a3b8;padding:9px 12px;margin:8px 0;font-size:13px;color:#374151}
.warnbox{background:#fff7ed;border-left:4px solid #d97706;padding:10px 13px;margin:10px 0}
.okbox{background:#f0fdf4;border-left:4px solid #16a34a;padding:10px 13px;margin:10px 0}
.badge{display:inline-block;border-radius:999px;padding:1px 8px;font-size:12px;font-weight:600}
.ok{background:#dcfce7;color:var(--ok)}.warn{background:#fef3c7;color:var(--warn)}.pend{background:#e2e8f0;color:var(--pend)}.other{background:#fee2e2;color:var(--bad)}
.fig{overflow:auto;border:1px solid var(--line);border-radius:8px;margin:10px 0;padding:8px;background:#fff}.fig svg{max-width:100%;height:auto}
ul{margin:6px 0 10px 20px;padding:0}li{margin:3px 0}small,.muted{color:var(--muted)}
footer{color:var(--muted);font-size:12px;margin-top:22px}.tag{font-size:12px;color:var(--muted)}
@media print{body{background:#fff}.wrap{max-width:none;padding:0}section,header{break-inside:avoid} }
</style></head><body><div class="wrap">""")
    add("<header><h1>nninsight · 热稳态评测与配置选型报告</h1>")
    add('<div class="sub">热约束下消费级笔记本 ncnn 多后端推理的热稳态评测与配置选型系统</div>')
    add('<div class="meta">生成时间：%s ｜ 仓库：github.com/realssx/ncnn-study ｜ 数据快照：2026-12-23 ｜ CPU-only 精度/逐层；GPU 实测为已记录 run</div></header>' % _e(datetime.now().strftime("%Y-%m-%d %H:%M")))

    cold, steady = vgg["cold"], vgg["steady"]
    add('<div class="cards">')
    cards = [
        ("+14.62%", "vgg16 Vulkan 热稳态均值延迟偏差（冷 %s → 热 %s ms，n=5/5）" % (_fmt(cold["mean_ms"], 3), _fmt(steady["mean_ms"], 3))),
        ("+0.94% / +0.87%", "qwen3 int8 PPL 相对变化：更大 corpus_v2（738 tokens，seq512 / seq256；各窗口均略高）"),
        ("26/40 → 27/40", "qwen3 任务准确率 fp32→int8（两套独立20题合并；+2.5pp，McNemar p=1.0，不显著；v1偏int8、v2偏fp32）"),
        ("CPU 83/98% · Vulkan 49/80%", "逐层层和覆盖（resnet18/vgg16；插桩构建，仅相对归因；Vulkan为2026-12-24有效重测）"),
        ("resnet18：fp32 推荐（性能/热）", "首次真实双配置比较：fp32 vs int8均valid n5；balanced→fp32；accuracy未测，不能称整体最优"),
    ]
    for num, lab in cards:
        add('<div class="card"><div class="num">%s</div><div class="lab">%s</div></div>' % (_e(num), _e(lab)))
    add("</div>")

    # evidence & advisor
    add('<section id="advisor"><h2>1　证据包与热感知 advisor（真实证据门控）</h2>')
    add('<p class="muted">证据来自 <code>evidence/evidence_pack_v1.json</code>（由 <code>scripts/build_evidence_pack.py</code> 自动扫描 manifest/telemetry/PPL/task 生成，并合并 wishlist 待测项）。只有 valid 且达到最少重复数的候选才进入可行域；单候选不给比较型推荐。</p>')
    ev_rows = []
    for c in ev["candidates"]:
        st = c.get("steady") or {}
        acc = c.get("accuracy") or {}
        task = acc.get("task_accuracy") or {}
        ev_rows.append([
            "<code>%s</code>" % _e(c["id"]), _badge(c.get("status")),
            _e(st.get("n_runs", "—")), _e(_fmt(st.get("mean_ms"), 4)), _e(_fmt(st.get("p50_ms"), 4)),
            _e(_fmt(st.get("peak_temp_c"), 2)), _e(_fmt(acc.get("delta_pct"), 4)) + ("%" if acc.get("delta_pct") is not None else ""),
            ("%s/%s" % (_e(task.get("correct")), _e(task.get("total")))) if task else "—",
        ])
    add(_table(["候选（model/backend/precision/threads）", "状态", "稳态 n", "均值 ms", "p50 ms", "峰值 °C", "PPL Δ%", "任务"], ev_rows))
    adv_rows = []
    for a in (adv_v, adv_r18, adv_q):
        req = a["request"]
        adv_rows.append([
            _e(req.get("model")), _e("lat=%s ms, temp=%s °C, ppl_max=%s%%, min_runs=%s, pref=%s" % (req.get("latency_max_ms"), req.get("temp_max_c"), req.get("ppl_max_pct"), req.get("min_runs"), req.get("preference"))),
            _badge(a.get("status")), "<code>%s</code>" % _e(a.get("recommended")),
            "<br>".join("<code>%s</code>" % _e(x["id"]) for x in a.get("frontier", [])) or "—",
            "<br>".join("<code>%s</code>" % _e(x["id"]) for x in a.get("pending_or_insufficient", [])) or "—",
        ])
    add(_table(["真实演示", "请求约束", "状态", "recommended", "frontier（可行有效选项）", "待测/证据不足"], adv_rows))
    add('<div class="okbox"><b>首次真实比较型推荐（有限定）：</b>resnet18 Vulkan fp32 vs int8（两者均valid n5）在lat≤2ms、temp≤86°C、balanced下→<b>推荐resnet18/vulkan/fp32/t8</b>；fp32 p50 1.138ms/峰值84.53°C，int8 p50 1.3248ms/峰值82.84°C；fp32更快、int8峰值略低，互不支配。输出evidence_warnings=accuracy_not_measured_for_compared_precisions：<b>推荐仅基于延迟/热，resnet18精度未测，不能称整体准确率最优。</b></div>')
    add('<div class="warnbox"><b>当前仍不能给出的结论：</b>不能声称Vulkan一定比CPU快（CPU热稳态候选仍缺）；vgg16只有一条valid热稳态候选，仍输出single_valid_option_only；qwen3有PPL/任务但缺热稳态速度→insufficient_evidence；resnet18比较只限性能/热，不能宣称精度最优。</div>')
    sw = sens["weight_analysis"]
    add('<p class="muted"><b>真实敏感性分析：</b>lat≤2ms/temp≤86°C/n≥5下四种预设偏好均推荐fp32（latency/balanced/accurate/cool）；accuracy缺失不参与得分，按前沿归一后温度/延迟权重打平阈值=latency份额约%.1f%%（仅当几乎只看温度、thermal份额>约%.1f%%时int8效用胜出）。约束敏感性：temp_max=82.8°C→无可行；83–84°C→仅int8可行故single_valid_option_only/null；≥84.6°C→两可行→fp32；latency_max=1.2ms→仅fp32可行→single/null；≥1.4ms→fp32。详见<code>advisor_sensitivity_resnet18_real.{json,md}</code>。</p>' % (sw["fp32_wins_if_latency_weight_share_gt"] * 100, (1 - sw["fp32_wins_if_latency_weight_share_gt"]) * 100))
    add("</section>")

    # vgg16
    add('<section id="vgg16"><h2>2　vgg16 Vulkan：冷机（clock-settled）vs 热稳态（主阳性结果）</h2>')
    add('<p class="muted">同机、同 Vulkan-enabled ncnn 构建、同自研 runner；冷机 warmup300+loops500，热稳态 warmup10+soak120s+measure60s；每 run 的窗口均值作为一个观测。</p>')
    table_rows = []
    for name, g, color in (("冷机", cold, "冷机"), ("热稳态", steady, "热")):
        table_rows.append([
            "<b>%s</b>" % name, _e(g["n"]), "<code>%s</code>" % _e(", ".join("%.4f" % x for x in g["run_means_ms"])),
            "<b>%s</b>" % _fmt(g["mean_ms"], 5), _fmt(g["sd_ms"], 5), _fmt(g["cv_pct"], 2) + "%", "%s–%s" % (_fmt(g["min_ms"], 4), _fmt(g["max_ms"], 4)),
        ])
    add(_table(["组", "n", "各 run 均值 ms", "组均值 ms", "SD ms", "CV", "范围 ms"], table_rows))
    add('<div class="okbox"><b>差异：</b>热稳态均值比冷机高 <b>+%s ms（+%s%%）</b>；全部 5 条稳态均值高于全部 5 条冷机最大值 %s ms（样本完全分离）。run 级 p50 均值同向：冷机 %s ms → 热稳态 %s ms。</div>' % (
        _fmt(vgg["difference"]["ms"], 5), _fmt(vgg["difference"]["pct"], 2), _fmt(cold["max_ms"], 4), _fmt(cold.get("p50_mean_ms"), 4), _fmt(steady.get("p50_mean_ms"), 4)))
    add('<p class="muted">稳态末60s遥测：温度均值 86.26–86.79°C、功耗均值 58.57–62.95W、图形时钟均值 2318.95–2494.21MHz；<code>0x20</code>（SW Thermal Slowdown）首次出现 81.97–108.52s，均在 warmup 内，测量窗口处于软件热降频平台。冷机末温约 70–71°C、无 0x20。</p>')
    if svg_text:
        add('<div class="fig">%s</div>' % svg_text)
        add('<p class="tag">图：5 条独立稳态 run 的温度/功耗/图形时钟曲线（<code>vgg16-vk-steady-telemetry.svg</code>）；虚线为各 run 首次 0x20 时刻。</p>')
    add('<p class="tag">来源：<code>results/v2/analysis/vgg16-vk-thermal-comparison.{md,json}</code>；run：<code>results/v2/20261223-vgg16-vk-*</code>、<code>20261223-pilot-vgg16-vulkan-*</code>。</p></section>')

    # resnet
    add('<section id="resnet"><h2>3　resnet18 Vulkan：fp32 5冷+5稳态补全，int8 同模型对比</h2>')
    add('<div class="warnbox"><b>重要修正与边界：</b>2026-12-24把fp32从3+3补到<b>5冷+5稳态</b>后，均值仍高但原先3+3的“完全分离”不再成立（稳态最小1.1183ms < 冷机最大1.1407ms），CV增大到5.52%/7.06%；<b>5条稳态仍全部没有0x20</b>，机制未定，不能把vgg16的0x20因果外推。早期72/74°C起温confounded与被中断INCOMPLETE仍排除。</div>')
    rr = _table(["fp32组", "n", "各 run 均值 ms", "组均值 ms", "SD ms", "CV", "p50 组均值 ms"], [
        ["冷机", _e(rs["cold"]["n"]), _e(", ".join("%.4f" % x for x in rs["cold"]["run_means_ms"])), _fmt(rs["cold"]["mean_ms"], 5), _fmt(rs["cold"]["sd_ms"], 5), _fmt(rs["cold"]["cv_pct"], 2) + "%", _fmt(rs["cold"].get("p50_mean_ms"), 5)],
        ["热稳态", _e(rs["steady"]["n"]), _e(", ".join("%.4f" % x for x in rs["steady"]["run_means_ms"])), _fmt(rs["steady"]["mean_ms"], 5), _fmt(rs["steady"]["sd_ms"], 5), _fmt(rs["steady"]["cv_pct"], 2) + "%", _fmt(rs["steady"].get("p50_mean_ms"), 5)],
    ])
    add(rr)
    add('<p class="muted">fp32均值差 <b>+%s ms（+%s%%）</b>、run级p50均差+%.2f%%；稳态末60s温度约81.14–84.53°C、功耗42.42–47.75W，无0x20。新增两条稳态均值较低（1.1183/1.1470），使分布重叠；不能只引用3+3时的+13.40%%与“样本完全分离”。</p>' % (_fmt(rs["difference"]["ms"], 5), _fmt(rs["difference"]["pct"], 2), (rs["steady"].get("p50_mean_ms") / rs["cold"].get("p50_mean_ms") - 1) * 100))
    add('<h3>resnet18_int8 · Vulkan（2026-12-24新测，5冷+5稳态；ncnn内嵌模型）</h3>')
    ri = _table(["int8组", "n", "各 run 均值 ms", "组均值 ms", "SD ms", "CV", "p50 组均值 ms"], [
        ["冷机", _e(rs_int8["cold"]["n"]), _e(", ".join("%.4f" % x for x in rs_int8["cold"]["run_means_ms"])), _fmt(rs_int8["cold"]["mean_ms"], 5), _fmt(rs_int8["cold"]["sd_ms"], 5), _fmt(rs_int8["cold"]["cv_pct"], 2) + "%", _fmt(rs_int8["cold"].get("p50_mean_ms"), 5)],
        ["热稳态", _e(rs_int8["steady"]["n"]), _e(", ".join("%.4f" % x for x in rs_int8["steady"]["run_means_ms"])), _fmt(rs_int8["steady"]["mean_ms"], 5), _fmt(rs_int8["steady"]["sd_ms"], 5), _fmt(rs_int8["steady"]["cv_pct"], 2) + "%", _fmt(rs_int8["steady"].get("p50_mean_ms"), 5)],
    ])
    add(ri)
    add('<p class="muted">int8冷→热：<b>+%s ms（+%s%%）</b>，p50 +%.2f%%；稳态末60s温度约82.09–82.84°C、功耗42.19–42.53W、时钟2670MHz、全无0x20。与fp32稳态均值%s ms相比，int8稳态%s ms<b>反而高约%.2f%%</b>（冷机也高约%.2f%%）——在这个模型/RTX4060 Vulkan配置上int8没有带来速度收益；<b>resnet18任务精度未测</b>，不能做精度结论。</p>' % (_fmt(rs_int8["difference"]["ms"], 5), _fmt(rs_int8["difference"]["pct"], 2), (rs_int8["steady"].get("p50_mean_ms") / rs_int8["cold"].get("p50_mean_ms") - 1) * 100, _fmt(rs["steady"]["mean_ms"], 5), _fmt(rs_int8["steady"]["mean_ms"], 5), (rs_int8["steady"]["mean_ms"] / rs["steady"]["mean_ms"] - 1) * 100, (rs_int8["cold"]["mean_ms"] / rs["cold"]["mean_ms"] - 1) * 100))
    add('<p class="tag">来源：<code>results/v2/analysis/resnet18-vk-thermal-comparison.{md,json}</code>、<code>resnet18-int8-vk-thermal-comparison.{md,json}</code>；run_id见JSON；新增补测：fp32 <code>20261224-resnet18-vk-fin-*</code>，int8 <code>20261224-resnet18-int8-vk-*</code>。</p>')
    st_v, st_f, st_i = stat["vgg16 Vulkan fp32"], stat["resnet18 Vulkan fp32"], stat["resnet18 Vulkan int8"]
    add('<p class="muted"><b>小样本统计辅助（run级，n=5+5）：</b>精确置换枚举252种分组、bootstrap20,000次（seed=20261224）。vgg16 fp32 差+14.62%%，双侧p=%.4f、bootstrap相对差95%%CI [+%.2f%%, +%.2f%%]；resnet18 fp32 +12.63%%，p=%.4f、CI [+%.2f%%, +%.2f%%]；resnet18 int8 +9.18%%，p=%.4f、CI [+%.2f%%, +%.2f%%]。resnet18 fp32因分布重叠p更大/CI更宽；置换把run均值当独立观测，未控制顺序/温升历史/跨批漂移，只是pilot辅助统计，不替代更大/多日重复。</p></section>' % (st_v["exact_perm_two_sided_p"], st_v["bootstrap_diff_pct_ci95"][0], st_v["bootstrap_diff_pct_ci95"][1], st_f["exact_perm_two_sided_p"], st_f["bootstrap_diff_pct_ci95"][0], st_f["bootstrap_diff_pct_ci95"][1], st_i["exact_perm_two_sided_p"], st_i["bootstrap_diff_pct_ci95"][0], st_i["bootstrap_diff_pct_ci95"][1]))
    add('<p class="muted"><b>跨配置对比（resnet18 int8 − fp32）：</b>热稳态差 +0.18900ms（+15.55%），精确置换双侧p=0.00794、bootstrap相对差95%%CI [+10.01%%, +20.99%%]；冷机差 +0.20718ms（+19.20%），p=0.00794、CI [+14.49%%, +24.13%%]。两组各5个稳态run完全分离（fp32最大1.3267ms < int8最小1.3930ms），同日同runner/协议；说明该配置int8更慢并非个别run，但仍只是本机本模型的pilot证据。</p>')

    # CPU repeat
    add('<section id="repeat"><h2>4　CPU 基线跨 run 重复性（先证明测量本身有噪声）</h2>')
    add('<p class="muted">同一台机 CPU threads=8，benchncnn 35 个模型各 5 次；比较 loop_count=2 与 loop_count=10 的每模型 avg_ms 跨 run CV。</p>')
    add(_table(["loop_count", "模型数", "CV 最小", "CV 中位", "CV 最大", "CV>5%", "CV>10%"], [
        ["2", _e(rep2["models"]), _fmt(rep2["cv_min"], 2) + "%", _fmt(rep2["cv_median"], 2) + "%", _fmt(rep2["cv_max"], 2) + "%", "%d/%d" % (rep2["gt5"], rep2["models"]), "%d/%d" % (rep2["gt10"], rep2["models"])],
        ["10", _e(rep10["models"]), _fmt(rep10["cv_min"], 2) + "%", _fmt(rep10["cv_median"], 2) + "%", _fmt(rep10["cv_max"], 2) + "%", "%d/%d" % (rep10["gt5"], rep10["models"]), "%d/%d" % (rep10["gt10"], rep10["models"])],
    ]))
    add('<p class="muted">短 loop 仅适合冒烟；即使 loop=10 仍有 %d/%d 模型 CV>5%%。差异落在噪声内不得宣称更快。</p>' % (rep10["gt5"], rep10["models"]))
    add('<p class="tag">来源：<code>results/v2/analysis/cpu-baseline-t8-loop10-repeatability.csv</code>、<code>cpu-baseline-t8-l2-repeatability.csv</code>。</p></section>')

    # profiling
    add('<section id="profile"><h2>5　逐层 profiling（CPU + Vulkan 有效重测，NCNN_BENCHMARK 构建；仅相对归因）</h2>')
    add('<p class="muted">CPU：warmup=3、测量5次并剔除前3次。Vulkan有效重测（2026-12-24，外部负载停止后起温60–62°C、peak≤64°C）：warmup=5、测量7次并剔除前5次。对每层取中位数，层耗时中位数之和与端到端 NSUM mean 对照。NCNN_BENCHMARK 有逐层插桩开销，绝对数值不等同于正式性能。</p>')
    rows = []
    for m in ("resnet18", "vgg16"):
        p = prof[m]
        rows.append([m, _e(p["layers_per_iteration"]), _e(p["measured_iterations"]), _fmt(p["layer_sum_median_ms"], 2), _fmt(p["e2e_mean_ms"], 4), _fmt(p["layer_sum_over_e2e_mean_pct"], 1) + "%", _e(", ".join("%s %.2fms/%.1f%%" % (x["name"], x["median_ms"], x["share_pct"]) for x in p["top10"][:4]))])
    add(_table(["模型", "每层数/次", "测量次数", "层和 ms", "端到端 ms", "覆盖率", "Top层（中位数/share）"], rows))
    add('<h3>Vulkan 有效重测（2026-12-24，统一 warmup5/loops7）</h3>')
    vk_rows = []
    for m in ("resnet18", "vgg16"):
        p = prof_vk[m]
        vk_rows.append([m + " · Vulkan", _e(p["layers_per_iteration"]), _e(p["measured_iterations"]), _fmt(p["layer_sum_median_ms"], 5), "%s / p50 %s" % (_fmt(p["e2e_mean_ms"], 4), _fmt(p["e2e_p50_ms"], 4)), _fmt(p["layer_sum_over_e2e_mean_pct"], 2) + "%", _e(", ".join("%s %.2fms/%.2f%%" % (x["name"], x["median_ms"], x["share_pct"]) for x in p["top10"][:4]))])
    add(_table(["模型/后端", "每层数/次", "测量次数", "层和 ms", "端到端 ms（mean/p50）", "覆盖率", "Top层（中位数/share）"], vk_rows))
    add('<div class="okbox"><b>有效 Vulkan 归因：</b>resnet18：层和0.72139ms / NSUM mean1.4673ms → 覆盖49.16%；热点 res5b_branch2a 8.52%、res5b_branch2b 8.38%、res5a_branch2b 8.09%、res5a_branch2a 6.25%、conv1 5.95%。vgg16：层和2.46846ms / mean3.0847ms → 覆盖80.02%；热点 fc6 39.95%、conv1_2 8.02%、fc7 6.47%、conv4_2 5.56%、conv4_3 5.23%。Vulkan覆盖率低于CPU，主要体现提交/同步等端到端开销，不能把全部差额归到某层。</div>')
    add('<div class="warnbox"><b>保留两条反例：</b>①2026-12-23污染尝试（开跑86°C/0x20、外部GPU占用、warmup=0把初始化算入，NSUM13.674ms vs层和0.638ms）标 <code>REJECTED.md</code>，不用于归因；②vgg16 r1（warmup3/loops5，冷却起温62°C）NSUM mean6.7834ms被一次21.419ms端到端长尾拉高，p50=3.09ms；7个有效的层块和均2.46–2.70ms、无单层异常，说明长尾在host提交/同步侧；故主表用r2，r1保留为长尾证据。resnet18 r1（mean1.615/p50 1.598）与r2方向一致，作为复测。</div>')
    add('<p class="tag">来源：<code>results/v2/analysis/profiling-{resnet18,vgg16}-cpu/profile_summary.json</code>、<code>profiling-{resnet18,vgg16}-vulkan-r2/profile_summary.json</code>、<code>profiling-vgg16-vulkan/profile_summary.json</code>（r1长尾）、<code>docs/06-逐层profiling初步.md</code>。</p></section>')

    # accuracy
    add('<section id="accuracy"><h2>6　qwen3_0.6b fp32 vs int8_block64 精度（CPU，同一评估器）</h2>')
    add('<p class="muted">实际 int8：weight_block_quant bits=8 block_size=64 minmax quantized_parts=[decoder]（model.json）；不是 int8g32/int8g128。PPL 评测有自撰 348-token 语料 v1 与更大 738-token 跨领域语料 v2；任务为两套独立20题自撰填空式多选（共40题，后有复核）、另有3条生成样例；都是 pilot 小样本。</p>')
    ppl_rows = []
    for key, label in (("s512", "512（单窗）"), ("s128", "128（3窗）")):
        r = qp["results"][key]
        for mk, ml in (("fp32", "fp32"), ("int8_block64", "int8_block64")):
            j = r[mk]
            ppl_rows.append([label, ml, _fmt(j["ppl"], 6), _fmt(j["nll_sum"], 6), _e(j["predicted_tokens"]), _e(j["windows"])])
        ppl_rows.append([label, "<b>Δ int8−fp32</b>", "<b>%+.6f (%+.4f%%)</b>" % (r["delta_ppl"], r["delta_pct"]), "—", "—", "—"])
    add(_table(["seq_len", "模型", "PPL", "NLL sum", "预测tokens", "窗口数"], ppl_rows))
    add('<div class="warnbox"><b>PPL 解读：</b>seq512 上 int8 PPL 相对高 +0.5437%；seq128 相对低 −0.0921%%，逐窗差值 +1.60%%、+0.87%%、−3.70%% 符号翻转。绝对 PPL 对上下文长度敏感（68.8 vs 93.4），不能跨 seq_len 比。只能说明这份小语料上变化很小且方向不一致，<b>不能宣称无损或显著退化</b>。</div>'.replace("%%", "%"))
    add('<h3>更大语料 corpus_v2 复测（738 tokens，2–3窗）</h3>')
    ppl2_rows = []
    for key, label in (("s512", "512（2窗）"), ("s256", "256（3窗）")):
        r = qp2["results"][key]
        for mk, ml in (("fp32", "fp32"), ("int8_block64", "int8_block64")):
            j = r[mk]
            ppl2_rows.append([label, ml, _fmt(j["ppl"], 6), _fmt(j["nll_sum"], 6), _e(r["predicted_tokens"]), _e(r["windows"])])
        ppl2_rows.append([label, "<b>Δ int8−fp32</b>", "<b>%+.6f (%+.4f%%)</b>" % (r["delta_ppl"], r["delta_pct"]), "—", "—", "—"])
    add(_table(["seq_len", "模型", "PPL", "NLL sum", "预测tokens", "窗口数"], ppl2_rows))
    add('<div class="warnbox"><b>v2 观察：</b>seq512（predicted 736）fp32 48.706732 → int8 49.166922（<b>+0.460190，+0.9448%</b>），两窗均略高；seq256（predicted 735）fp32 51.804329 → int8 52.255171（<b>+0.450842，+0.8703%</b>），三窗全部略高（+1.81%、+0.40%、+0.35%）。相较 v1 的方向翻转，<b>更大自撰语料上 int8 有很小但一致的 PPL 代价</b>；仍不是无损，也不是显著崩塌；仅一份自撰语料、窗口数少、无重复/标准集，不能外推。</div>')
    fp, it = qt["fp32"], qt["int8_block64"]
    add('<h3>20题任务准确率（选项续写平均 NLL 最小者）</h3>')
    add(_table(["模型", "正确/总数", "准确率", "Wilson 95% CI", "eval s（含公共log-softmax）"], [
        ["fp32", "%d/%d" % (fp["correct"], qt["task_count"]), _fmt(fp["accuracy"] * 100, 1) + "%", "%.1f%%–%.1f%%" % (fp["wilson95"][0] * 100, fp["wilson95"][1] * 100), _fmt(fp["eval_seconds"], 2)],
        ["int8_block64", "%d/%d" % (it["correct"], qt["task_count"]), _fmt(it["accuracy"] * 100, 1) + "%", "%.1f%%–%.1f%%" % (it["wilson95"][0] * 100, it["wilson95"][1] * 100), _fmt(it["eval_seconds"], 2)],
    ]))
    p = qt["paired"]
    add('<p class="muted">差值 int8−fp32：<b>%+.1f 个百分点</b>；配对 both_correct=%d、both_wrong=%d、fp32_only=%d、int8_only=%d（%s）；McNemar 精确双侧 p=%.3f。<b>不能说 int8 更准，也不能说任务准确率无损</b>：v1 20题小样本/差2题不显著/区间重叠；独立第二套20题见下。</p>' % (
        qt["delta_accuracy_pp"], len(p["both_correct"]), len(p["both_wrong"]), len(p["fp32_only_correct"]), len(p["int8_only_correct"]), _e("、".join(p["int8_only_correct"])), p["mcnemar_exact_two_sided_p"]))
    add('<h3>独立第二套20题与合并40题（复核）</h3>')
    tv2_rows = []
    for label, s in (("v1（20题）", qtv2["sets"]["v1"]), ("v2（新20题）", qtv2["sets"]["v2"]), ("合并（40题）", qtv2["combined_40"])):
        tv2_rows.append([
            _e(label), "%d/%d = %.1f%%" % (s["fp32"]["correct"], s["task_count"], s["fp32"]["accuracy"] * 100),
            "%d/%d = %.1f%%" % (s["int8_block64"]["correct"], s["task_count"], s["int8_block64"]["accuracy"] * 100),
            "%+.1f pp" % s["delta_accuracy_pp"], "p=%.2f" % s["paired"]["mcnemar_exact_two_sided_p"],
        ])
    add(_table(["题集", "fp32", "int8_block64", "Δ(int8−fp32)", "McNemar 精确双侧"], tv2_rows))
    add('<div class="warnbox"><b>任务准确率复核：</b>v1 中 int8 多对2题（+10pp），但独立新写的 v2 中 fp32 多对1题（int8 60.0% vs fp32 65.0%，−5pp）；两套合并 fp32 26/40=65.0%% → int8 27/40=67.5%%（仅 +2.5pp，差1题），Wilson 95%% 区间 49.5–77.9%% vs 52.0–79.9%% 大幅重叠，McNemar p=1.0，不显著。<b>方向随题集翻转，不能宣称 int8 更准或有损失</b>；仍是自撰小样本评分，不是标准任务集。</div>'.replace("%%", "%"))
    add('<h3>生成样例（3条提示，greedy，定性只看）</h3>')
    gen_rows = []
    for r in qg.get("samples", []):
        gen_rows.append([_e(r["index"]), _e(r["prompt"]), _e(r["fp32_answer"]), _e(r["int8_answer"]), ("是" if r["exact_answer_match"] else "否") + " / 相似度%.2f" % r["char_similarity"]])
    add(_table(["#", "提示", "fp32 答案（去空think）", "int8 答案（去空think）", "一致?"], gen_rows))
    add('<p class="muted">前2条答案完全一致（Paris；17×23=391，均答对）；第3条中文解释语义相同但措辞不同。只有3条手写提示、未重复采样/未记录显式结束标志；<b>不能把措辞差异当质量下降</b>，也不是准确率基准。</p>')
    add('<p class="tag">来源：<code>results/v2/analysis/qwen3-int8-ppl-pilot.{md,json}</code>、<code>qwen3-int8-ppl-v2-pilot.{md,json}</code>、<code>qwen3-task-accuracy-pilot.{md,json}</code>、<code>qwen3-task-accuracy-v2-pilot.{md,json}</code>、<code>qwen3-generation-pilot.{md,json}</code>；原始 run：<code>results/v2/20261223-ppl-qwen3-*</code>、<code>20261223-task-qwen3-*</code>、<code>20261223-task2-qwen3-*</code>、<code>20261223-gen-qwen3-*</code>。</p></section>')

    # audit / limitations
    add('<section id="limits"><h2>7　证据审计、局限与下一步</h2>')
    excluded = [x for x in ev.get("ingest_audit", {}).get("steady", []) if not x.get("included")]
    if excluded:
        add("<p><b>自动 ingest 排除的稳态 run（保留不删）：</b></p><ul>")
        for x in excluded:
            add("<li><code>%s</code>：%s</li>" % (_e(x.get("run_id")), _e("、".join(x.get("reasons", [])))))
        add("</ul>")
    add("<ul>")
    for t in [
        "主阳性结果仅一台 RTX 4060 Laptop 上 vgg16 的 5冷+5稳态（+14.62%）；不能外推所有模型/机型/室温。",
        "resnet18 fp32已补全5+5（均值+12.63%，但分布不再完全分离、CV5.52%/7.06%）；新增int8 5+5（冷→热+9.18%），两者均无0x20；int8稳态1.40442ms比fp32 1.21542ms慢约15.55%，不能说int8更快；resnet18精度未测、机制未定。",
        "逐层 profiling 均为NCNN_BENCHMARK插桩构建、仅相对归因；Vulkan已于2026-12-24冷却后补到resnet18/vgg16有效重测（主表r2），vgg16 r1显示端到端host长尾；12-23污染run仍REJECTED。",
        "精度：实际 int8 只有 block64 变体；348-token v1、738-token v2、两套独立20题任务（共40题）与3条生成样例均为自撰小样本，无标准任务集/重复置信区间；v1 PPL方向翻转、v2 PPL小幅一致升高约0.9%，v1/v2任务方向翻转、合并+2.5pp不显著，不能下“无损/更准”结论。",
        "真实advisor首次给出resnet18 fp32 vs int8比较型推荐（balanced→fp32；性能/热only，accuracy未测，不能称整体最优）；四种预设偏好均fp32，仅latency权重份额<约12.4%才翻int8；vgg16仍单条valid、CPU热稳态候选仍缺、qwen3有精度无稳态速度故仍insufficient；权重仍为启发式。",
    ]:
        add("<li>%s</li>" % _e(t))
    add("</ul>")
    add('<div class="note"><b>下一步：</b>已补有效Vulkan逐层profiling；继续补 CPU 热稳态/多后端候选、标准任务/重复精度与生成样例，更新答辩PPT/视频中的旧“Vulkan未完成”表述；按官方模板填正式申报书/团队信息。官方报名/提交状态未定，不承诺获奖。</div>')
    add("</section>")
    add('<footer>nninsight report generator · 纯标准库、自包含 HTML（无外部字体/CDN/JS）· 每个数字可回到 <code>results/v2</code> 与 <code>docs/</code> 中的脚本/run。生成器：<code>python -m nninsight report --out results/v2/analysis/nninsight_report.html</code></footer>')
    add("</div></body></html>")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path
