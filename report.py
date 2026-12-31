"""Build a self-contained, offline Go2 results page from the trial logs."""
import argparse
import base64
import csv
import html
import json
import math
from pathlib import Path
from statistics import median
from string import Template


VERSIONS = ("V0", "V2", "V3")
CONDITIONS = ("x", "y", "yaw_deg", "mu", "push_tick", "push_N")
SCORES = ("end_x", "end_y", "end_dist", "hold_dist", "hold_yaw", "hold_speed",
          "z_min", "tilt_max")
REASONS = {"distance": "距离", "yaw": "朝向", "speed": "速度", "height": "高度", "tilt": "倾角"}


def read(path):
    """Retain the original seed strings, including values outside JS integer range."""
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def paired(path, seeds, stress):
    items = {str(seed): {} for seed in seeds}
    if not items or len(items) != len(seeds):
        raise ValueError(f"{path}: empty or duplicate draw")
    for row in read(path):
        seed = row["seed"]
        group = items[seed]
        version = row["version"]
        if version not in VERSIONS or version in group or row["stress"] != str(stress):
            raise ValueError(f"{path}: unexpected record for {seed}/{version}")
        values = {key: float(row[key]) for key in CONDITIONS + SCORES}
        if not all(map(math.isfinite, values.values())):
            raise ValueError(f"{path}: nonfinite result for {seed}/{version}")
        scenario = {key: values[key] for key in CONDITIONS}
        if group.setdefault("scene", scenario) != scenario:
            raise ValueError(f"{path}: mismatched conditions for {seed}")
        failed = row["failure"]
        if row["ok"] != str(not failed):
            raise ValueError(f"{path}: inconsistent score for {seed}/{version}")
        reason = "、".join(REASONS[k] for k in failed.split("+")) if failed else ""
        group[version] = {key: values[key] for key in SCORES} | {"reason": reason}
    if any(set(group) != {"scene", *VERSIONS} for group in items.values()):
        raise ValueError(f"{path}: missing paired records")
    return [dict(seed=seed, **group) for seed, group in items.items()]


def dev_rows(folder):
    revisions = (
        ("定时起步", "让对角腿交替迈步，按时钟收步。观察到机器人能站稳，但实际前进距离很短。"),
        ("改善抬脚和跟踪", "将摆腿时间占比从 40% 调到 50%，抬脚目标由 5.5 增至 7.5 厘米。加入关节速度跟踪和阻尼补偿。"),
        ("重新校准行程", "按实测进度提高步幅参数，收步结束时间从 5.3 秒延至 7.7 秒。纵向行程接近目标，横向仍有偏差。"),
        ("按位姿纠偏", "读取当前位置与朝向，给每条腿不同的落脚目标。接近终点后减速，距离和朝向都进入范围才收步。"),
    )
    rows = []
    for index, (name, description) in enumerate(revisions):
        trials = read(folder / f"dev-V{index}.csv")
        if sorted(int(r["seed"]) for r in trials) != list(range(20)):
            raise ValueError(f"Unexpected development seeds in V{index}")
        passed = sum(t["ok"] == "True" for t in trials)
        dist = median(float(t["end_dist"]) for t in trials) * 100
        rows.append(f'<li><div><b>V{index}</b><strong>{name}</strong>'
                    f'<span class="num">{dist:.1f} cm · {passed}/{len(trials)}</span></div>'
                    f'<p>{description}</p></li>')
    return "".join(rows)


def diagnostic(folder, main):
    path = folder / "exploratory.csv"
    if not path.exists():
        return ""
    trials = read(path)
    expected = sorted(r["seed"] for r in main)

    def condition(name):
        rows = [r for r in trials if r["condition"] == name]
        if sorted(r["seed"] for r in rows) != expected:
            raise ValueError(f"Incomplete post-hoc comparison for {name}")
        return rows

    no_push = condition("no_push")
    peak = median(float(r["max_delta_y_m"]) for r in no_push) * 100
    n = len(main)
    lines = [("理想定位", sum(not r["V3"]["reason"] for r in main),
              100 * median(r["V3"]["end_dist"] for r in main))]
    for bias in (10, 15):
        cases = condition(f"ahead_{bias}cm")
        lines.append((f"多报 {bias} cm", sum(r["ok"] == "True" for r in cases),
                      100 * median(float(r["end_dist"]) for r in cases)))
    bars = "".join(
        f'<div class="bar"><span>{name}</span><b>{dist:.2f} cm</b><span>通过 {passed}/{n}</span>'
        f'<div><i style="width:{min(100, dist*4):.2f}%;background:var(--{"warm" if dist > 15 else "blue"})"></i></div></div>'
        for name, passed, dist in lines
    )
    return f"""<section>
<div class="kicker">03 / POST-HOC CHECK</div>
<h2>定位把进度多报 15 厘米，机器人会提前停下</h2>
<p class="sub">事后诊断 · 复用主测试的 {n} 组场景，仅检查 V3，单独统计。</p>
<div class="split" style="margin-top:24px">
<div><h3>侧推实际带来多大的偏移？</h3>
<p>去掉侧推后重新仿真，逐时刻比较同一场景下有无侧推的横向位置。每组先取绝对差的峰值，再对全部场景取中位数，结果为 <strong>{peak:.2f} 厘米</strong>。这个幅度只代表本次主测试的扰动。</p>
<p style="margin-top:12px">接着保留侧推，让控制器从起步到结束一直高估世界坐标 X，评分仍取仿真中的真实位置。控制器以为自己更接近目标，因而提早收步。两档偏差只能揭示这一失效现象，尚未测出精确临界值。</p></div>
<div><h3>终点误差中位数</h3>{bars}
<p class="sub">横线量程为 0–25 厘米，竖线标出目标半径 15 厘米。通过次数按完整规则计算。记录见 <code>results/exploratory.csv</code>。</p></div>
</div></section>"""


def follow_up(folder, main_draw):
    meta = json.loads((folder / "offset-draw.json").read_text(encoding="utf-8"))
    expected = list(map(str, meta["seeds"]))
    if len(expected) != 100 or len(set(expected)) != 100 or set(meta["seeds"]) & set(main_draw["primary"] + main_draw["stress"]):
        raise ValueError("Follow-up requires a fresh sample")
    trials = read(folder / "offset.csv")
    rows, totals = [], {}
    for condition, label in (("clean", "理想定位"), ("plus15", "固定多报 15 cm"),
                             ("minus15", "固定少报 15 cm"), ("drift", "每秒累积 +2.5 cm")):
        cells = []
        for version in ("V3", "V4"):
            subset = [r for r in trials if r["version"] == version and r["condition"] == condition]
            if [r["seed"] for r in subset] != expected:
                raise ValueError("Incomplete follow-up record")
            center = median(float(r["end_dist"]) for r in subset) * 100
            passes = sum(r["ok"] == "True" for r in subset)
            totals[condition, version] = passes
            style = "ok" if passes >= 90 else "fail"
            cells.append(f'<td class="{style}">{passes}/100<small>{center:.2f} cm</small></td>')
        rows.append(f'<tr><th>{label}</th>{"".join(cells)}</tr>')
    return f"""<section id="offset">
<div class="kicker">04 / FOLLOW-UP</div>
<h2>记住起点，能消除哪种误差？</h2>
<p class="sub">另一次冻结后，重抽 100 个场景。每个场景分别测试四种定位条件，按同一套标准计分。</p>
<div class="split" style="margin-top:24px">
<div><h3>只改控制器收到的前进距离</h3>
<p>V4 记住第一次读数。之后每次都减去它，再把走过的距离交给 V3。固定误差在相减时抵消。起点与原点最多相差 5 厘米，这部分误差仍会保留。评测始终对准世界坐标里的同一个目标。</p>
<p style="margin-top:12px">如果误差随时间增长，起步时的读数无法解释后来的漂移。每秒多报 2.5 厘米时，<strong>V3 通过 {totals['drift', 'V3']}/100，V4 通过 {totals['drift', 'V4']}/100</strong>。</p></div>
<div><h3>通过次数与终点误差中位数</h3>
<table class="offset-table"><thead><tr><th>世界坐标 X</th><th>V3 原读数</th><th>V4 减起点</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
<p class="sub">这里人为改变定位读数。物理引擎和评分使用真实仿真位置。数据见 <code>results/offset.csv</code>。</p></div>
</div></section>"""


def build(folder, video):
    draw = json.loads((folder / "draw.json").read_text(encoding="utf-8"))
    main = paired(folder / "main.csv", draw["primary"], False)
    stress = paired(folder / "stress.csv", draw["stress"], True)
    n = len(main)
    counts = [sum(not r[v]["reason"] for r in main) for v in VERSIONS]
    delta = sum(bool(r["V2"]["reason"]) and not r["V3"]["reason"] for r in main)
    lost = sum(not r["V2"]["reason"] and bool(r["V3"]["reason"]) for r in main)
    stress_ok = sum(not r["V3"]["reason"] for r in stress)
    clip = ""
    if video:
        encoded = base64.b64encode(video.read_bytes()).decode("ascii")
        clip = ('<figure><video controls playsinline muted preload="metadata" '
                'aria-label="首个主测试场景的仿真对照回放" '
                f'src="data:video/mp4;base64,{encoded}"></video>'
                '<figcaption>主测试第 1 组 · 同条件仿真回放</figcaption></figure>')
    data = json.dumps([main, stress], ensure_ascii=False, separators=(",", ":"))
    return Template(PAGE).substitute(
        video=clip, hero="with-video" if clip else "", n=n, total=len(stress),
        main_ok=counts[2], stress_ok=stress_ok, base_ok=counts[0], timed_ok=counts[1],
        delta=delta, lost=lost,
        v2dist=f'{100 * median(r["V2"]["end_dist"] for r in main):.1f}',
        v3dist=f'{100 * median(r["V3"]["end_dist"] for r in main):.1f}',
        iterations=dev_rows(folder), diagnosis=diagnostic(folder, main),
        offset=follow_up(folder, draw),
        offset_freeze=html.escape(json.loads((folder / "offset-draw.json").read_text(encoding="utf-8"))["freeze"]),
        freeze=html.escape(str(draw["freeze"])),
        data=data.replace("<", r"\u003c"),
    )


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Go2 侧推与停步实验 · MuJoCo 仿真</title>
<style>
*{box-sizing:border-box}
:root{--ink:#111f2f;--sub:#506071;--blue:#005fbc;--warm:#bd411c;--border:#cfd8df;--dim:#eef3f6}
body{margin:0;background:#fafbf9;color:var(--ink);font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1050px,90%);margin:auto}
h1,h2,h3,p,figure{margin:0}h1,h2,h3{line-height:1.25;letter-spacing:-.02em}
header,.row,.choices,.legend,.tag,li div,.controls{display:flex;align-items:center;gap:12px}
header{border-bottom:2px solid;min-height:72px;font-weight:650;justify-content:space-between}
.tag:before{content:"";height:12px;width:12px;background:var(--blue);transform:rotate(45deg)}
.tag,.num,code{font-family:ui-monospace,"SFMono-Regular",Consolas,monospace}
a{color:var(--blue);text-underline-offset:4px}a:hover{color:var(--warm)}
header a{font-weight:500;font-size:14px}
section{padding:44px 0 48px;border-bottom:1px solid var(--border)}
.hero{display:grid;align-items:center;gap:6%}.hero.with-video{grid-template-columns:1.55fr 1fr}
.warning{display:inline-block;line-height:1.5;color:#683500;background:#fff0cf;padding:4px 10px;border-radius:4px;font-size:14px;font-weight:650;margin-bottom:16px}
h1{font-size:clamp(32px,4.1vw,54px);margin-bottom:16px}
.lead{font-size:18px;max-width:38em;line-height:1.75}
.sub,small,figcaption,footer,li p{color:var(--sub)}.sub,figcaption,footer{font-size:14px}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);margin:26px 0 16px;gap:14px}
.metrics>div{border-top:2px solid var(--border);padding-top:12px;font-size:14px}
.metrics>div:last-child{border-color:var(--blue);color:var(--blue)}
.metrics b{font-size:clamp(30px,4vw,48px);letter-spacing:-.04em;display:block;line-height:1.4}
.metrics b span{font-size:50%;font-weight:500;color:var(--sub);letter-spacing:0}
video{display:block;width:100%;aspect-ratio:4/5;background:#111f2f;border-radius:8px}
figcaption{text-align:center;margin-top:8px}
h2{font-size:clamp(25px,3vw,34px);margin-bottom:14px}
h3{font-size:19px;margin-bottom:10px}.kicker{color:var(--blue);font:650 13px/1.6 ui-monospace,monospace;margin-bottom:10px;letter-spacing:.05em}
.row{justify-content:space-between;flex-wrap:wrap}.row h2{margin:0}
ol{list-style:none;margin:24px 0 0;padding:0}li{border-top:1px solid var(--border);padding:20px 0 6px}li+li{margin-top:12px}
li b{background:var(--dim);font:650 15px/30px ui-monospace,monospace;padding:0 10px;border-radius:4px}
li:last-child b{background:var(--blue);color:white}li strong{font-size:18px}
li span{margin-left:auto;font-size:15px}
li p{padding-left:50px;margin-top:6px;max-width:53em}
.split{display:grid;grid-template-columns:1fr 1fr;gap:32px}
.bar{display:grid;grid-template-columns:1fr 1fr auto;margin:16px 0;align-items:center;gap:8px;font-size:14px}
.bar div{background:#e4ebef;position:relative;grid-column:1/-1;height:10px}
.bar i{display:block;height:100%}.bar div:after{content:"";position:absolute;top:-4px;bottom:-4px;width:2px;left:60%;background:var(--ink)}
.choices{background:var(--dim);border-radius:8px;gap:0;padding:4px}
button,select{cursor:pointer;background:white;border:1px solid var(--border);border-radius:6px;color:var(--ink);font:inherit;font-size:14px;min-height:40px;padding:4px 11px}
button:focus-visible,select:focus-visible{outline:3px solid #82bfff;outline-offset:2px}
button:hover,select:hover{border-color:var(--blue)}.choices button{background:transparent;border:0;font-weight:650}
.choices button[aria-pressed=true]{background:var(--ink);color:white}
.choices button:hover{color:var(--blue)}.choices button[aria-pressed=true]:hover{color:white}
#range{margin:12px 0 22px}
.comparison{display:grid;grid-template-columns: .92fr 1.08fr;align-items:start;gap:4%}
.legend{font-size:13px;flex-wrap:wrap;justify-content:center}
.timed{color:var(--warm)}.feedback{color:var(--blue)}
#scatter{width:100%;display:block;max-width:500px;margin:auto;touch-action:manipulation;cursor:crosshair}
.controls{gap:6px;flex-wrap:wrap;margin:12px 0}.controls select{min-width:0;max-width:100%;flex:auto;width:0}
#seed{font:14px/1.5 ui-monospace,monospace}#where{font-size:14px;min-height:52px;color:var(--sub)}
.box{padding:18px;background:white;border:1px solid var(--border);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:14px}
.offset-table small{display:block;font-size:13px;font-weight:400}.offset-table td{width:29%}
.offset-table{margin:0 0 12px}.offset-table th{font-size:13px}
.anchor-link{display:inline-block;margin-top:14px;font-size:15px}
th,td{text-align:right;padding:7px 3px;border-bottom:1px solid #e0e6eb}
th:first-child,td:first-child{text-align:left}th:first-child{font-weight:500}
td{width:21%}tbody tr:last-child>*{border:0}td.fail{color:#a13414;font-weight:650}td.ok{color:#006845;font-weight:650}
.box .row{gap:8px}.box h3{margin:0}.box p.sub{margin-top:10px}
#status{margin-top:18px;padding:14px 16px;background:var(--dim);border-left:3px solid var(--blue);font-size:15px}
footer{padding:26px 0 40px}code{overflow-wrap:anywhere}
@media(max-width:840px){
.comparison{grid-template-columns:1fr;gap:22px}.hero.with-video{gap:4%;grid-template-columns:1.25fr 1fr}
.lead{font-size:16px}.metrics{gap:8px}.metrics>div{font-size:13px}
}
@media(max-width:690px){
main{width:91%}header{min-height:58px}.tag{font-size:13px;gap:7px}header a{font-size:13px}
section{padding:29px 0 32px}.hero.with-video,.split{grid-template-columns:1fr;gap:24px}
figure{width:min(100%,395px);margin:auto}.metrics{margin-top:20px}.metrics b{font-size:32px}
li div{flex-wrap:wrap;gap:6px 9px}li p{padding-left:0;font-size:15px}li strong{font-size:16px}
li span{font-size:13px}li b{font-size:13px;padding:0 7px}
.box{padding:12px}#seed{font-size:12px;padding:3px 5px}table{font-size:13px}
td{width:20%}th,td{padding:7px 2px}.controls button{padding:3px 8px}#range{margin-bottom:15px}
.legend{gap:9px;font-size:12px}.warning{font-size:13px}
}
@media print{.controls,.choices,video,figcaption{display:none}.hero.with-video{grid-template-columns:1fr}section{break-inside:avoid}}
</style></head><body>
<main>
<header><span class="tag">GO2 / MUJOCO</span><a href="https://x.com/Trinkle23897/status/2138391328027443515" rel="noopener noreferrer" target="_blank">翁家翌的挑战 ↗</a></header>
<section class="hero $hero">
<div><span class="warning">仅仿真 · 真机未测试</span>
<h1>Go2 走向两米外的目标，<br>侧推后能否停稳？</h1>
<p class="lead">机器人途中会受到一次随机侧推。V0 和 V2 按时钟收步，V3 根据位置和朝向调整四只脚的落点，再减速停下。</p>
<div class="metrics">
<div>V0 初版<b>$base_ok<span> / $n</span></b></div>
<div>V2 定时收步<b>$timed_ok<span> / $n</span></b></div>
<div>V3 位姿反馈<b>$main_ok<span> / $n</span></b></div>
</div>
<p class="sub">以上为冻结策略后，在同一批随机场景中的主测试通过次数。V1 只用于开发。主测试的预设目标为至少 90%。</p>
<p style="margin-top:16px">从 V2 到 V3，终点距离误差的中位数从 <strong>$v2dist 厘米</strong>变为 <strong>$v3dist 厘米</strong>。有 $delta 组由失败转为通过，$lost 组由通过转为失败。</p>
<a href="#offset" class="anchor-link">定位多报 15 厘米后，V4 如何纠偏？ ↓</a>
</div>$video
</section>
<section>
<div class="kicker">01 / DEVELOPMENT</div>
<h2>从迈不开腿到按位置收步</h2>
<p>开发时，代码助手在相同的 20 个场景中检查运动记录，再修改控制代码。每行列出终点误差中位数和通过次数。开发结果单独统计。</p>
<ol>$iterations</ol>
</section>
<section id="compare">
<div class="kicker">02 / PAIRED TESTS</div>
<div class="row"><h2>同一场景里的终点偏差</h2>
<div class="choices" aria-label="选择测试集"><button data-set="0" aria-pressed="true">主测试 · $n</button><button data-set="1" aria-pressed="false">压力测试 · $total</button></div></div>
<p id="range" class="sub"></p>
<noscript>在浏览器中启用 JavaScript 后可按随机种子查看每次测试。</noscript>
<div class="comparison">
<div>
<div class="legend"><b class="timed">● V2 定时</b><b class="feedback">◆ V3 反馈</b><span>◯ 15 cm 目标圈</span></div>
<svg id="scatter" role="img" viewBox="0 0 430 430" aria-label="终点相对目标的偏差，横轴向前，纵轴向左，单位为厘米"></svg>
<p class="sub">每个点表示第 10 秒的机身位置，原点是目标。点击点可查看这组数据，深色外圈标出当前选择。蓝色点高度重合，可按种子逐一查看。最终判定还要检查最后一整秒的表现。</p>
</div>
<div class="box">
<div class="row"><h3>逐次记录</h3>
<select id="filter" aria-label="筛选失败记录"></select></div>
<div class="controls"><button id="prev" aria-label="上一组">←</button>
<select id="seed" aria-label="按编号和随机种子选择"></select><button id="next" aria-label="下一组">→</button></div>
<div id="where" aria-live="polite"></div>
<table><thead><tr><th>观测项</th><th>V0</th><th class="timed">V2</th><th class="feedback">V3</th></tr></thead>
<tbody id="scores"></tbody></table>
<p class="sub">9–10 秒取距离、朝向绝对值和水平速率的最大值。高度和倾角检查全程。表中数字经四舍五入，使用原始精度判分。</p>
</div>
</div>
<div id="status" aria-live="polite"></div>
</section>
$diagnosis
$offset
<section>
<div class="kicker">PROTOCOL</div>
<h2>通过标准与实验边界</h2>
<div class="split">
<div><h3>每 4 毫秒检查一次</h3>
<p>机身高度全程至少 18 厘米，倾角不超过 40°。最后 1 秒的全部 251 个采样点都要在目标半径 15 厘米内，朝向偏差不超过 12°，水平速率不超过 10 厘米/秒。</p>
<p style="margin-top:12px">起点前后随机偏移最多 5 厘米，左右最多 14 厘米，初始朝向最多偏离 12°。在第 2 至 3.5 秒之间，机身受到持续 0.1 秒的侧推。控制器看不到侧推计划。</p></div>
<div><h3>换到更滑的地面、承受更大的推力</h3>
<p>独立压力测试中，V3 通过了 $stress_ok / $total 组。这组同时改变摩擦系数和侧推力度，无法单独归因。结果不计入主测试。</p>
<p style="margin-top:12px">使用 MuJoCo 的 Go2 模型、理想里程计和 12 个关节的扭矩控制，行走逻辑不调用神经网络。实物上的传感误差、执行延迟和首次迁移表现仍待测量。</p></div>
</div>
</section>
<footer>主测试冻结版本 <code>$freeze</code><br>定位实验冻结版本 <code>$offset_freeze</code><br>原始记录见复现包内的 <code>results/</code>。视频由首个主测试场景的关节角和机身位姿绘制。</footer>
</main>
<script>
const tests=$data;
const byId=id=>document.getElementById(id);
const seed=byId("seed"), filter=byId("filter"), plot=byId("scatter");
const versions=["V0","V2","V3"];
let group, points=[], filtered=[];
const signed=(v,p)=>(v>0?"+":"")+v.toFixed(p);
function selectGroup(index){
  group=tests[index];
  document.querySelectorAll("[data-set]").forEach(b=>b.setAttribute("aria-pressed",String(+b.dataset.set===index)));
  const pass=v=>group.filter(x=>!x[v].reason).length;
  const desc=index?"脚底摩擦系数 0.30–0.50，侧推 75–110 N":"脚底摩擦系数 0.65–1.00，侧推 24–42 N";
  byId("range").textContent=desc+"。每组固定起点、朝向、摩擦系数和侧推条件。";
  byId("status").textContent=(index?"压力测试":"主测试")+"共 "+group.length+" 组。"+
    versions.map(v=>v+" 通过 "+pass(v)+" 组").join("，")+"。";
  filter.replaceChildren(new Option("全部 "+group.length+" 组",""));
  for(const v of [...versions].reverse()){
    const n=group.length-pass(v);
    const op=new Option(v+" 失败 "+n+" 组",v); op.disabled=!n; filter.add(op);
  }
  applyFilter();
}
function applyFilter(){
  filtered=group.filter(d=>!filter.value||d[filter.value].reason);
  seed.replaceChildren(...filtered.map(d=>new Option("#"+String(group.indexOf(d)+1).padStart(3,"0")+" · "+d.seed,d.seed)));
  render();
}
function scatter(d){
  const pts=filtered.flatMap(r=>["V2","V3"].map(v=>({x:(r[v].end_x-2)*100,y:r[v].end_y*100,v,r})));
  const max=Math.max(50,...pts.map(p=>Math.max(Math.abs(p.x),Math.abs(p.y))));
  const tick=Math.ceil(max/20)*10, k=165/(2*tick), X=x=>226+x*k,Y=y=>202-y*k;
  let s='<rect x="49" y="25" width="354" height="354" rx="5" fill="#f1f4f6"/>';
  for(let i=-2;i<=2;i++){
    const n=i*tick,x=X(n),y=Y(n);
    s+='<path d="M'+x+' 25V379 M49 '+y+'H403" stroke="'+(i?"#dce4e9":"#a3b2be")+'"/>';
    s+='<g fill="#506071" font-size="13"><text x="'+x+'" y="397" text-anchor="middle">'+n+'</text>'+
       '<text x="43" y="'+(y+4)+'" text-anchor="end">'+n+'</text></g>';
  }
  s+='<g fill="#354757" font-size="14"><text x="49" y="16">向左 ↑ · cm</text><text x="403" y="421" text-anchor="end">向前 → · cm</text></g>';
  s+='<circle cx="226" cy="202" r="'+(15*k)+'" stroke="#178460" stroke-dasharray="4 3" fill="#bdeedb" fill-opacity=".55"/>';
  s+='<path d="M220 202H232M226 196V208" stroke="#153e32" stroke-width="1.8"/>';
  points=pts.map(p=>({...p,px:X(p.x),py:Y(p.y)}));
  for(const p of [...points].sort((a,b)=>Number(a.r===d)-Number(b.r===d))){
    const selected=p.r===d;
    s+='<g transform="translate('+p.px+' '+p.py+')" opacity="'+(selected?1:.55)+'">';
    if(selected) s+='<circle r="9" stroke="#111f2f" stroke-width="1.7" fill="white"/>';
    s+=p.v==="V2"?'<circle r="4" fill="#bd411c"/>':'<path d="M0 -5L5 0L0 5L-5 0Z" fill="#005fbc"/>';
    s+='</g>';
  }
  plot.innerHTML=s;
}
function render(){
  const d=filtered[seed.selectedIndex], a=d.scene;
  byId("where").textContent="起点 ("+signed(a.x*100,1)+", "+signed(a.y*100,1)+") cm，朝向 "+signed(a.yaw_deg,1)+
    "°，摩擦系数 "+a.mu.toFixed(3)+"。第 "+(a.push_tick*.004).toFixed(3)+" 秒向"+(a.push_N>0?"左":"右")+"推 "+Math.abs(a.push_N).toFixed(1)+" N。";
  const rows=[["终点误差 cm","end_dist",100],["末秒距离 cm","hold_dist",100],["末秒朝向 °","hold_yaw",1],
    ["末秒速率 cm/s","hold_speed",100],["最低高度 cm","z_min",100],["最大倾角 °","tilt_max",1]];
  byId("scores").innerHTML=rows.map(([name,key,m])=>"<tr><th>"+name+"</th>"+versions.map(v=>"<td>"+(d[v][key]*m).toFixed(2)+"</td>").join("")+"</tr>").join("")+
    "<tr><th>未达标项</th>"+versions.map(v=>'<td class="'+(d[v].reason?"fail":"ok")+'">'+(d[v].reason||"通过")+"</td>").join("")+"</tr>";
  scatter(d);
}
plot.onclick=e=>{
  const q=new DOMPoint(e.clientX,e.clientY).matrixTransform(plot.getScreenCTM().inverse());
  const distance=p=>Math.hypot(p.px-q.x,p.py-q.y);
  const nearest=points.reduce((a,b)=>distance(a)<distance(b)?a:b);
  if(distance(nearest)<18){seed.value=nearest.r.seed;render()}
};
document.querySelectorAll("[data-set]").forEach(b=>b.onclick=()=>selectGroup(+b.dataset.set));
filter.onchange=applyFilter; seed.onchange=render;
function step(n){seed.selectedIndex=(seed.selectedIndex+n+filtered.length)%filtered.length;render()}
byId("prev").onclick=()=>step(-1); byId("next").onclick=()=>step(1);
selectGroup(0);
</script>
</body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("video", type=Path, nargs="?")
    args = parser.parse_args()
    args.output.write_text(build(args.results, args.video), encoding="utf-8")
