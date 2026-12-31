# Go2 侧推后停步 · Heuristic Learning 仿真实验

[English](README.md) · [完整视频](media/Go2-side-push.mp4) · [下载离线交互报告](https://github.com/Angrycain/heuristic-learning-go2/raw/refs/heads/main/report.html) · [主测试记录](results/main.csv) · [定位实验](results/offset.csv)

**仅在 MuJoCo 验证，真机试验 0 次。** 对应[翁家翌的移动控制挑战](https://x.com/Trinkle23897/status/2138391328027443515)第 3、4 条的仿真迭代。动作和评分门槛由本实验自定。目标在世界坐标 (2, 0) 米，机身受到一次 100 毫秒的随机侧推后，需要到点停稳。

主测试中，校准步幅与时长后通过 24/100 次。加入位置和朝向反馈后通过 100/100 次。最有用的反例来自定位误差。控制器一路多读 15 厘米就提前停下。记住第一帧、改用相对行程可以抵消固定误差，随时间增加的漂移仍然会让它失效。

<p align="center">
  <img src="media/preview.gif" width="460" alt="同一仿真场景中，定时步态 V0 行进不足，带有位姿反馈的 V3 到达目标并停稳。" />
</p>

## 从失败到改代码

OpenAI Codex 参与编写、读取仿真输出、诊断、修改与复核。没有训练神经网络，运行控制器时无需语言模型或 API。未独立核实此次会话模型构建版本的公开可用性。下面给出观测、做出的决策、可检验的代码改动与结果。开发阶段只用种子 0 至 19。

| 版本与 Git 提交 | 观测与改动 | 20 次开发通过数 | 终点误差中位数 |
|---|---|---:|---:|
| V0 · c425f0c | 对角小跑、关节位置 PD、定时收步。开发样本 0 的左前脚落地时间长，实际前进很少 | 0 | 183.4 cm |
| V1 · c6cd5dc | 把摆腿时间从周期的 40% 加到 50%，抬脚目标从 5.5 加到 7.5 cm，跟踪目标关节速度并补偿模型阻尼 | 0 | 108.0 cm |
| V2 · a5d6c1b | 根据实际行程重标定步幅和时长。X 终点中位数到 2.004 m，但最远横向偏离约 42 cm | 8 | 17.8 cm |
| V3 · 2efb704 | 用估计位姿将平面误差转换到机身坐标，分别改变每只脚的前后和横向移动，校正朝向并接近目标减速 | 20 | 4.6 cm |

[主协议](PROTOCOL.md)先于第一条开发轨迹提交在 c81be87。主测试冻结提交为 `34270c9f57d52c28a1f31fae018f34a5670e2c10`。之后用系统随机源抽取互不重叠的新种子，[清单](results/draw.json)单独提交在 7b6a3f1，评测结果提交在 a4b9445。Git 历史记录了本地顺序，未做外部公证。

## 事先约定的评分

每次 10 秒，底层物理步长 2 毫秒，控制与评分间隔 4 毫秒。全程机身高度至少 18 cm、倾角至多 40°。第 9 到 10 秒的 251 个采样点必须同时满足水平距离不超过 15 cm、朝向偏差不超过 12°、水平速率不超过 10 cm/s。终点误差为第 10 秒与目标的水平距离。任何一个判据失效即判失败。

| 同一组条件下的对照 | V0 定时 | V2 已校准定时 | V3 位姿反馈 |
|---|---:|---:|---:|
| 主测试 · 摩擦 0.65–1.00、侧推 24–42 N | 0/100 | 24/100 | 100/100 |
| 主测试终点误差中位数 | 183.6 cm | 23.3 cm | 4.6 cm |
| 独立压力测试 · 摩擦 0.30–0.50、侧推 75–110 N | 0/30 | 0/30 | 30/30 |

三个版本复用各场景相同的初始位置、朝向、摩擦和外力。V3 在主测试中过关的 100 次里有 76 次是 V2 失败的场景。成绩说明这组闭环控制改动有效。没有单独分离每个参数的贡献，压力组同时改变了两项条件。

## 定位反例与第二次冻结

完成主测试后，保持其种子不变做[事后诊断](results/exploratory.csv)。去掉侧推再配对比较，每条轨迹横向差绝对值的峰值中位数为 2.11 cm。主测试的侧推较轻，结果不支持泛化到剧烈撞击。保留侧推，给 V3 前向定位读数固定加 10 cm 时通过 100/100，固定加 15 cm 时通过 0/100，终点误差中位数约 19.53 cm。

[新假设和预定对照](OFFSET.md)针对这个失败。V4 用当前读数减去初始读数，把结果交给原封不动的 V3。起点的真实 X 在 ±5 cm 内，因此代价是至多 5 cm 的起点误差。Y 和朝向仍依靠理想测量。世界目标、真实起点、计分方式均不变。V4 未获得偏差类型和数值。

第二次冻结在 `9f12ae86e8cc6db070cad1a7ae596e4e7fc88d93`，新种子清单在 69cc456。下面每行重用第二批的 100 个场景，表中为通过次数和终点误差中位数，各行分别统计。

| 传给控制器的前向定位 | V3 | V4 |
|---|---:|---:|
| 理想定位 | 100/100 · 4.63 cm | 100/100 · 4.23 cm |
| 固定多报 15 cm | 0/100 · 19.50 cm | 100/100 · 4.23 cm |
| 固定少报 15 cm | 100/100 · 10.49 cm | 100/100 · 4.23 cm |
| 每秒增加 2.5 cm 误差 | 0/100 · 22.05 cm | 0/100 · 22.08 cm |

负向偏差的表现不同，因为 V3 本来就停在目标前方约 4.6 cm。减去初值对时变漂移无效。此处的 100 次是模拟同一误差模式的重复测试，不能代表实际传感器误差分布。

## 复现

本次环境为 macOS arm64、CPython 3.12.3、MuJoCo 4.2.0、NumPy 2.2.4、Pillow 12.3.0。只渲染视频时需要系统 ffmpeg 支持 libx264。仿真无需 GPU 或 OpenGL 窗口。从项目目录执行以下命令，复跑请使用新的空输出目录。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_sim
python verify.py --extended
python dev.py V3
python evaluate.py replay results/draw.json replay --jobs 5
python sensitivity.py results replay/exploratory.csv
python offset.py replay results/offset-draw.json replay
python verify.py --extended --compare replay
```

`verify.py` 对照清单，直接从 390 条主测试和压力测试轨迹重算指标及判定，并核对演示样本。加 `--extended` 可检查另 1,100 行实验的条件和判定以及首组偏差样本。加 `--compare replay` 要求复跑的全部 CSV 记录和完整轨迹哈希一致。浮点运算和物理引擎随平台变化，跨平台时应单独比较数值和判定，不保证逐字节一致。若有 Git 历史可运行 `python verify.py --extended --git` 对照两次冻结的原始文件。全新抽样命令仅用于另建实验，复现使用已有清单。

```bash
python render.py results/demo.json Go2-side-push.mp4
python report.py results Go2.html Go2-side-push.mp4
```

报告生成器读取完整的 `results/`，包括开发记录和两个实验的清单。视频固定展示主测试第一组（种子 1558805872），用 50 Hz 姿态重建连杆并绘制简化外壳。前 10 秒按仿真时间播放，末帧停留 2 秒。视频为 V0 与 V3 的对比，V4 的单独结果见报告第 4 节。

## 数据与边界

- [控制器 V0–V3](policy.py)、[V4](relative.py)、[环境与评分](arena.py)、[随机测试](evaluate.py)、[诊断](sensitivity.py)、[定位对照](offset.py)。每次从静止起步，起步后只输出 12 个受限电机扭矩。不调用厂商步态，不读取外力时间表，不移动机身根节点。
- [主测试](results/main.csv)、[压力测试](results/stress.csv)、[定位对照](results/offset.csv)保留所有失败。主测试和压力测试的同名 NPZ 中，`tracks` 顺序与 CSV 完全相同，列为 x、y、z、qw、qx、qy、qz、vx、vy。每行的 `trace_sha256` 覆盖完整状态与扭矩，按 little-endian float64 C 序拼接。首组状态与扭矩分别存于 `first.npz` 和 `offset-first.npz`。其他样本的完整关节序列可按种子重新生成。
- 模型来自 [Google DeepMind MuJoCo Menagerie 的 Unitree Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)，保留 [Unitree 原许可](model/LICENSE)。原 XML 的 Git blob 为 `78657f2a5ba464cab1fbf7a7aebb21579110df34`。载入时删除纯装饰网格，保留关节、碰撞、惯量和电机限制，增加地板并按协议设置足底摩擦。
- 本实验贡献为步态代码、V3 闭环纠偏、V4 定位偏差测试、配对评测及轨迹回放。对角小跑、逆运动学与 PD 是通用方法。仿真假定平地，停步后锁定，未验证再次受推、台阶、打滑后的真实定位、硬件延迟或真实电机温升。
- **真机试验 0 次，零样本迁移成功率未知，依据真机反馈改策略 0 次。** 这里没有硬件驱动，不应把仿真控制参数直接用于真机。[原挑战](https://x.com/Trinkle23897/status/2138391328027443515)还需要无人遥控的真实录像、冻结后的连续随机实测与失败记录、版本和运行证据及 X 提交。仓库记录仿真进展，尚未申报真机完成。
