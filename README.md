# Go2 · Walk two metres and stop

**MuJoCo simulation only · 0 hardware trials.** A heuristic learning experiment for [Jiayi Weng’s locomotion challenge](https://x.com/Trinkle23897/status/2138391328027443515). Can a simulated quadruped stop inside a 15 cm circle after a sideways push?

[中文实验记录](README.zh-CN.md) · [Video](media/Go2-side-push.mp4) · [Download the offline report in Chinese](https://github.com/Angrycain/heuristic-learning-go2/raw/refs/heads/main/report.html) · [Controller](policy.py) · [Trial log](results/main.csv)

A calibrated, timed gait passed **24/100** held-out cases. Steering and braking from the estimated pose raised that to **100/100**. Then we made the position sensor read 15 cm ahead. The controller stopped early every time. A small change to its input fixed constant offsets, while accumulated drift still defeated it.

<p align="center">
  <img src="media/preview.gif" width="460" alt="Simulated Go2 robots on the same test. The first gait barely advances. The feedback controller walks into the target and stops." />
</p>

The film shows the first case selected by the [protocol](PROTOCOL.md), seed 1558805872. Link poses come from the logged 3D simulation, drawn with simplified shells. The first ten seconds play at real time, followed by two seconds on the last frame. V0 and V3 experience the same force and ground conditions.

## What changed after each failure?

OpenAI Codex wrote and revised the policy using development traces. All decisions run locally at 250 Hz with no language model, neural network, pretrained weights or vendor gait API at runtime. The exact public availability of the development model build has not been independently verified. The development loop used only seeds 0–19.

| Policy | Feedback and change | Passed on development cases | Median final error |
|---|---|---:|---:|
| [V0](https://github.com/Angrycain/heuristic-learning-go2/commit/c425f0c0e510faaa866fe4b3a473cd7e8070c6d1) | Timed diagonal trot. The feet stayed in contact through much of the intended swing. | 0/20 | 183.4 cm |
| [V1](https://github.com/Angrycain/heuristic-learning-go2/commit/c6cd5dccb2c1f7964cc007ef366b5b0ec97bcce6) | Increased swing fraction and lift, added joint velocity tracking and damping compensation. Still stopped short. | 0/20 | 108.0 cm |
| [V2](https://github.com/Angrycain/heuristic-learning-go2/commit/a5d6c1bffb17e204f002b6229e37454c83a1cf0b) | Calibrated stride and duration. Median final X reached 2.004 m, yet lateral errors reached 42 cm. | 8/20 | 17.8 cm |
| [V3](https://github.com/Angrycain/heuristic-learning-go2/commit/2efb7046d59a6ad0dfa50edb7b5b0fb75f7e5d4c) | Transformed the target error into body coordinates, steered individual foot paths, corrected yaw and slowed near the goal. | 20/20 | 4.6 cm |

The [simulator](arena.py) initializes the floating base once. All movement then comes from 12 bounded motor torques, contact, gravity and one external force pulse. The controller cannot see the push schedule. This is a custom task with thresholds chosen before development.

## Frozen test

[Freeze 34270c9](https://github.com/Angrycain/heuristic-learning-go2/commit/34270c9f57d52c28a1f31fae018f34a5670e2c10) preceded the [seed manifest](results/draw.json) at `7b6a3f1`. Each policy saw the same randomized starting poses, friction and lateral pulses. The main objective was at least 90/100. All outcomes are retained.

| Matched test | V0 | V2 | V3 |
|---|---:|---:|---:|
| [Main](results/main.csv) · 24–42 N for 100 ms | 0/100 | 24/100 | 100/100 |
| Median final error | 183.6 cm | 23.3 cm | 4.6 cm |
| [Lower friction and 75–110 N](results/stress.csv) | 0/30 | 0/30 | 30/30 |

Throughout the final second all 251 samples must be within 15 cm of (2,0) m, within 12° of forward and at most 0.10 m/s horizontally. The base must stay at least 18 cm high and within 40° of upright throughout the ten seconds. A [post-hoc paired comparison](results/exploratory.csv) against no pulse found a median peak lateral difference of 2.11 cm for V3. The main perturbation was mild.

## What breaks the feedback controller?

After the main test, injecting a constant +15 cm X error into the sensor caused 100/100 failures. [V4](relative.py) simply subtracts the first X reading before feeding the observation to V3. A constant offset cancels. Initial X is known to be within 5 cm of the origin, which bounds the remaining initial error. The world target and scoring use the true simulated position throughout.

We froze the [follow-up protocol](OFFSET.md) and code at [9f12ae8](https://github.com/Angrycain/heuristic-learning-go2/commit/9f12ae86e8cc6db070cad1a7ae596e4e7fc88d93), then drew [100 new cases](results/offset-draw.json) at `69cc456`. Each condition below uses the same new cases. [All 800 runs](results/offset.csv) include the failures.

| X observation | V3 passes | V4 passes |
|---|---:|---:|
| Ideal | 100/100 | 100/100 |
| Constant +15 cm | 0/100 | 100/100 |
| Constant −15 cm | 100/100 | 100/100 |
| Drift +2.5 cm per second | 0/100 | 0/100 |

The asymmetry is expected because V3 normally stops about 4.6 cm short. Subtracting a constant cannot correct drift. Lateral position and heading are still ideal. The gait assumes a level floor and latches at rest. No post-stop pushes were tested.

## Reproduce

Tested with CPython 3.12.3 on macOS arm64. The [pinned dependencies](requirements.txt) support headless physics. Video encoding also needs ffmpeg with libx264. Run in a clean output directory.

```bash
git clone https://github.com/Angrycain/heuristic-learning-go2.git
cd heuristic-learning-go2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_sim
python verify.py --extended --git
python evaluate.py replay results/draw.json replay --jobs 5
python sensitivity.py results replay/exploratory.csv
python offset.py replay results/offset-draw.json replay
python verify.py --extended --compare replay
```

Omit `--git` in a downloaded archive. The verifier recomputes the five checks from all 390 main and stress trajectories and audits the additional 1,100 summaries. Exact replay compares the CSVs including full state and torque hashes. Floating-point differences across platforms may prevent byte-identical matches. To regenerate the video and report from the complete archived results, run

```bash
python render.py results/demo.json Go2-side-push.mp4
python report.py results Go2.html Go2-side-push.mp4
```

## Scope and attribution

The [Unitree Go2 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2) comes from Google DeepMind MuJoCo Menagerie. The [original license](model/LICENSE) is included. Decorative meshes are omitted at runtime. The original inertias, contact shapes, joint limits and motor bounds remain. This repository contributes the gait implementation, feedback revisions, offset experiment, paired evaluation and replay.

This covers the simulation development in rules 3 and 4. There is no hardware driver, physical footage or measured zero-shot transfer rate. Hardware feedback revisions so far are zero because no hardware trials were run. Do not deploy the simulator torques on a robot. This is a simulation study and makes no claim of passing the real-robot challenge.
