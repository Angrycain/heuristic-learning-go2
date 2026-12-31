# Go2 · Side push and stop | Simulation protocol 1

Written before the first rollout. Fixed for all versions. The task is our choice in
[Jiayi Weng's new challenge](https://x.com/Trinkle23897/status/2138391328027443515).
This only evaluates the simulation phase of rules 3 and 4. No physical trials.

## Task and score

Walk from near the origin to world (2.00, 0.00) m on flat ground while receiving one
lateral force pulse. Stop facing +X. At every 4 ms control boundary including 0 and 10 s:

- No fall. Base height at least 0.18 m and the angle between base up and world up
  at most 40 degrees at all times. Reject nonfinite or incomplete trials.
- Throughout the last second [9,10] s, planar base distance to the target must be
  at most 0.15 m, absolute yaw at most 12 degrees and horizontal base speed at most
  0.10 m/s. All three conditions must hold together at every sample.
- Primary outcome is the proportion passing all conditions. Simulation target
  ≥90/100. Also report distances, heading, speed and all failed runs. No retries.

## Mechanics and observations

Use a floating-base Menagerie Go2 model, MuJoCo steps of 2 ms, 12 bounded joint torques
at 250 Hz with zero-order hold. Position at reset only. No commanded root motion,
balance restraints, locomotion APIs, learned weights or NN. Sensor budget is a clock,
ideal odometry (base pose and twist), joint encoders and velocities. Exogenous force
is applied in world Y at the base body's center of mass for 100 ms. The controller
has no access to the evaluator, randomization, push schedule or force.

Independent draws in order from Python random.Random(seed) per trial, uniform on
the indicated intervals. X in [-0.05, 0.05] m, Y in [-0.14, 0.14] m, yaw in
[-12,12] degrees, foot friction in [0.65,1.00]. Push start drawn uniformly from
integer control ticks 500 through 875 inclusive, sign from (-1,+1), magnitude
uniform in [24,42] N. Start posture [0,0.80,-1.60] rad per leg with level base
at z=0.321 m. Start from rest.

## Separation of development and evaluation

1. Develop on integer seeds 0 through 19 only. Log versions and feedback.
2. Freeze controller, evaluator, model and protocol in Git before drawing any test seed.
3. Draw 100 distinct new seeds using system randomness, save in order before running.
   Run the frozen baseline and final policy once on each paired case. Keep all outcomes.
   Use the first case for the demo regardless of result.
4. Draw 30 additional distinct seeds for a separately reported stress test with
   friction [0.30,0.50] and magnitude [75,110] N. All other conditions identical.
   These results never count toward the primary score.

The physical challenge requires separate real evidence and a new predeclared hardware
protocol. Simulation scores cannot be counted as physical trials or zero-shot transfer.

### Additional comparison specified before the draw

After development, V3 is the final controller. In addition to the V0 vs V3 primary
comparison, report V2 in all the same cases. V2 already has the improved gait,
velocity compensation and calibrated travel. It isolates how much V3 gains over
that stronger timed baseline. Report all three versions separately in both sets.
Save 250 Hz pose and horizontal velocity for every run and full torques and states
for the first case. An invalid rollout stops evaluation with an error. Do not
replace the seed or report a partial run as a complete experiment.
