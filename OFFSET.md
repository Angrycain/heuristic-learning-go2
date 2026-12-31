# Follow-up · Can we remove a constant X offset?

This experiment follows the completed V3 study. It does not change its outcomes.
In the post-hoc +15 cm probe a constant offset caused early stopping in all 100
original cases. V4 estimates one constant from the very first X reading. The robot
is known to start within 5 cm of X=0, so subtracting that measurement can replace
a constant bias with a residual of at most 5 cm. It cannot estimate drift. The
controller still uses absolute Y and yaw. No access to the true starting X.

Freeze the change separately. Use 100 new random seeds drawn uniformly without
replacement from [2^31, 2^32) after that commit, disjoint from the previous sets.
Use the same main task, ground truth, exact protocol and thresholds in PROTOCOL.md.
Run each pair V3 and V4 on each of the same 100 seed cases under each condition.

- clean. Feed ideal odometry unchanged.
- plus15. Add +0.15 m to every measured X from the start. This is the primary
  comparison, with an objective of ≥90/100 for V4.
- minus15. Subtract 0.15 m throughout to check asymmetry.
- drift. Add 0.025 m per elapsed second starting at zero, a diagnostic for
  changing error. No pass target for the diagnostic.

The injected bias reaches observation X only. The target and evaluator remain
fixed in world coordinates. The controller receives no label for the condition.
Always report each condition separately. Save all outcomes, full-state digests
and the first +15 cm pair's movement for replay. No retries or tuning on this set.
These are synthetic offsets, not measurements from a physical device.
