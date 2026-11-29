# Bimanual MuJoCo cancellation recovery

Compare holding after a completed cancellation with submitting one new
coordinated sequence under the original lease. The replan keeps the absolute
goals and uses the arm revisions from fresh hold feedback. It requires both
arms to be healthy and holding before submitting the new sequence.

From the repository root, run each variant in a fresh two-arm world.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py -- \
  python hackathon/experiments/recovery/evaluate.py h2 abort
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py -- \
  python hackathon/experiments/recovery/evaluate.py h2 replan
```

The evaluator deliberately cancels when both pans have completed 30–65% of
their excursion. It waits for a typed cancellation and a healthy hold with
fresh feedback. A trial reaches the goal if both arms settle within 0.05 rad
of the original targets in the three-second recovery window. The JSON result
includes the verified cancellation, final errors, and recovery time when
applicable. Use `t1`–`t3` for tuning, `h1`–`h3` for held-out cases,
and `control` for uninterrupted motion.

On the held-out cases, all three replans reached both goals in a median of
1.001 s from the confirmed hold. The three abort runs held short of the goals.
This fixture measures joint motion after an injected sequence cancellation.
Peg retention and contact scoring require the delivered LeRobot scene.
