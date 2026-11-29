# Staged bimanual approach

This MuJoCo experiment compares a single inward pan with a lift, pan, and lower
sequence. Both variants share the same seeded start and destination, and all
three stages run as coordinated Rua moves. The score is the lower of the two
measured tool-height minima from 15% to 85% of each arm's inward pan. Tool height
is a proxy for table clearance during that portion of the approach. The evaluator
also records time to healthy hold.

From the repository root, run each variant through the MuJoCo launcher.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py -- \
  python hackathon/experiments/approach/evaluate.py direct 41
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py -- \
  python hackathon/experiments/approach/evaluate.py staged 41
```

When running on `x1-dev` alongside other experiments, use the shared two-slot
launcher in place of the command up to `--`. Each run writes its result to
`approach.json` in its run directory. Tuning seeds are 41, 73, and 101. Held-out
seeds are 207, 311, and 541.

On three held-out resets per variant, the median sampled tool-height score rose
from 51.74 mm to 102.67 mm. Median time to healthy hold rose from 1.199 s to
3.301 s. All six runs reached the requested joint targets within 0.05 rad.
The staged route is a candidate when the additional height is worth the time.
Gripper clearance and arm contact need separate measurements in the task scene.
