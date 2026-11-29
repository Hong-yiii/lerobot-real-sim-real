# Bimanual Rua sandbox

Use Rua as the default execution layer for bimanual experiments. The sandbox
runs the released Rua station and one MuJoCo scene with two simulated SO-101
arms. The checked-in Python version, lockfile and robot asset pins define the
environment. See the
[project goals](../GOALS.md) for milestones and how to compare changes.

## Run the smoke check

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
these commands in your development shell. If you already have the checkout,
pull `main` and start at `./hackathon/setup.sh`.

```sh
git clone https://github.com/Hong-yiii/lerobot-real-sim-real.git
cd lerobot-real-sim-real
./hackathon/setup.sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py
```

Setup installs the locked MuJoCo environment and caches the model in the
checkout. The smoke check takes one station lease, enables both arms and runs
one coordinated motion step. It checks both command outcomes, measured joint
targets and JPEGs from the overview and two wrist cameras. It prints one JSON
result and exits nonzero if a check fails. Linux uses headless EGL by default.

## Crate scene

Use `--scene table` for the default arms-only scene. Use `--scene crate` for
the measured table layout with a crate, three seeded blocks, the external
`sim_scene` camera and the two wrist cameras. Positions come from measurements in
[`crate_scene/layout.toml`](crate_scene/layout.toml). Add `--seed N` to repeat a
block reset. See the [crate scene guide](crate_scene/README.md).

## Score a candidate on the crate scene

`evaluate.py` runs a candidate once per reset, each in a fresh isolated run, and
scores the scene from simulator ground truth. The standard candidate interface
provides camera and station observations. A
trial is **clean** when all three blocks end in the crate, none leaves the table,
and the arms never touch.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/evaluate.py \
  --resets tuning --label my-hypothesis --timeout 300 -- python my_candidate.py
```

Pass `--jobs 4` to run four resets concurrently. Use `--sim-slots 2` with
`--jobs 4` if several jobs should queue for two shared slots. Evaluations record
the worker count, slot limit, wall time and candidate exits alongside the scene
score. Trials appear in reset order in the saved record.

Score the calibrated Rua script with the live pose input it requires.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/evaluate.py \
  --resets tuning --label rua-baseline --jobs 2 --expose-crate-poses \
  -- python hackathon/pick_place.py --all
```

The calibrated script only runs on seed 7. Other resets produce a candidate
exit and still receive a scene score. Omit `--expose-crate-poses` for standard
candidate comparisons with an observation-only scene interface.

- Resets are fixed seeds in [`crate_scene/resets.toml`](crate_scene/resets.toml):
  10 `tuning` resets for iterating and 20 `heldout` resets for comparing a
  winner with the reference.
- Each evaluation appends one record to `runs/evaluations.jsonl`: label, commit,
  dirty flag, layout hash, seeds, per-trial results and totals. Each trial's run
  directory also has `result.json` and `scene_outcome.json`.
- `run_sim.py --candidate-timeout SECONDS` stops a candidate that runs too long.
  The trial is still scored and marked `timed_out`.
- Reference: doing nothing scores 0/10 tuning and 0/20 held-out clean, with no
  arm contact and no errors.

## Run a candidate

From any initialized experiment checkout, pass a command after `--`. This
example reads state from the run's station.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py -- hebbian-rua state
```

The launcher starts a fresh world with its own plant sockets and loopback
station and camera ports. It waits for feedback from both arms before starting
the candidate and stops the services when the candidate exits. The candidate
inherits `HEBBIAN_STATION_URL` and `HEBBIAN_MEDIA_SERVER` for the station SDK and
CLI, `RUA_SCENE` for the selected station profile, and `RUA_RUN_DIR` for
outputs. A crate candidate launched with `--expose-crate-poses` also receives
`RUA_SCENE_STATE`, a live MuJoCo pose snapshot of the blocks and crate with
the seed, simulation time and inter-arm contact count. The normal evaluator
runs candidates without this snapshot.
Station logs, simulator logs and controller
traces are under the ignored `runs/mujoco/` directory in that checkout.
Two sandbox runs can be active by default across linked Git worktrees. Further
launches wait for a slot before starting a station. Pass `--sim-slots N`
before the candidate command to use a larger shared slot pool deliberately.

For Python task tools under `hackathon/`, use
`from rua_sandbox import connect_sandbox` and
`async with connect_sandbox() as station` to get the native
`StationClient` for this fixture. It verifies the simulator profile
and both arm names. Use Rua's [state, cameras, leases and action sequences](../docs/write-your-own-loop.md)
as the building blocks for task-specific skills.

Start each hypothesis from the same agreed baseline commit. From a fresh
checkout, this creates a worktree at the commit you just cloned.

```sh
git worktree add -b codex/rua-approach ../lerobot-rua-approach HEAD
cd ../lerobot-rua-approach
./hackathon/setup.sh
```

On `x1-dev`, three prepared checkouts are available at
`~/worktrees/lerobot-rua-exp-1`, `~/worktrees/lerobot-rua-exp-2`, and
`~/worktrees/lerobot-rua-exp-3`. The two-slot limit is shared by worktrees
running this version of the launcher.

The runner uses the released native binaries and the fixture from the current
checkout. A change to Rua's station or SDK source needs the separate
[source build workflow](../docs/install-from-source.md).

## Run an intent through the agent

Use an installed Codex CLI signed in with ChatGPT. The optional `agent`
extra selects the locked MCP dependency. The runner requests GPT-6.2 Sol
with Fast and uses the CLI's saved sign-in.

```sh
uv run --project examples/mujoco_sim --locked --extra agent \
  python hackathon/run_sim.py --intent 'Describe the scene and both arms.'
uv run --project examples/mujoco_sim --locked --extra agent \
  python hackathon/run_sim.py --scene crate --seed 7 \
  --intent 'Describe the crate, blocks and both arms.'
```

The agent observation includes station state and labeled images from the external
camera and both wrist cameras. Intent runs are observation-only by default.
Pass `--allow-readiness-motion` with an explicit readiness request to let the
host run the same coordinated move as the smoke check in either scene.

```sh
uv run --project examples/mujoco_sim --locked --extra agent \
  python hackathon/run_sim.py --allow-readiness-motion \
  --intent 'Move both arms a little together and check readiness.'
```

Read the measured outcome in `execution` in the terminal output or in
`agent-result.json` in the run directory. That directory also contains the
agent event stream and tool-call log.

### Put the blocks in the crate

```sh
uv run --project examples/mujoco_sim --locked --extra agent \
  python hackathon/run_sim.py --scene crate --seed 7 --allow-pick-place \
  --intent 'Use both arms to put all three blocks in the crate.'
```

`request_pick` and `request_place` queue a pair for each block. The host runs
the queued moves under a single Rua lease after the agent turn. On seed 7 the
right arm stages `cube_b` on the table in the arms' shared reach. The left arm
picks it up after the right arm clears the handoff area and puts it in the
crate. The right arm places `cube_a` and `bar`. The arms enter the crate one
at a time, with separate release zones for all three blocks.

Enabling pick and place gives the host executor MuJoCo object poses to target each
grasp and verify the lift and rim clearance. The agent receives the camera images
and station observations. After the final placement, the host checks that all
requested placements are settled together on the crate floor with every block
fully inside. It rejects runs with measured inter-arm contact. The run saves
`skill-events.jsonl` and the crate simulator writes its own `scene_outcome.json`.

Run the same skills without the agent to replay the scripted baseline.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py \
  --scene crate --seed 7 --expose-crate-poses -- python hackathon/pick_place.py --all
```

Omit `--all` for the single-block `cube_a` baseline.

### Evaluate a one-block handoff

This experiment starts from crate seed 7 and ends when the left arm has carried
`cube_b` away from the exchange area and held it for half a simulated second.
The verifier checks the right gripper has opened, the block follows the
left tool, and the arms have no sampled contact.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py \
  --scene crate --seed 7 --expose-crate-poses -- python hackathon/handoff.py control
```

The `receiver_yaw` variant turns the receiving grasp a quarter turn.
`staging_dwell` waits one additional second after the donor clears the table
handoff. `direct` tests an airborne exchange and uses a coordinated Rua
sequence to check inter-arm clearance during the receiver approach.
`recover_yaw` starts with the quarter-turn grasp and replans once to the
original grasp if preview refuses it, while the cube is still staged.
Each run saves handoff events and a measured result in its run directory.

### Try a long-bar airpass

The seed-7 bar probe aligns the bar on the table and uses its measured pose to
target the two ends. Both grippers must contact opposing faces at opposite ends
before the donor opens. `--donor-lift` raises the bar before the receiver
approaches. `--lift` tries lifting together after both grasps are verified.
Both variants require 8 mm of table clearance at release and a measured carry
by the receiver. The bar experiment is exploratory and writes a failed result
when any of those checks block the transfer.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py \
  --scene crate --seed 7 --camera-right-inward-cm 7 --expose-crate-poses \
  --record-rollout -- python hackathon/bar_handoff.py --donor-lift 0.107
```

The base shift follows the line between the bases from the one on the right of
the external camera image. In this layout that is Rua's `left` arm. The fixture
retains its base yaw, crate, camera and table. The unshifted fixture is the
default. `--stage-xy`, `--stage-yaw`, `--reach`, `--receiver-reach` and
`--offset` steer the rendezvous and the two grasps.

### Compare adaptive airpass tools

The adaptive candidate reads the bar’s observed pose and previews a near-center
pick for the right arm. It uses the held bar pose to search for a rendezvous
both arms can reach and checks the approach with Rua’s grouped-motion guard.
The receiver must establish a separate two-sided pinch above the table before
the right arm opens. A verified carry proceeds to a measured crate placement.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/evaluate_airpass.py \
  --seed 4 --output runs/adaptive-airpass-seed4
```

The evaluation uses a 7 cm inward shift and compares four variants at one
spawn. Omit `--seed` to draw a fresh spawn for the comparison. The output
includes `index.html`, four rollout recordings and a JSON record for each trial.

| Variant | Receiver approach |
| --- | --- |
| `fixed-down` | Vertical approach to the target predicted by the rendezvous planner |
| `tracked-down` | Vertical approach recalculated from the measured bar pose |
| `tracked-tilt` | Approach angle from Rua’s IK, with the target updated from the measured pose |
| `model-trim` | GPT-6.2 Sol reviews the available camera frames and chooses from bounded, reach-checked corrections |

The model variant uses Codex sign-in. The host checks clearance before moving
and records a refused approach as a trial outcome.

### Try a tabletop-to-crate airpass

The right arm picks the 10 × 3 × 1.2 cm, 10 g bar near its center from the
seeded tabletop spawn.
After lifting, it measures the bar in its gripper and previews poses that yaw,
roll, and tilt the bar into reach of the left arm. The left arm remeasures the
presented bar and closes across the upward- and downward-facing surfaces at
the free end.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py \
  --scene crate --seed 7 --camera-right-inward-cm 7 --bar-on-edge \
  --expose-crate-poses \
  --sim-slots 4 --candidate-timeout 185 --record-rollout \
  -- python hackathon/run_opposed_handoff.py --receiver-pad-offset 0.012
```

Each Rua sequence step addresses one arm. The right arm holds still while
the left arm approaches. Before releasing, the candidate checks that the two
grippers hold separate points on the same top and bottom faces. It verifies
that the left arm can carry the bar on its own before attempting the crate
drop, and rechecks the bar's measured margins
over the crate before opening the left jaw. The final check requires the
bar to settle on the crate floor.

Use `--end-on` to restrict the receiver to approaches along the bar.
For transfer comparisons, `--pickup-distance` sets the preferred pickup offset.
`--receiver-grip-distance` sets the target distance from the bar's center and
`--receiver-pad-offset` shifts it along the jaw closing axis, both in metres.
`--pitch-deg` sets the preferred bar pitch. The result records the seeded
spawn, measured presentation yaw and pitch, and completed phase.

For a paired starting-face trial, keep the seed and base shift fixed. Use
`--bar-on-edge` before the candidate separator to rest the bar on its
10 × 1.2 cm face. The pickup uses the observed face orientation and bar
dimensions. Use `--receiver-pad-offset 0.012` after the candidate path for the
narrower pinch.

### Request the airpass from intent

```sh
uv run --project examples/mujoco_sim --locked --extra agent \
  python hackathon/run_sim.py --scene crate --seed 7 \
  --camera-right-inward-cm 7 --bar-on-edge --allow-airpass --record-rollout \
  --intent 'Pick up the long bar with the white arm, pass it to the red arm in the air, and put it in the crate.'
```

`--allow-airpass` lets the model observe the crate scene and queue one
`request_airpass(block="bar", destination="crate")`. After the model turn, the
host runs the same sequential airpass with a 12 mm receiver pad offset. It
reads simulator poses and fingertip contacts, and writes the measured result
to both `agent-result.json` and `bar-handoff-result.json`. Seed 7 on the narrow
face is the reference setup. The planner derives pickup from the observed
spawn pose.

### Preview the pickup on the real table

Start both real Rua stations with their table-frame profiles. Use a scene
JSON with the measured tabletop bar pose in the format of
`hackathon/real_scene/seed7.json`. The preview returns the right-arm hover
and pinch positions without powering the arms or taking a motion lease.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/run_real.py \
  --scene /path/to/measured-scene.json \
  -- python hackathon/run_opposed_handoff.py --preview-pickup
```

The full airpass uses live six-dimensional bar and crate poses and verified
grasp contacts. The real launcher's static scene file supplies the pickup
preview. A live hardware observation source is required for an automatic
handoff.

### Compare four recorded runs

An evaluation with `--jobs 4` records the external camera, both wrist cameras
and the rollout trace for each trial. Open the printed `index.html` path to
play or seek through four runs together. The videos sit alongside the HTML, so
keep the output directory together when sharing it. Recording requires
`ffmpeg`; use `--no-rollout` for a throughput-only run.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/evaluate.py \
  --resets tuning --label baseline --jobs 4 --expose-crate-poses \
  -- python hackathon/pick_place.py --all
```

To compare different commands on the same seed, record each `run_sim.py`
launch with `--record-rollout` and `--result-path`, then pass the result files
to `python hackathon/rollout_view.py --output runs/comparison`.

## Replay the timing experiment

The timing candidate raises the coordinated joint speed cap from 0.25 to
0.40 rad/s for a simulated two-arm pan move. The replay fixes the start and
goal joints for each case, then reports controller duration, settled-feedback
latency, per-arm completion skew and measured joint error.

```sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py -- python hackathon/timing.py held-2
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py -- python hackathon/timing.py held-2 0.25
```

Available cases are `tune-1` through `tune-3` and `held-1` through `held-3`.

Across three held-out pairs, median controller duration fell from 1.484 to
1.074 seconds. Median paired savings were 27.6%. Both speeds completed all
six measured runs, with candidate joint error at most 0.017 rad. The station
reports command completion skew, and joint feedback is sampled at 50 Hz.
These timings cover motion in the fixture. Handoff and hardware timing remain
to be measured in the delivered environment.

See the [approach experiment](experiments/approach/README.md) and
[cancellation recovery experiment](experiments/recovery/README.md) for
paired MuJoCo replays.

## Connect another LeRobot environment

For another simulator backend, map its two arm names, joint order and base
frames to one Rua simulator profile. Its adapter needs a plant connection per
arm in the same world. Read both sets of targets before stepping physics, then
return both sets of feedback from that step. See the
[RUA simulator adapter contract](../docs/simulators.md) for messages and units.

Use the delivered scene's object pose and contact data to score handoffs and
check collisions. The MuJoCo smoke check covers control and cameras, and the
upstream [fixture](../examples/mujoco_sim/README.md) supplies the arms and table.
