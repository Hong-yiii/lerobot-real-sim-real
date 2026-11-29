# Bimanual Rua experiments

On `x1-dev`, use the released Rua station with a single MuJoCo scene containing
two simulated SO-101 arms. The checked-in Python version, lockfile and robot
asset pins define the environment.

## Run the smoke check

```sh
ssh x1-dev
cd ~/projects/lerobot-real-sim-real
./hackathon/setup.sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py
```

Setup installs the locked MuJoCo environment and caches the model in the
checkout. The smoke check takes one station lease, enables both arms and runs
one coordinated motion step. It checks both command outcomes, measured joint
targets and JPEGs from the overview and two wrist cameras. It prints one JSON
result and exits nonzero if a check fails. Linux uses headless EGL by default.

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
CLI, and `RUA_RUN_DIR` for outputs. Station logs, simulator logs and controller
traces are under the ignored `runs/mujoco/` directory in that checkout.

The experiment branches start from the same baseline. On `x1-dev` their
checkouts are `~/worktrees/lerobot-rua-exp-1`, `lerobot-rua-exp-2` and
`lerobot-rua-exp-3`. Work in separate checkouts and start with at most two
live simulator runs on the VM. Change one behavior per candidate and keep the
scene, reset inputs and scoring fixed when comparing runs. Use held-out resets
for the final baseline comparison once task scoring is available.

The runner uses the released native binaries and the fixture from the current
checkout. A change to Rua's station or SDK source needs the separate
[source build workflow](../docs/install-from-source.md).

## Connect the LeRobot environment

Once the environment arrives, map its two arm names, joint order and base
frames to one Rua simulator profile. Its adapter needs a plant connection per
arm in the same world. Read both sets of targets before stepping physics, then
return both sets of feedback from that step. See the
[RUA simulator adapter contract](../docs/simulators.md) for messages and units.

Use the delivered scene's object pose and contact data to score handoffs and
check collisions. The MuJoCo smoke check covers control and cameras, and the
upstream [fixture](../examples/mujoco_sim/README.md) supplies the arms and table.
