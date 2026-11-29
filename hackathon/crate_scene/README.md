# Crate scene

A MuJoCo copy of the real table: two SO-101 arms, a crate, three wooden blocks
and one external camera. The arms come from RUA's
[MuJoCo fixture](../../examples/mujoco_sim/README.md); this package adds the
tabletop and places everything from tape measurements. The blocks start at random
reachable spots on the table, and finding them is the agent's job.

```sh
./hackathon/setup.sh
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py --scene crate
uv run --project examples/mujoco_sim --locked python hackathon/run_sim.py --scene crate --seed 7 -- <candidate>
```

`mujoco.log` in the run directory records the block seed and positions. Pass the
same `--seed` to repeat a reset.

## Layout

[`layout.toml`](layout.toml) holds all six distances between the two arm bases,
the crate centre and the camera, measured on the real table, plus sizes. Each run
solves positions from them, writes the station profile into the run directory and
logs how far each solved distance is from the measurement (all within 2.4 cm now).

World frame: tabletop at z = 0, origin midway between the arm bases, +x towards
the crate, +y towards the left arm. Seen from behind the arms, **left** is the
red/orange arm and **right** is the white arm with the black base.

Values marked `ESTIMATE` were not measured: crate size, block sizes, table edges,
camera field of view and aim, and arm yaw. Arm yaw defaults to straight ahead.
Turning the arms to face the crate centre puts the left gripper's resting pose
3.5 cm inside the crate, so that can't be how the real arms are mounted.

## Cameras

`sim_scene` (external, 45 cm above the table), `sim_left_wrist` and
`sim_right_wrist`: the three cameras on the real table.

## Startup checks

- The station's arm base poses must match `layout.toml`.
- The crate must be at least 2 cm from each arm's resting pose. Otherwise the run
  stops and says which arm.
- Blocks are redrawn until each is on the table, within reach, clear of the crate
  and the other blocks, and at least 2 cm from the arms.

## Tests

```sh
uv run --project examples/mujoco_sim --locked --with pytest --with hypothesis \
  pytest -p no:cacheprovider hackathon/crate_scene/tests
```

The property tests cover two things: the solver recovers any consistent table
from its six distances, and placement holds its rules for any seed. Physics tests
check that the crate and blocks settle without moving, with and without the arms.
