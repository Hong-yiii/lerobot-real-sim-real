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

The table matches the confirmed sketch (top view):

```text
 +y  ┌──────────────────────────────┐
  ▲  │                  RIGHT arm ● │   right arm: white, black base, on the far edge,
  │  │                       ↓      │              facing into the table
  │  │      ┌────────┐              │
  │  │      │ crate  │              │   crate: 25 x 15 x 10 cm
  │  │      └────────┘              │
  │  │  ● CAMERA           ← ● LEFT │   left arm: red/orange, on the right-hand edge
  │  └──────────────────────────────┘   camera: bottom-left corner, 45 cm up
  (0,0) ─────────────────────────▶ +x
```

World frame: tabletop at z = 0, origin at the table corner by the camera, +x along
the camera's edge, +y towards the right arm's edge. The six measured distances fix
the triangle (all within 2.4 cm). The sketch fixes how it sits on the table: the
camera-to-right-arm line is 47 degrees from the camera's edge, and the table edges
are 5 cm outside the arm bases and the camera.

Values marked `ESTIMATE` were not measured: that angle and margin, the crate wall
and mass, block sizes, and the camera's field of view and aim. Each arm faces
straight into the table from its edge unless `yaw_degrees` is set.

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
