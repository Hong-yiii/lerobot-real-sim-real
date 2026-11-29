# Integration plan: two real arms, the band, the dual UI and the MuJoCo sim

Status: draft for review (2026-11-29). Nothing in this plan is built yet except
`hackathon/dual_ui/` (uncommitted) and the crate scene on `main`.

Note: the local checkout is at `b168a8b`; `origin/main` is at `8bafaca` (PR #4
adds `pick_place.py` bimanual transfers, evaluator integration). Rebase
`dual_ui/` onto `origin/main` before building anything here.

## 1. Goal

One controller that drives the **same candidate code** against either:

- **sim**: one MuJoCo world, one RUA station, arms `left` and `right`
  (`run_sim.py --scene crate`), or
- **real**: two RUA stations on this Mac, one per physical arm
  (white `5B7B009458` on 8792/8781, red `5B3E090792` on 8794/8782, 5 V profile).

The controller also hosts the SenzeBand WebSocket and the safety watchdog, and
the dual UI becomes a view onto it. A candidate that scores well in sim on the
held-out resets is then run on the real table and scored with the same record
format. That is the sim2real loop.

## 2. Architecture

```
 SenzeBand ──ws://<mac>:8765/band──┐
 keyboard fallback ────────────────┤
                                   ▼
                    ┌──────────── controller ────────────┐
 dual UI (8800) ◄──►│ intent router · interlock · watchdog│
                    │ TableClient(backend = sim | real)  │
                    └───────┬──────────────────┬─────────┘
                 sim        │                  │       real
       one station, arms    │                  │  station A (white, 8792)
       left+right, cameras  │                  │  station B (red,   8794)
       sim_scene + 2 wrist  │                  │  cameras scene, wrist / wrist
```

Single process (Python, asyncio). The current `dual_ui/server.py` proxy and
`interlock.py` move into it; the viewer agent servers on 8793/8795 stay as an
optional "LLM task" executor, not the control path.

## 3. Contracts first (write these before any fan-out)

Per the AAR rule, these files and their consistency tests land in one PR
before anyone builds a component against them.

### 3.1 `hackathon/table.toml`: logical names ↔ backends

```toml
# Logical arm names are the sim's. Real mapping from layout.toml's comments:
# right_arm = white arm (black base), left_arm = red/orange arm.
[arms.right]
real = { station = "http://127.0.0.1:8792", arm = "arm", serial = "5B7B009458" }
sim  = { arm = "right" }
[arms.left]
real = { station = "http://127.0.0.1:8794", arm = "arm", serial = "5B3E090792" }
sim  = { arm = "left" }

[cameras]           # logical = { real = [arm, station camera], sim = station camera }
scene       = { real = ["right", "scene"], sim = "sim_scene" }
right_wrist = { real = ["right", "wrist"], sim = "<from SCENE_CAMERAS>" }
left_wrist  = { real = ["left",  "wrist"], sim = "<from SCENE_CAMERAS>" }
```

Test `test_table_contract.py`: every logical arm/camera has both a `real` and
a `sim` entry, sim names exist in `rua_sandbox.ARMS` / `SCENE_CAMERAS`, the
dual UI's `ARMS`/`CAMERAS` are *loaded from* this file (delete the hardcoded
dicts in `server.py`), and no other module hardcodes `8792`/`8794`.

### 3.2 `hackathon/band_protocol.py`: the band messages as pydantic models

- band→us: `Intent{type: tilt|gaze|double_blink|clench, direction, confidence, source, timestamp}`,
  `Heartbeat` (1 s), `GazeReply{type:"gaze", choice_id, direction, confidence}`
- us→band: `Cue{type:"cue", choice_id}`
- `extra="forbid"`. Test: round-trip fixtures copied from the teammate's message;
  unknown `type` is rejected with a message naming the allowed types.
- Ask the band teammate to confirm the fixtures before we build on them.

### 3.3 `TableClient` protocol (`hackathon/table_client.py`)

```python
class TableClient(Protocol):
    async def state(self) -> TableState            # both arms, logical names
    async def frame(self, camera: LogicalCamera) -> bytes
    async def lease(self) -> AsyncContextManager[TableLease]  # 1 lease sim, 2 leases real
    async def stop_all(self) -> None               # /arms/{arm}/stop on every station
```

`SimTable` wraps the single `StationClient` from `connect_sandbox()`;
`RealTable` holds two `StationClient`s and translates logical arm → (station,
`arm`). Candidates (`pick_place.py`, agents) take a `TableClient`, never a raw
station URL. A contract test runs the same scripted read-only sequence through
both implementations with recorded station fixtures.

## 4. Safety model (one place, both backends)

The rules apply in sim too, so a sim-trained policy never learns behaviour
the real table forbids.

| Rule | Where it lives | Check |
|---|---|---|
| Only one arm moves at a time; the other is parked first | `TableLease.move(arm, ...)` refuses if the other arm isn't at its park pose (joint distance threshold) | property test: random interleavings of move requests never have two arms in motion |
| Unknown arm state = busy | existing `interlock.is_active` (fail closed) | existing tests |
| Band heartbeat silent > 2 s → stop both | controller watchdog → `stop_all()` | test with a fake clock: 2.0 s silence triggers exactly one stop_all; heartbeats reset it |
| Keyboard stop (Space in UI, plus a terminal key) | same `stop_all()` path | UI test |
| Red arm: no fully folded poses (bracket not in RUA's collision model) | per-arm joint keep-out in the controller, rejected before sending | test on the folded rest pose |
| Enable only from a partly unfolded pose; support before disable | operator procedure, shown as a checklist in the UI. Not automated. | n/a (human) |
| Red arm 4.5–5.5 V guard | `so101-profiles-5v` (provisional) | measure at first enable; record in this file |

Enable/disable stays manual in each arm's viewer. The controller never
enables an arm.

## 5. Sim ↔ real parity (what must match before sim scores mean anything)

1. **Geometry**: `crate_scene/layout.toml` is measured. Re-measure after any table
   move and record the layout hash with every real trial (the evaluator already
   records it for sim).
2. **Joint mapping**: per arm, command 3 safe poses on the real arm (one at a
   time, operator present), command the same poses in sim, and compare the
   measured joints. Also compare the wrist images by eye. Calibration signs/offsets that differ go in
   `table.toml`, not in candidate code. Never recalibrate the red arm.
3. **Scene camera**: compute the C922's pose from a checkerboard or from
   AprilTags at the crate corners, and update `[camera]` in `layout.toml`
   (height 45 cm and FOV are currently estimates). Check: overlay the sim
   render on the real frame; crate corners agree within ~1 cm.
4. **Perception gap**: `pick_place.py` (on `main`) uses calibrated per-seed
   transfers, and the evaluator uses simulator ground truth. On the real
   table there is no `RUA_SCENE_STATE`. So the real path needs block poses from the
   scene camera (colour segmentation of the three blocks + the camera pose
   from step 3). Build that detector **against sim frames first** (ground truth
   available there), then run it on real frames. This is the main sim2real risk.
5. **Reset reproduction**: a script prints each seed's block poses as a
   top-down overlay (and as a projection onto the live scene camera frame) so a
   human can place the real blocks to match `tuning`/`heldout` seeds.

## 6. The sim2real loop

```
hypothesis → worktree → evaluate.py --resets tuning (sim) → keep/revert
   → winner: evaluate.py --resets heldout (sim) ≥ gate
   → real: place blocks per seed (overlay) → controller runs candidate on RealTable
   → operator scores the trial in the UI (blocks in crate / off table / arm contact)
   → append to runs/evaluations.jsonl with source="real", same schema
   → compare real vs sim per seed; the gap drives the next sim change
       (geometry, friction, camera, perception), not candidate overfitting
```

- Extend the `evaluations.jsonl` record with `source: sim|real` and an
  `operator` scoring block; schema test covers both.
- Real trials are few (~5 seeds from `heldout`). The gate is sim; real is
  the check that sim still predicts reality.
- If we later collect demos for a learned policy, record them through the same
  `TableClient` with logical names so sim and real datasets share one schema.

## 7. Phases

| # | Deliverable | Depends on | Owner (proposed) |
|---|---|---|---|
| 0 | Rebase `dual_ui/` onto `origin/main`; fix the C922 scene camera on the white station | — | console owner |
| 1 | Contracts: `table.toml`, `band_protocol.py`, `TableClient` protocol + consistency tests | 0 | console owner + Hongyi review |
| 2a | `SimTable` + port `pick_place.py` to `TableClient`; sim scores unchanged (regression: same tuning score as before) | 1 | Hongyi |
| 2b | `RealTable` + controller with interlock, park check, watchdog, stop_all; dual UI reads `table.toml` | 1 | console owner |
| 2c | Band WebSocket server on 8765 + keyboard fallback; test against the teammate's client | 1 | console owner + band teammate |
| 3 | Parity: joint mapping check, scene camera pose, render overlay | 2b | together, at the table |
| 4 | Block detector (sim frames → real frames) | 3 | Hongyi |
| 5 | First real trials on 5 held-out seeds; sim-vs-real report | 2a, 4 | everyone |

2a/2b/2c can run in parallel only after phase 1 is merged.

## 8. Risks and open questions

- **Perception** (§5.4) is the biggest unknown; until it exists, real runs can
  only replay per-seed calibrated transfers with blocks placed by overlay.
- Sim arm naming: confirm `left` = red, `right` = white (from `layout.toml`
  comments) against the sim render before phase 2.
- Two stations cannot share a lease, so the "park before the other moves"
  invariant exists only in our controller. Anything that talks to a station
  directly (viewer agents, `rua` CLI) bypasses it. Mitigation: during real runs
  the controller is the only client; the viewers are for enable/disable only.
- Band: confirm the heartbeat message shape and whether `cue`/`gaze` is
  request/response with a timeout (what do we do on no reply?).
- Mac IP: the Mac is on the phone hotspot; the console shows the band URL it
  serves (`ws://<mac-ip>:8765/band`). Port 8765 must be reachable from the band laptop.
- Red arm 5 V guard: measured 5.2 V on all six servos while holding; the
  4.5–5.5 V range stands, and the console warns near either limit.

## Decisions (2026-11-29)

- **Task:** the red arm (`left`) lifts the log and passes it to the white arm
  (`right`) in the air; white drops it in the crate. Hongyi flips donor and
  receiver in `bar_handoff.py` (it currently passes white to red).
- **Strict turns:** every step moves one arm only. Red lifts and holds; white
  approaches and grips; red opens and retreats; white carries. The sim enforces
  the same rule so a policy that scores in sim is legal on the real table.
- **Log position:** a fixed, taped start pose on the real table, mirrored in the
  sim. Grip checks use the gripper opening, not simulator ground truth.
- **Real stations:** RUA 0.1.11 serves one registered real arm per station, so
  the real table stays two stations. Candidates use a small `Table` interface
  (`left`/`right`) with a sim backend and a real backend; giving each real
  station its table-frame base pose through a profile fragment lets RUA do the
  frame conversion the same way in sim and real.
