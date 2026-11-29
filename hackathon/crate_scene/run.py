import io
import json
import secrets
import signal
import sys
from pathlib import Path

import cyclopts
import numpy as np
from arm_config import load_station_arms
from camera_server import CAMERA_SOCKET_NAME, CameraServer
from mujoco_runtime import mujoco
from PIL import Image
from scene import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    command_delay_seconds,
    scene_name,
)
from settings import MujocoSettings
from sim_plant import PlantArm, serve_plants

from .checks import build_crate_scene
from .evaluation import OutcomeRecorder
from .layout import load_layout_file, move_camera_right_arm_inward, solve_layout
from .objects import SCENE_CAMERA_NAME
from .profile import DEFAULT_LAYOUT

CLI_HELP = 'Serves the crate scene to a station started with the generated profile.\n\nCameras: "scene" (the external camera) and "<arm>_wrist" on each arm. Launch through\nhackathon/run_sim.py --scene crate, which also generates and loads the profile.'
command_line = cyclopts.App(help=CLI_HELP)


def fingertip_points(
    data: mujoco.MjData,
    geom_bodies: list[str],
    block_names: set[str],
    fingertip_geoms: dict[int, str],
) -> dict[str, dict[str, list[float]]]:
    contacts: dict[str, dict[str, list[list[float]]]] = {}
    for contact in data.contact[: data.ncon]:
        for finger, other in (
            (contact.geom1, contact.geom2),
            (contact.geom2, contact.geom1),
        ):
            block = geom_bodies[other]
            if block in block_names and finger in fingertip_geoms:
                by_finger = contacts.setdefault(block, {})
                by_finger.setdefault(fingertip_geoms[finger], []).append(
                    contact.pos.tolist()
                )
    return {
        block: {
            finger: np.mean(points, axis=0).tolist()
            for finger, points in fingers.items()
        }
        for block, fingers in contacts.items()
    }


@command_line.default
def main(
    socket_directory: Path,
    *,
    layout: Path = DEFAULT_LAYOUT,
    seed: int | None = None,
    outcome_path: Path | None = None,
    state_path: Path | None = None,
    camera_right_inward_cm: float = 0,
    bar_on_edge: bool = False,
) -> None:
    # WHY: The harness stops the simulator with SIGTERM; unwind so the outcome is written.
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    if state_path is not None and outcome_path is None:
        raise ValueError("A live pose snapshot requires an outcome recorder")
    configs = load_station_arms(socket_directory)
    layout_file = load_layout_file(layout)
    solved = move_camera_right_arm_inward(
        solve_layout(layout_file), camera_right_inward_cm
    )
    seed = secrets.randbits(32) if seed is None else seed
    model, data, blocks = build_crate_scene(
        configs,
        solved,
        layout_file.blocks,
        np.random.default_rng(seed),
        socket_directory / "crate-environment.xml",
        bar_on_edge=bar_on_edge,
    )
    print(f"Block seed {seed}", flush=True)
    for block in blocks:
        print(f"  {block.name}: x = {100 * block.x:.1f} cm, y = {100 * block.y:.1f} cm")

    camera_views = {
        SCENE_CAMERA_NAME: SCENE_CAMERA_NAME,
        **{
            scene_name(arm, WRIST_CAMERA_NAME): scene_name(arm, WRIST_CAMERA_NAME)
            for arm in configs
        },
    }
    # WHY: Creating the GL context lazily on the first camera request can outlast the
    # media companion's timeout on macOS; create it now, on the simulator thread.
    renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH)
    recorder = (
        None
        if outcome_path is None
        else OutcomeRecorder(
            model,
            data,
            solved,
            [b.name for b in blocks],
            list(configs),
            outcome_path,
            seed,
        )
    )

    names = ["crate", *(block.name for block in blocks)]
    bodies = {name: data.body(name) for name in names}
    block_names = {block.name for block in blocks}
    geom_bodies = []
    fingertip_geoms: dict[int, str] = {}
    if state_path is not None:
        geom_bodies = [model.body(int(i)).name for i in model.geom_bodyid]
        for geom, kind in enumerate(model.geom_type):
            if kind == mujoco.mjtGeom.mjGEOM_MESH.value:
                name = model.mesh(int(model.geom_dataid[geom])).name
                if name.endswith(("_fixed_finger", "_moving_finger")):
                    fingertip_geoms[geom] = name
    next_sample = 0.0

    def after_step() -> None:
        nonlocal next_sample
        if recorder is not None:
            recorder.after_step()
            if state_path is not None and data.time >= next_sample:
                fingertips = fingertip_points(
                    data, geom_bodies, block_names, fingertip_geoms
                )
                sample = {
                    "seed": seed,
                    "time_s": data.time,
                    "inter_arm_contact_steps": recorder.contact_steps,
                    "fingertip_contacts": {
                        block: sorted(fingers) for block, fingers in fingertips.items()
                    },
                    "fingertip_points_m": fingertips,
                    "bodies": {
                        name: {
                            "position_m": body.xpos.tolist(),
                            "rotation": body.xmat.tolist(),
                        }
                        for name, body in bodies.items()
                    },
                }
                # WHY: The candidate reads concurrently with the physics loop.
                pending = state_path.with_suffix(".tmp")
                pending.write_text(json.dumps(sample))
                pending.replace(state_path)
                next_sample = data.time + 0.05
        cameras.serve_pending()

    def render(camera: str) -> bytes:
        renderer.update_scene(data, camera=camera_views[camera])
        encoded = io.BytesIO()
        Image.fromarray(renderer.render()).save(encoded, format="JPEG", quality=85)
        return encoded.getvalue()

    render(SCENE_CAMERA_NAME)
    cameras = CameraServer(
        socket_directory / CAMERA_SOCKET_NAME, sorted(camera_views), render
    )
    settings = MujocoSettings()
    arms = {}
    for arm, config in configs.items():
        if config.sim_plant is None:
            raise ValueError(f"{arm}: station did not configure a simulator plant")
        scene_joints = [scene_name(arm, name) for name in config.station.joint_names]
        gripper = (
            scene_name(arm, settings.gripper_joint)
            if config.simulation_model.gripper_force_fraction is not None
            else None
        )
        arms[arm] = PlantArm(
            joint_names=scene_joints,
            controller_joint_names=config.driven_joints,
            actuator_names=scene_joints,
            gripper_joint=gripper,
            gripper_actuator=gripper,
            effort_per_newton_metre=config.simulation_model.effort_per_newton_metre(
                settings.rated_actuator_force
            ),
            command_delay_seconds=command_delay_seconds(model, arm),
            step_timeout_seconds=config.sim_plant.reply_timeout_seconds,
        )
    try:
        serve_plants(model, data, arms, socket_directory, after_step=after_step)
    finally:
        if recorder is not None:
            recorder.write()
        cameras.close()
        renderer.close()


if __name__ == "__main__":
    command_line()
