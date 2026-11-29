import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
# CONSTRAINT: The crate scene builds on RUA's MuJoCo fixture, imported by module name as
# hackathon/setup.sh does, and is itself imported as hackathon/crate_scene.
sys.path[:0] = [str(REPOSITORY / "examples/mujoco_sim"), str(REPOSITORY / "hackathon")]
