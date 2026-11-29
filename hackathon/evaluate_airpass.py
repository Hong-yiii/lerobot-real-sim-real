import argparse
import json
import os
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adaptive_airpass import CONFIGS
from rollout_view import write_view

ROOT = Path(__file__).resolve().parents[1]


def run_variant(variant: str, seed: int, output: Path) -> dict:
    result = output / f"{variant}.json"
    with (output / f"{variant}.log").open("wb") as log:
        process = subprocess.run(
            [
                sys.executable,
                str(ROOT / "hackathon/run_sim.py"),
                "--scene",
                "crate",
                "--seed",
                str(seed),
                "--camera-right-inward-cm",
                "7",
                "--expose-crate-poses",
                "--record-rollout",
                "--sim-slots",
                "4",
                "--candidate-timeout",
                "165",
                "--result-path",
                str(result),
                "--",
                sys.executable,
                str(ROOT / "hackathon/adaptive_airpass.py"),
                variant,
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "TOKIO_WORKER_THREADS": os.environ.get("TOKIO_WORKER_THREADS", "2"),
                "LP_NUM_THREADS": os.environ.get("LP_NUM_THREADS", "2"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1"),
            },
            check=False,
        )
    record: dict = (
        json.loads(result.read_text()) if result.is_file() else {"seed": seed}
    )
    record["label"] = variant
    record["launcher_status"] = process.returncode
    logs = record.get("logs")
    if isinstance(logs, str):
        summary = Path(logs) / "bar-handoff-result.json"
        if summary.is_file():
            record["handoff"] = json.loads(summary.read_text())
    return record


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare four airpass variants on the same randomized crate reset."
    )
    parser.add_argument("--seed", type=int, help="Reuse a recorded spawn seed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Seed {seed}", flush=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        pending = [executor.submit(run_variant, name, seed, output) for name in CONFIGS]
        trials = [job.result() for job in pending]
    (output / "evaluation.json").write_text(
        json.dumps({"seed": seed, "trials": trials}, indent=2) + "\n"
    )
    print(write_view(output, f"Adaptive airpass · Seed {seed}", trials))
    return int(any("scene_outcome" not in trial for trial in trials))


if __name__ == "__main__":
    raise SystemExit(main())
