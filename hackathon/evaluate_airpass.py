import argparse
import json
import os
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from adaptive_airpass import CONFIGS
from rollout_view import write_view

ROOT = Path(__file__).resolve().parents[1]


def run_trial(
    label: str,
    seed: int,
    output: Path,
    candidate: list[str],
    *,
    bar_on_edge: bool = False,
) -> dict:
    result = output / f"{label}.json"
    with (output / f"{label}.log").open("wb") as log:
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
                *(["--bar-on-edge"] if bar_on_edge else []),
                "--record-rollout",
                "--sim-slots",
                "4",
                "--candidate-timeout",
                "165",
                "--result-path",
                str(result),
                "--",
                sys.executable,
                *candidate,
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
    record["label"] = label
    record["launcher_status"] = process.returncode
    logs = record.get("logs")
    if isinstance(logs, str):
        summary = Path(logs) / "bar-handoff-result.json"
        if summary.is_file():
            record["handoff"] = json.loads(summary.read_text())
    return record


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare four recorded Rua airpass trials."
    )
    reset_args = parser.add_mutually_exclusive_group()
    reset_args.add_argument("--seed", type=int, help="Reuse a recorded spawn seed")
    reset_args.add_argument(
        "--presentation-seeds",
        type=int,
        nargs=2,
        metavar=("FIRST", "SECOND"),
        help="Compare direct and staged presentation on two narrow-face resets.",
    )
    parser.add_argument(
        "--presentation-receiver-distance",
        type=float,
        default=0.030,
        help="Receiver grip target in metres from bar center for presentation trials.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bar_on_edge = args.presentation_seeds is not None
    if bar_on_edge:
        seeds = args.presentation_seeds
        seed_cases = [
            (
                seed,
                f"seed-{seed}-repeat-{index}"
                if seeds[0] == seeds[1]
                else f"seed-{seed}",
            )
            for index, seed in enumerate(seeds, 1)
        ]
        cases = [
            (
                f"{label}-{mode}",
                seed,
                [
                    str(ROOT / "hackathon/run_opposed_handoff.py"),
                    "--receiver-pad-offset",
                    "0.012",
                    "--receiver-grip-distance",
                    str(args.presentation_receiver_distance),
                    "--presentation",
                    mode,
                ],
            )
            for (seed, label), mode in product(seed_cases, ("direct", "staged"))
        ]
        title = f"Rua presentation · Seeds {seeds[0]} and {seeds[1]}"
        metadata = {
            "seeds": seeds,
            "receiver_grip_distance_m": args.presentation_receiver_distance,
        }
    else:
        seed = args.seed if args.seed is not None else secrets.randbits(32)
        print(f"Seed {seed}", flush=True)
        cases = [
            (variant, seed, [str(ROOT / "hackathon/adaptive_airpass.py"), variant])
            for variant in CONFIGS
        ]
        title = f"Adaptive airpass · Seed {seed}"
        metadata = {"seed": seed}
    with ThreadPoolExecutor(max_workers=4) as executor:
        pending = [
            executor.submit(
                run_trial, label, seed, output, candidate, bar_on_edge=bar_on_edge
            )
            for label, seed, candidate in cases
        ]
        trials = [job.result() for job in pending]
    (output / "evaluation.json").write_text(
        json.dumps({**metadata, "trials": trials}, indent=2) + "\n"
    )
    print(write_view(output, title, trials))
    return int(any("scene_outcome" not in trial for trial in trials))


if __name__ == "__main__":
    raise SystemExit(main())
