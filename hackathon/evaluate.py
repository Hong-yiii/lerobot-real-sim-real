# WHY: Each reset runs in a fresh, isolated station and world (hackathon/run_sim.py).
# A trial is clean when every block ends in the crate, none leaves the table and the
# arms never touch. One record per evaluation is appended to runs/evaluations.jsonl.
#   uv run --project examples/mujoco_sim --locked python hackathon/evaluate.py \
#       --resets tuning --label my-idea -- python my_candidate.py


import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rollout_view import write_view
from run_sim import SIM_SLOTS, positive_integer

ROOT = Path(__file__).resolve().parents[1]
RESETS = ROOT / "hackathon/crate_scene/resets.toml"
LAYOUT = ROOT / "hackathon/crate_scene/layout.toml"
RECORDS = ROOT / "runs/evaluations.jsonl"


def git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def trial_summary(seed: int, result: dict | None, status: int) -> dict:
    if result is None or result["scene_outcome"] is None:
        return {
            "seed": seed,
            "error": f"run_sim exited {status} without a scene outcome",
        }
    outcome = result["scene_outcome"]
    in_crate = len(outcome["blocks_in_crate"])
    clean = (
        in_crate == len(outcome["blocks"])
        and not outcome["blocks_off_table"]
        and outcome["arm_contact_steps"] == 0
    )
    return {
        "seed": seed,
        "clean": clean,
        "blocks_in_crate": in_crate,
        "blocks": len(outcome["blocks"]),
        "blocks_off_table": len(outcome["blocks_off_table"]),
        "arm_contact_steps": outcome["arm_contact_steps"],
        "timed_out": result["timed_out"],
        "candidate_status": result["candidate_status"],
        "candidate_seconds": result["candidate_seconds"],
        "logs": result["logs"],
    }


def run_trial(
    seed: int,
    candidate: list[str],
    timeout: float,
    *,
    sim_slots: int = SIM_SLOTS,
    expose_crate_poses: bool = False,
    record_rollout: bool = False,
    camera_right_inward_cm: float = 0,
) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        result_path = Path(directory) / "result.json"
        status = subprocess.run(
            [
                sys.executable,
                str(ROOT / "hackathon/run_sim.py"),
                "--scene",
                "crate",
                "--seed",
                str(seed),
                "--candidate-timeout",
                str(timeout),
                "--result-path",
                str(result_path),
                "--sim-slots",
                str(sim_slots),
                "--camera-right-inward-cm",
                str(camera_right_inward_cm),
                *(["--expose-crate-poses"] if expose_crate_poses else []),
                *(["--record-rollout"] if record_rollout else []),
                "--",
                *candidate,
            ],
            cwd=ROOT,
        ).returncode
        result = json.loads(result_path.read_text()) if result_path.is_file() else None
    return trial_summary(seed, result, status)


def summarise(trials: list[dict]) -> dict:
    scored = [t for t in trials if "error" not in t]
    return {
        "trials": len(trials),
        "clean": sum(t["clean"] for t in scored),
        "blocks_in_crate": sum(t["blocks_in_crate"] for t in scored),
        "blocks": sum(t["blocks"] for t in scored),
        "arm_contact_trials": sum(t["arm_contact_steps"] > 0 for t in scored),
        "blocks_off_table": sum(t["blocks_off_table"] for t in scored),
        "timeouts": sum(t["timed_out"] for t in scored),
        "candidate_failures": sum(t["candidate_status"] != 0 for t in scored),
        "errors": len(trials) - len(scored),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score a candidate on fixed crate-scene resets and record the result."
    )
    parser.add_argument("--resets", choices=["tuning", "heldout"], required=True)
    parser.add_argument(
        "--label", required=True, help="Name of the hypothesis or reference."
    )
    parser.add_argument("--timeout", type=float, default=300, metavar="SECONDS")
    parser.add_argument(
        "--jobs",
        type=positive_integer,
        default=1,
        help="Number of resets to evaluate concurrently",
    )
    parser.add_argument(
        "--sim-slots",
        type=positive_integer,
        help="Shared simulator slots to use, defaulting to the larger of the normal limit and --jobs",
    )
    parser.add_argument(
        "--expose-crate-poses",
        action="store_true",
        help="Allow a trusted simulator candidate to read live object poses",
    )
    parser.add_argument("--camera-right-inward-cm", type=float, default=0)
    parser.add_argument(
        "--rollout",
        action=argparse.BooleanOptionalAction,
        help="Capture the three cameras and write a side-by-side view, enabled by default with four jobs.",
    )
    parser.add_argument(
        "--rollout-dir", type=Path, help="Output directory for the eval playback view"
    )
    parser.add_argument("candidate", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    candidate = args.candidate[1:] if args.candidate[:1] == ["--"] else args.candidate
    if not candidate:
        parser.error("Give the candidate command after --")

    seeds = tomllib.loads(RESETS.read_text())[args.resets]
    sim_slots = args.sim_slots or max(SIM_SLOTS, args.jobs)
    record_rollout = (
        args.rollout
        if args.rollout is not None
        else bool(args.rollout_dir or args.jobs == 4)
    )
    started = time.time()
    started_monotonic = time.monotonic()
    results = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(
                run_trial,
                seed,
                candidate,
                args.timeout,
                sim_slots=sim_slots,
                expose_crate_poses=args.expose_crate_poses,
                record_rollout=record_rollout,
                camera_right_inward_cm=args.camera_right_inward_cm,
            )
            for seed in seeds
        ]
        try:
            for future in as_completed(futures):
                trial = future.result()
                results[trial["seed"]] = trial
                print(json.dumps(trial), flush=True)
        except KeyboardInterrupt:
            for future in futures:
                future.cancel()
            raise
    trials = [results[seed] for seed in seeds]
    summary = summarise(trials)
    record = {
        "label": args.label,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "layout_sha256": hashlib.sha256(LAYOUT.read_bytes()).hexdigest(),
        "camera_right_inward_cm": args.camera_right_inward_cm,
        "resets": args.resets,
        "seeds": seeds,
        "candidate": candidate,
        "expose_crate_poses": args.expose_crate_poses,
        "jobs": args.jobs,
        "sim_slots": sim_slots,
        "timeout_seconds": args.timeout,
        "wall_seconds": round(time.monotonic() - started_monotonic, 2),
        "summary": summary,
        "trials": trials,
    }
    if record_rollout:
        directory = args.rollout_dir or ROOT / "runs" / f"evaluation-{time.time_ns()}"
        view = write_view(directory, args.label, trials)
        record["rollout_view"] = str(view)
        print(f"Rollout view: {view}")
    RECORDS.parent.mkdir(exist_ok=True)
    with RECORDS.open("a") as records:
        fcntl.flock(records, fcntl.LOCK_EX)
        records.write(json.dumps(record) + "\n")
    print(
        f"{args.label}: {summary['clean']}/{summary['trials']} clean, "
        f"{summary['blocks_in_crate']}/{summary['blocks']} blocks in crate, "
        f"{summary['arm_contact_trials']} trials with arm contact, "
        f"{summary['timeouts']} timeouts, {summary['candidate_failures']} candidate failures, "
        f"{summary['errors']} missing outcomes. "
        f"Recorded in {RECORDS.relative_to(ROOT)}"
    )
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
