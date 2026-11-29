import argparse
import html
import json
import shutil
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: dark; font: 16px system-ui; background: #10161e; color: #f0f4f9 }}
body {{ margin: 28px auto; padding: 0 20px; max-width: 1840px }}
h1 {{ font-size: 1.65rem }}
h2 {{ margin: 30px 0 8px; font-size: 1.15rem }}
.track {{ overflow-x: auto }}
.grid {{ display: grid; grid-template-columns: repeat(4, minmax(220px, 1fr)); gap: 12px }}
article {{ background: #1c2633; border: 1px solid #37465b; border-radius: 8px; overflow: hidden }}
h3, article p {{ padding: 0 12px; margin: 8px 0 }}
article h3 {{ font-size: 1rem }}
article p {{ color: #c4d0dd; font-size: .85rem }}
video {{ width: 100%; display: block; background: #151e28; aspect-ratio: 5 / 4 }}
.controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin: 0 0 12px }}
button {{ padding: 6px 12px; font: inherit }}
input {{ width: min(48vw, 520px); accent-color: #9ad4ff }}
.empty {{ min-height: 140px; display: grid; place-content: center }}
</style>
</head>
<body>
<h1>{title}</h1>
{groups}
<script>
for (const batch of document.querySelectorAll("section")) {{
 const videos = [...batch.querySelectorAll("video")];
 if (!videos.length) continue;
 const button = batch.querySelector("button.play");
 const slider = batch.querySelector("input");
 const timeLabel = batch.querySelector("output");
 const duration = () => Math.max(0, ...videos.map(v => v.duration || 0));
 const seek = time => {{
   for (const v of videos) if (v.readyState) v.currentTime = Math.min(time, v.duration);
   slider.value = time;
   timeLabel.textContent = Number(time).toFixed(1) + " s";
 }};
 const pause = () => {{
   for (const v of videos) v.pause();
   button.textContent = "Play all";
 }};
 for (const v of videos) v.addEventListener("loadedmetadata", () => {{ slider.max = duration(); }});
 button.addEventListener("click", () => {{
   if (videos.some(v => !v.paused)) {{ pause(); return; }}
   const start = Number(slider.value) >= duration() - 0.05 ? 0 : Number(slider.value);
   seek(start);
   for (const v of videos) if (v.currentTime < v.duration) v.play().catch(() => {{}});
   button.textContent = "Pause all";
 }});
 batch.querySelector(".restart").addEventListener("click", () => {{ pause(); seek(0); }});
 slider.addEventListener("input", () => {{ pause(); seek(Number(slider.value)); }});
 setInterval(() => {{
   if (button.textContent === "Play all") return;
   const clock = Math.max(...videos.map(v => v.currentTime));
   slider.value = clock;
   timeLabel.textContent = clock.toFixed(1) + " s";
   if (videos.every(v => v.paused)) {{ pause(); return; }}
   for (const v of videos) if (!v.paused && clock - v.currentTime > 0.3) v.currentTime = Math.min(clock, v.duration);
 }}, 200);
}}
</script>
</body>
</html>
"""


def run_card(output: Path, number: int, trial: dict) -> str:
    label = str(trial.get("label") or f"Seed {trial['seed']}")
    status = (
        "Timed out"
        if trial.get("timed_out")
        else {0: "Candidate passed", None: "No outcome"}.get(
            trial.get("candidate_status"), "Candidate failed"
        )
    )
    if "clean" in trial:
        status += " · " + ("Clean scene" if trial["clean"] else "Scene incomplete")
    steps = trial.get(
        "arm_contact_steps", (trial.get("scene_outcome") or {}).get("arm_contact_steps")
    )
    if steps is not None:
        status += f" · {steps} arm contact steps"
    logs = trial.get("logs")
    recording = Path(logs) / "rollout.mp4" if logs else None
    media = '<p class="empty">Recording unavailable</p>'
    if recording and recording.is_file():
        filename = f"run-{number:03d}.mp4"
        shutil.copyfile(recording, output / filename)
        media = f'<video muted playsinline preload="metadata" src="{filename}" aria-label="{html.escape(label)}"></video>'
    return f"<article><h3>{html.escape(label)}</h3>{media}<p>{html.escape(status)}</p></article>"


def write_view(output: Path, title: str, trials: list[dict]) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    groups = []
    for start in range(0, len(trials), 4):
        cards = "".join(
            run_card(output, i, trial)
            for i, trial in enumerate(trials[start : start + 4], start + 1)
        )
        groups.append(
            f"<section><h2>Runs {start + 1}&ndash;{min(start + 4, len(trials))}</h2>"
            '<div class="controls"><button class="play" type="button">Play all</button>'
            '<button class="restart" type="button">Restart</button>'
            '<input type="range" min="0" max="0" step="0.1" value="0" aria-label="Shared playback time">'
            "<output>0.0 s</output></div>"
            f'<div class="track"><div class="grid">{cards}</div></div></section>'
        )
    index = output / "index.html"
    index.write_text(PAGE.format(title=html.escape(title), groups="\n".join(groups)))
    return index


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare recorded Rua runs in a shared playback view."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Rua evaluation")
    parser.add_argument(
        "results", type=Path, nargs="+", help="run_sim --result-path files"
    )
    args = parser.parse_args()
    trials = [
        {
            **json.loads(path.read_text()),
            "label": path.stem.replace("-", " ").capitalize(),
        }
        for path in args.results
    ]
    print(write_view(args.output, args.title, trials))


if __name__ == "__main__":
    main()
