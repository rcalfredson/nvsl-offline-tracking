"""Freeze a blind queue from classical gaps and link it to a completed single-fly batch."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from nvsl_offline.pipeline import assert_sources, create_run, csv_write
from nvsl_offline.recording import identity, json_write
from nvsl_offline.replay import Comparison
from pilot_learned_gap_fills import PREDICTION_FIELDS, SELECTION_FIELDS, eligible_gap_pools, read_csv
from run_learned_gap_batch import MAX_GAP_LENGTH
from sample_learned_gap_batch import load_gaps


def prepare(args):
    source_path = args.reference / "plan.json"
    source = json.loads(source_path.read_text())["inputs"]
    jobs = [job for job in source["recordings"] if job["id"] == args.recording_id]
    if len(jobs) != 1:
        raise ValueError(f"Expected one recording with ID {args.recording_id}")
    job = jobs[0]
    assert_sources(dict(checkpoint=source["checkpoint"], companion=job["companion"]))
    companion = Path(job["companion"]["path"])
    comp = Comparison.load(companion)
    if str(comp.original.video) != job["video"]:
        raise ValueError("The companion belongs to a different recording")
    comp.crop(args.fly)
    if comp.variant.raw["tracking_metadata"].get("decode_gap"):
        raise ValueError("This recording needs recovery-aware annotation")
    minimum, maximum = args.gap_range
    policy = dict(source["policy"], comparison_cap=maximum)
    primary, longer = eligible_gap_pools(comp.variant.raw, policy=policy, minimum=minimum)
    gaps = sorted((start, stop) for slot, start, stop in primary + longer if slot == args.fly)
    if not gaps:
        raise ValueError(f"No eligible gaps for recording {args.recording_id}, fly {args.fly}")
    frames = [
        dict(companion=str(companion), fly=args.fly, frame=frame,
             gap_id=f"comparison-{index:04d}", category="")
        for index, (start, stop) in enumerate(gaps, 1) for frame in range(start, stop)
    ]
    out = create_run(args.output.resolve())
    inventory = out / "inventory.csv"
    csv_write(inventory, [dict(video=job["video"], companion=str(companion))], ("video", "companion"))
    selection = out / "comparison-blind.csv"
    csv_write(selection, frames, SELECTION_FIELDS)
    json_write(out / "plan.json", dict(
        reference_plan=identity(source_path, content_hash=True), recording=job, fly=args.fly,
        gap_range=args.gap_range, policy=policy, checkpoint=source["checkpoint"],
        inventory=identity(inventory, content_hash=True),
        validation_selection=identity(selection, content_hash=True),
        gaps=len(gaps), frames=len(frames),
    ))
    print(f"Recording {args.recording_id}, fly {args.fly}: {len(gaps)} whole gaps, {len(frames)} frames")


def link(args):
    queue = json.loads((args.queue / "plan.json").read_text())
    assert_sources(dict(selection=queue["validation_selection"]))
    plan_path = args.batch / "plan.json"
    batch = json.loads(plan_path.read_text())["inputs"]
    status = json.loads((args.batch / "status.json").read_text())
    if status["complete"] != 1 or status["pending"] or status["failed"]:
        raise ValueError("The single-recording batch has not completed")
    for key in ("fly", "gap_range", "policy", "checkpoint", "inventory"):
        if batch.get(key) != queue[key]:
            raise ValueError(f"The batch and blind queue differ on {key}")
    job, = batch["recordings"]
    if {k: job[k] for k in ("video", "companion")} != {
        k: queue["recording"][k] for k in ("video", "companion")
    }:
        raise ValueError("The batch and blind queue name different recordings")
    path = args.batch / "recordings" / job["id"] / "proposals.csv"
    gaps = load_gaps(path, job, *queue["gap_range"])
    selected = read_csv(Path(queue["validation_selection"]["path"]))
    predictions = [dict(row, batch="comparison", gap_id=f"comparison-{index:04d}")
                   for index, gap in enumerate(gaps, 1) for row in gap.rows]
    keys = ("companion", "fly", "frame", "gap_id")
    if ([tuple(row[k] for k in keys) for row in selected] !=
            [tuple(row[k] for k in keys) for row in predictions]):
        raise ValueError("The completed proposal frames differ from the frozen blind queue")
    if sum(gap.releases for gap in gaps) != status["processed"].get("released_for_evaluation", 0):
        raise ValueError("The batch release count differs from its proposals")
    out = create_run(args.output.resolve())
    blind = out / "comparison-blind.csv"
    shutil.copyfile(queue["validation_selection"]["path"], blind)
    scored = out / "predictions.csv"
    csv_write(scored, predictions, PREDICTION_FIELDS)
    json_write(out / "summary.json", dict(
        validation_batch="comparison", random_sample=False, target=0, technical_failures={},
        validation_selection=identity(blind, content_hash=True),
        predictions=identity(scored, content_hash=True),
        source_batch=identity(plan_path, content_hash=True),
        frame_decisions=dict(Counter(row["decision"] for row in predictions)),
    ))
    print(f"Linked {len(predictions)} proposal rows to the frozen blind queue")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    planning = commands.add_parser("prepare")
    planning.add_argument("reference", type=Path)
    planning.add_argument("--recording-id", required=True)
    planning.add_argument("--fly", type=int, choices=range(4), required=True)
    planning.add_argument("--gap-range", type=int, nargs=2, metavar=("MIN", "MAX"), required=True)
    planning.set_defaults(action=prepare)
    matching = commands.add_parser("link")
    matching.add_argument("queue", type=Path)
    matching.add_argument("batch", type=Path)
    matching.set_defaults(action=link)
    for command in (planning, matching):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action is prepare and not 1 <= args.gap_range[0] <= args.gap_range[1] <= MAX_GAP_LENGTH:
        parser.error(f"--gap-range must satisfy 1 <= MIN <= MAX <= {MAX_GAP_LENGTH}")
    try:
        args.action(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
