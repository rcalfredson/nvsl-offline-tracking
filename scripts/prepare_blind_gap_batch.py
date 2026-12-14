"""Draw a blind 31–45-frame queue before inference and link it to the completed batch."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil

from nvsl_offline.pipeline import assert_sources, create_run, csv_write
from nvsl_offline.recording import identity, json_write, load_pickle
from pilot_learned_gap_fills import PREDICTION_FIELDS, SELECTION_FIELDS, eligible_gap_pools, read_csv
from sample_learned_gap_batch import exclusion_videos, load_gaps


GAP_RANGE = (31, 45)


def prepare(args):
    source_plan = args.reference / "plan.json"
    reference = json.loads(source_plan.read_text())["inputs"]
    prior = json.loads(args.prior_plan.read_text())
    if reference["checkpoint"] != prior["checkpoint"]:
        raise ValueError("The reference batch and prior review used different checkpoints")
    assert_sources({"checkpoint": reference["checkpoint"]})
    exclusions = exclusion_videos(prior)
    excluded_ids = set(args.exclude_recording_id)
    if excluded_ids - {job["id"] for job in reference["recordings"]}:
        raise ValueError("An excluded recording ID is absent from the reference plan")

    minimum, maximum = GAP_RANGE
    policy = dict(reference["policy"], comparison_cap=maximum)
    rng = random.Random(args.seed)
    cases, recovery = [], []
    for job in reference["recordings"]:
        rid, video = job["id"], job["video"]
        if rid in excluded_ids or video in exclusions:
            continue
        companion = Path(job["companion"]["path"])
        assert_sources({"companion": job["companion"]})
        raw = load_pickle(companion)
        metadata = raw["tracking_metadata"]
        if Path(metadata["source_recording"]["video"]["path"]).resolve() != Path(video):
            raise ValueError(f"The companion belongs to a different recording: {companion}")
        primary, longer = eligible_gap_pools(raw, policy=policy, minimum=minimum)
        gaps = primary + longer
        if not gaps:
            continue
        if metadata.get("decode_gap"):
            recovery.append(rid)
            continue
        assert_sources({"companion": job["companion"]})
        slot, start, stop = rng.choice(gaps)
        summary = json.loads((args.reference / "recordings" / rid / "summary.json").read_text())
        offline = summary["sources"]["offline"]
        if summary["video"] != video or offline["path"] != str(companion):
            raise ValueError(f"Reference summary does not match recording {rid}")
        cases.append(dict(recording_id=rid, video=video, companion=offline,
                          fly=slot, start=start, stop_exclusive=stop, eligible_gaps=len(gaps)))
    if not cases:
        raise ValueError("No recordings with eligible gaps")
    rng.shuffle(cases)

    frames = []
    for number, case in enumerate(cases, 1):
        case["gap_id"] = f"comparison-{number:04d}"
        frames.extend(dict(companion=case["companion"]["path"], fly=case["fly"],
                           frame=frame, gap_id=case["gap_id"], category="")
                      for frame in range(case["start"], case["stop_exclusive"]))
    out = create_run(args.output.resolve())
    selection = out / "comparison-blind.csv"
    csv_write(selection, frames, SELECTION_FIELDS)
    json_write(out / "plan.json", dict(
        reference_plan=identity(source_plan, content_hash=True),
        prior_review_plan=identity(args.prior_plan, content_hash=True),
        checkpoint=reference["checkpoint"], roster_size=len(reference["recordings"]),
        gap_range=GAP_RANGE, policy=policy, seed=args.seed,
        sampling="One uniformly drawn eligible whole gap per recording, before inference.",
        excluded_recording_ids=sorted(excluded_ids), excluded_recovery_recording_ids=recovery,
        excluded_prior_recordings=sorted({job["video"] for job in reference["recordings"]} & exclusions),
        validation_selection=identity(selection, content_hash=True),
        sampled_gaps=len(cases), sampled_frames=len(frames), cases=cases,
    ))
    print(f"{len(cases)} whole gaps from distinct recordings, {len(frames)} frames")


def link(args):
    queue = json.loads((args.queue / "plan.json").read_text())
    assert_sources({"selection": queue["validation_selection"],
                    "reference": queue["reference_plan"]})
    plan_path = args.batch / "plan.json"
    batch = json.loads(plan_path.read_text())["inputs"]
    status = json.loads((args.batch / "status.json").read_text())
    reference = json.loads(Path(queue["reference_plan"]["path"]).read_text())["inputs"]
    if (status["complete"] != queue["roster_size"] or status["pending"] or status["failed"]
            or batch.get("fly") is not None or batch["recordings"] != reference["recordings"]):
        raise ValueError("Supply the completed all-slot batch for the frozen recording inventory")
    for name in ("gap_range", "policy", "checkpoint"):
        if batch[name] != queue[name]:
            raise ValueError(f"The batch and blind queue differ on {name}")
    jobs = {job["id"]: job for job in batch["recordings"]}
    predictions = []
    for case in queue["cases"]:
        job = jobs[case["recording_id"]]
        if job["video"] != case["video"] or job["companion"]["path"] != case["companion"]["path"]:
            raise ValueError(f"The batch and blind queue name different sources for {case['gap_id']}")
        directory = args.batch / "recordings" / job["id"]
        summary = json.loads((directory / "summary.json").read_text())
        if summary["sources"]["offline"] != case["companion"]:
            raise ValueError(f"The classical companion changed for {case['gap_id']}")
        matches = [gap for gap in load_gaps(directory / "proposals.csv", job, *queue["gap_range"])
                   if (gap.slot, int(gap.rows[0]["start"]), int(gap.rows[0]["stop_exclusive"]))
                   == (case["fly"], case["start"], case["stop_exclusive"])]
        if len(matches) != 1:
            raise ValueError(f"Could not find the frozen gap {case['gap_id']} in the completed batch")
        predictions.extend(dict(row, batch="comparison", gap_id=case["gap_id"]) for row in matches[0].rows)
    selection = Path(queue["validation_selection"]["path"])
    keys = ("companion", "fly", "frame", "gap_id")
    if ([tuple(row[k] for k in keys) for row in predictions] !=
            [tuple(row[k] for k in keys) for row in read_csv(selection)]):
        raise ValueError("The completed predictions do not match the frozen annotation queue")
    out = create_run(args.output.resolve())
    blind = out / "comparison-blind.csv"
    scored = out / "predictions.csv"
    shutil.copyfile(selection, blind)
    csv_write(scored, predictions, PREDICTION_FIELDS)
    json_write(out / "summary.json", dict(
        validation_batch="comparison", random_sample=True, target=queue["sampled_gaps"],
        technical_failures={}, validation_selection=identity(blind, content_hash=True),
        predictions=identity(scored, content_hash=True), source_batch=identity(plan_path, content_hash=True),
        frame_decisions=dict(Counter(row["decision"] for row in predictions)),
    ))
    print(f"Linked {len(predictions)} prediction rows to the frozen annotation queue")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    planning = commands.add_parser("prepare")
    planning.add_argument("reference", type=Path)
    planning.add_argument("--prior-plan", type=Path, required=True)
    planning.add_argument("--exclude-recording-id", action="append", default=[])
    planning.add_argument("--seed", type=int, default=20261211)
    planning.set_defaults(action=prepare)
    matching = commands.add_parser("link")
    matching.add_argument("queue", type=Path)
    matching.add_argument("batch", type=Path)
    matching.set_defaults(action=link)
    for command in (planning, matching):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        args.action(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
