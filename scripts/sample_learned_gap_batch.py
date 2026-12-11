"""Prepare blind whole-gap annotation lists from a completed learned batch."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

from nvsl_offline.pipeline import assert_sources, create_run, csv_write
from nvsl_offline.recording import identity, json_write, load_pickle
from pilot_learned_gap_fills import PREDICTION_FIELDS, SELECTION_FIELDS, read_csv


RELEASED = "released_for_evaluation"
LENGTH_BANDS = ((16, 20), (21, 25), (26, 30))


@dataclass(frozen=True)
class Gap:
    rows: list

    @property
    def slot(self):
        return int(self.rows[0]["fly"])

    @property
    def length(self):
        return len(self.rows)

    @property
    def releases(self):
        return sum(row["decision"] == RELEASED for row in self.rows)


def load_gaps(path, job, minimum, maximum):
    groups = defaultdict(list)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != PREDICTION_FIELDS:
            raise ValueError(f"Unexpected proposal columns in {path}")
        for row in reader:
            if (row["video"] != job["video"] or row["companion"] != job["companion"]["path"]
                    or not 0 <= int(row["fly"]) <= 3):
                raise ValueError(f"Proposal source or fly slot differs from the batch plan in {path}")
            groups[row["gap_id"]].append(row)
    gaps = []
    seen = set()
    for rows in groups.values():
        first = rows[0]
        slot, start, stop = (int(first[key]) for key in ("fly", "start", "stop_exclusive"))
        if (not minimum <= stop - start <= maximum or len(rows) != stop - start
                or any((int(row["fly"]), int(row["start"]), int(row["stop_exclusive"]),
                        int(row["frame"])) != (slot, start, stop, frame)
                       for frame, row in enumerate(rows, start))):
            raise ValueError(f"Invalid whole gap {first['gap_id']} in {path}")
        for row in rows:
            key = slot, int(row["frame"])
            if key in seen:
                raise ValueError(f"Duplicate proposal frame {key} in {path}")
            seen.add(key)
            if row["decision"] == RELEASED and not all(
                    math.isfinite(float(row[f"backup_{axis}"])) for axis in ("x", "y")):
                raise ValueError(f"Invalid released center at {key} in {path}")
        gaps.append(Gap(rows))
    return gaps


def exclusion_videos(previous):
    excluded = set(previous["excluded_inventory_recordings"])
    # Include labels added since the earlier plan was frozen.
    for source in previous["exclusions"]:
        excluded.update(str(Path(row["video"]).resolve())
                        for row in read_csv(Path(source["path"])) if row["video"])
    return excluded


def save_sample(output, cases, provenance, *, target, random_sample, rng):
    rng.shuffle(cases)
    predictions, selection, details = [], [], []
    for number, (job, path, gap) in enumerate(cases, 1):
        gap_id = f"comparison-{number:04d}"
        first = gap.rows[0]
        details.append(dict(gap_id=gap_id, recording_id=job["id"], video=job["video"],
                            fly=gap.slot, start=first["start"], stop_exclusive=first["stop_exclusive"],
                            released_centers=gap.releases, source_gap_id=first["gap_id"],
                            source_proposals=identity(path, content_hash=True)))
        for row in gap.rows:
            predictions.append(dict(row, batch="comparison", gap_id=gap_id))
            selection.append(dict(companion=row["companion"], fly=row["fly"], frame=row["frame"],
                                  gap_id=gap_id, category=""))
    output.mkdir()
    blind = output / "comparison-blind.csv"
    scored = output / "predictions.csv"
    csv_write(blind, selection, SELECTION_FIELDS)
    csv_write(scored, predictions, PREDICTION_FIELDS)
    json_write(output / "cases.json", details)
    json_write(output / "summary.json", dict(
        **provenance, validation_batch="comparison", random_sample=random_sample, target=target,
        technical_failures={}, predictions=identity(scored, content_hash=True),
        validation_selection=identity(blind, content_hash=True),
        sampled_gaps=len(cases), sampled_frames=len(selection),
        gaps_with_releases=sum(bool(gap.releases) for _, _, gap in cases),
        gap_lengths=dict(sorted(Counter(gap.length for _, _, gap in cases).items())),
    ))
    print(f"{output.name}: {len(cases)} whole gaps, {len(selection)} frames", flush=True)


def sample(args):
    batch = args.batch.resolve()
    plan_path, status_path = batch / "plan.json", batch / "status.json"
    plan = json.loads(plan_path.read_text())["inputs"]
    status = json.loads(status_path.read_text())
    jobs = plan["recordings"]
    if status["complete"] != len(jobs) or status["failed"] or status["pending"]:
        raise ValueError("The source batch must be complete")
    if plan["gap_range"] != [16, 30]:
        raise ValueError("Expected a batch of 16–30-frame gaps")
    previous = json.loads(args.prior_plan.read_text())
    if plan["checkpoint"] != previous["checkpoint"]:
        raise ValueError("The batch and prior validation plan used different checkpoints")
    excluded = exclusion_videos(previous)
    job_ids = {job["id"] for job in jobs}
    high_loss = {recording: int(slot) for recording, slot in (key.split("/") for key in args.high_loss)}
    if len(high_loss) != len(args.high_loss) or high_loss.keys() - job_ids or any(
            not 0 <= slot <= 3 for slot in high_loss.values()):
        raise ValueError("High-loss targets need distinct batch recording IDs and fly slots 0–3")
    rng = random.Random(args.seed)
    candidates, targeted, recovery = [], [], []
    for job in jobs:
        rid, video = job["id"], job["video"]
        directory = batch / "recordings" / rid
        summary = json.loads((directory / "summary.json").read_text())
        if summary["video"] != video or summary["id"] != rid:
            raise ValueError(f"Recording summary does not match the batch plan: {directory}")
        counts = summary["by_length"]["16-30"]
        if rid not in high_loss and (video in excluded or not counts.get("gaps", 0)):
            continue
        offline = summary["sources"]["offline"]
        assert_sources({"companion": job["companion"]})
        if offline["path"] != job["companion"]["path"]:
            raise ValueError(f"Recording summary names a different companion: {directory}")
        raw = load_pickle(Path(offline["path"]))
        if raw["tracking_metadata"].get("decode_gap"):
            # The annotation GUI uses regular OpenCV frame seeking.
            recovery.append(rid)
            if rid in high_loss:
                raise ValueError(f"High-loss target {rid} needs recovery-aware annotation")
            continue
        path = directory / "proposals.csv"
        gaps = load_gaps(path, job, *plan["gap_range"])
        if (len(gaps) != counts.get("gaps", 0)
                or sum(gap.releases for gap in gaps) != counts.get(RELEASED, 0)):
            raise ValueError(f"Proposals do not reconcile with the recording summary: {path}")
        by_source = job, path
        if rid in high_loss:
            eligible = [gap for gap in gaps if gap.slot == high_loss[rid]]
            if not eligible:
                raise ValueError(f"No eligible gaps for {rid}/{high_loss[rid]}")
            for lo, hi in LENGTH_BANDS:
                pool = [gap for gap in eligible if lo <= gap.length <= hi]
                if pool:
                    targeted.append((*by_source, rng.choice(pool)))
            continue
        candidates.append((*by_source, rng.choice(gaps)))

    rng.shuffle(candidates)
    selected, released = [], 0
    for case in candidates:
        selected.append(case)
        released += bool(case[2].releases)
        if released == args.target:
            break
    if released != args.target:
        raise ValueError(f"Only {released} sampled gaps have releases; requested {args.target}")

    out = create_run(args.output.resolve())
    common = dict(
        source_plan=identity(plan_path, content_hash=True),
        source_status=identity(status_path, content_hash=True),
        prior_validation_plan=identity(args.prior_plan, content_hash=True),
        policy=plan["policy"], seed=args.seed,
    )
    save_sample(out / "random", selected, dict(
        **common, sampling="Uniform recording order; one uniform eligible gap per recording. "
        "Prior exclusions and high-loss recordings are held out.",
        candidate_recordings=len(candidates), excluded_recovery_recording_ids=recovery,
    ), target=args.target, random_sample=True, rng=rng)
    if targeted:
        save_sample(out / "high-loss", targeted, dict(
            **common, sampling="One uniform eligible gap per available length band per specified fly.",
            fly_slots=high_loss, length_bands=LENGTH_BANDS,
        ), target=0, random_sample=False, rng=rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--prior-plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", type=int, default=300, help="Random gaps with released centers")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--high-loss", action="append", default=[], metavar="RECORDING_ID/SLOT")
    args = parser.parse_args()
    if args.target < 1:
        parser.error("--target must be positive")
    try:
        sample(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
