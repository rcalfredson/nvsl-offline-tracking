"""Mix flagged and near-cutoff gaps in a blind annotation queue."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

from nvsl_offline.pipeline import assert_sources
from nvsl_offline.recording import identity, json_write, load_pickle
from sample_learned_gap_batch import RELEASED, load_gaps, save_sample


def gap_key(row):
    return row["video"], int(row["fly"]), int(row["start"]), int(row["stop_exclusive"])


def release_steps(gap):
    releases = [row for row in gap.rows if row["decision"] == RELEASED]
    steps = []
    for first, second in zip(releases, releases[1:]):
        elapsed = float(second["timestamp"]) - float(first["timestamp"])
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"Invalid elapsed time in {first['video']}, gap {first['gap_id']}")
        distance = math.hypot(*(float(second[f"backup_{axis}"]) - float(first[f"backup_{axis}"])
                                for axis in ("x", "y")))
        steps.append(dict(first=int(first["frame"]), second=int(second["frame"]),
                          elapsed_seconds=elapsed, distance_px=distance, speed_px_s=distance/elapsed))
    return steps


def sample(args):
    batch = args.batch.resolve()
    plan_path, status_path = batch / "plan.json", batch / "status.json"
    plan = json.loads(plan_path.read_text())["inputs"]
    status = json.loads(status_path.read_text())
    if (plan["gap_range"] != [16, 30] or status["complete"] != len(plan["recordings"])
            or status["failed"] or status["pending"]):
        raise ValueError("Supply a completed 16–30-frame batch")
    reviewed = set()
    for path in args.prior_cases:
        reviewed.update(gap_key(row) for row in json.loads(path.read_text()))

    rng = random.Random(args.seed)
    by_stratum = {"flagged": [], "below_cutoff": []}
    metadata, scan_counts, excluded_recovery = {}, Counter(), set()
    for job in plan["recordings"]:
        directory = batch / "recordings" / job["id"]
        summary = json.loads((directory / "summary.json").read_text())
        if (summary["id"], summary["video"]) != (job["id"], job["video"]):
            raise ValueError(f"Recording summary does not match the batch plan: {directory}")
        path = directory / "proposals.csv"
        gaps = load_gaps(path, job, *plan["gap_range"])
        expected = summary["by_length"]["16-30"]
        if len(gaps) != expected.get("gaps", 0) or sum(g.releases for g in gaps) != expected.get(RELEASED, 0):
            raise ValueError(f"Proposal counts differ from the recording summary: {path}")
        candidates = []
        for gap in gaps:
            steps = release_steps(gap)
            peak = max((edge["speed_px_s"] for edge in steps), default=0)
            if peak < args.control_floor:
                continue
            stratum = "flagged" if peak > args.cutoff else "below_cutoff"
            scan_counts[stratum] += 1
            key = gap_key(gap.rows[0])
            if key in reviewed:
                continue
            candidates.append((stratum, key, gap, peak, steps))
        if not candidates:
            continue
        offline = summary["sources"]["offline"]
        if offline["path"] != job["companion"]["path"]:
            raise ValueError(f"Recording summary names a different companion: {directory}")
        assert_sources(dict(offline=offline))
        if load_pickle(Path(offline["path"]))["tracking_metadata"].get("decode_gap"):
            excluded_recovery.add(job["id"])
            continue
        for stratum, key, gap, peak, steps in candidates:
            by_stratum[stratum].append((job, path, gap))
            metadata[key] = dict(stratum=stratum, peak_release_step_px_s=peak, release_steps=steps)

    if len(by_stratum["below_cutoff"]) < args.controls:
        raise ValueError(f"Only {len(by_stratum['below_cutoff'])} fresh near-cutoff gaps")
    controls = by_stratum["below_cutoff"]
    rng.shuffle(controls)
    controls = sorted(controls, key=lambda case: metadata[gap_key(case[2].rows[0])]["peak_release_step_px_s"],
                      reverse=True)[:args.controls]
    selected = by_stratum["flagged"] + controls
    output = args.output.resolve()
    save_sample(output, selected, dict(
        source_plan=identity(plan_path, content_hash=True), source_status=identity(status_path, content_hash=True),
        prior_cases=[identity(path, content_hash=True) for path in args.prior_cases],
        policy=plan["policy"], seed=args.seed,
        sampling="All fresh flagged gaps, with the closest fresh gaps below the cutoff as controls.",
    ), target=0, random_sample=False, rng=rng)
    cases = json.loads((output / "cases.json").read_text())
    json_write(output / "continuity-key.json", dict(
        cutoff_px_s=args.cutoff, control_floor_px_s=args.control_floor,
        scanned_candidates=dict(scan_counts), excluded_recovery_recording_ids=sorted(excluded_recovery),
        available_fresh={key: len(value) for key, value in by_stratum.items()},
        cases={row["gap_id"]: metadata[gap_key(row)] for row in cases},
    ))
    print(f"Fresh flagged gaps: {len(by_stratum['flagged'])}; near-cutoff gaps selected: {len(controls)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--prior-cases", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, default=450)
    parser.add_argument("--control-floor", type=float, default=250)
    parser.add_argument("--controls", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if not 0 < args.control_floor < args.cutoff < math.inf or args.controls < 1:
        parser.error("Use positive thresholds with control floor below cutoff and at least one control")
    try:
        sample(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
