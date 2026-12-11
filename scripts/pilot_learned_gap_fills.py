"""Draw, score, and assess a blind pilot of the frozen learned gap detector."""

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import random
from time import monotonic

import cv2
import numpy as np

from annotate_benchmark import load_labels, read_selection
from evaluate_temporal_centers import proposals
from learned_center_pilot import (
    CachedFrameReader, MODEL_VERSION, Target, audited_background, build_model,
    gap_anchors, image_tensor, init_torch, measurement_frames, pixel_crops,
    source_center, target_key, validate_label,
)
from nvsl_offline.pipeline import assert_sources, create_run, csv_write, producer
from nvsl_offline.recording import identity, json_write, load_pickle
from nvsl_offline.replay import Comparison
from run_learned_gap_backup import UNAVAILABLE


POLICY = dict(version=1, primary_cap=5, comparison_cap=15,
              reasons=["no_candidate", "no_core"], anchor_offsets=[0, 2, 5],
              anchor_radius_frames=12, cutoff=0.9365968108177185,
              hold_speed_px_per_second=450, accuracy_radius_px=10)
MANIFEST_FIELDS = ("batch", "draw", "video", "companion", "fly", "start",
                   "stop_exclusive", "eligible_gaps_in_recording", "category")
SELECTION_FIELDS = ("companion", "fly", "frame", "gap_id", "category")
PREDICTION_FIELDS = (
    "batch", "gap_id", "video", "companion", "fly", "frame", "timestamp",
    "start", "stop_exclusive", "offline_reason", "offline_status", "decision",
    "primary_policy_eligible", "localizable_score", "candidate_x", "candidate_y", "rival_x", "rival_y",
    "rival_relative_heat", "previous_context_frames", "next_context_frames",
    "before_x", "before_y", "after_x", "after_y", "required_speed_px_per_second",
    "backup_x", "backup_y", "roi",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def gap_bounds(finite):
    edges = np.flatnonzero(np.diff(np.r_[False, ~finite, False]))
    return zip(edges[::2], edges[1::2], strict=True)


def supported(anchors, start, stop, *, policy=POLICY):
    before, after = anchors
    radius = policy["anchor_radius_frames"]
    return (None not in before + after and len(set(before)) == len(set(after)) == 3
            and before[0] == start - 1 and after[0] == stop
            and start - before[-1] <= radius and after[-1] - (stop - 1) <= radius)


def gap_pool(companion):
    raw = load_pickle(companion)
    video = raw["tracking_metadata"]["source_recording"]["video"]["path"]
    return str(Path(video).resolve()), *eligible_gap_pools(raw)


def eligible_gap_pools(raw, *, policy=POLICY, minimum=1):
    quality = raw["tracking_quality"]
    finite = np.isfinite(raw["x"]) & np.isfinite(raw["y"])
    measured = finite & np.isin(quality["status"], [
        quality["status_codes"][name] for name in ("observed", "recovered")
    ])
    permitted = np.isin(quality["reason"], [
        code for name, code in quality["reason_codes"].items() if name in policy["reasons"]
    ])
    primary, comparison = [], []
    for slot, slot_finite in enumerate(finite):
        frames = np.flatnonzero(measured[slot])
        if len(frames) < 6:
            continue
        for start, stop in gap_bounds(slot_finite):
            length = stop - start
            if (not minimum <= length <= policy["comparison_cap"] or start == 0 or stop == len(slot_finite)
                    or not measured[slot, start-1] or not measured[slot, stop]
                    or not permitted[slot, start:stop].any()):
                continue
            anchors = gap_anchors(frames, start, policy["anchor_offsets"])
            if supported(anchors, start, stop, policy=policy):
                pool = primary if length <= policy["primary_cap"] else comparison
                pool.append((slot, int(start), int(stop)))
    return primary, comparison


def code_sources():
    names = ("pilot_learned_gap_fills.py", "learned_center_pilot.py",
             "evaluate_temporal_centers.py", "run_learned_gap_backup.py",
             "annotate_benchmark.py")
    return {name: identity(Path(__file__).with_name(name), content_hash=True) for name in names}


def plan(args):
    inventory = {}
    for row in read_csv(args.inventory):
        video = str(Path(row["video"]).resolve())
        companion = str(Path(row["companion"]).resolve(strict=True))
        if inventory.setdefault(video, companion) != companion:
            raise ValueError(f"Multiple classical companions for {video}")
    targeted = [row for path in args.target_selection for row in read_csv(path)]
    probe_targets = {}
    for row in targeted:
        if row.get("category") == "random_fill":
            continue
        companion = str(Path(row["companion"]).resolve(strict=True))
        key = (companion, int(row["fly"]), int(row["frame"]))
        probe_targets.setdefault(key, row.get("category") or "targeted")
    videos_by_companion = {companion: video for video, companion in inventory.items()}
    excluded = {str(Path(row["video"]).resolve()) for path in args.exclude_labels
                for row in read_csv(path) if row.get("video")}
    validation_batch = args.validation_batch
    excluded.update(str(Path(row["video"]).resolve()) for path in args.exclude_cases
                    for row in read_csv(path) if row["batch"] == validation_batch)
    excluded.update(videos_by_companion[key[0]] for key in probe_targets)
    rng = random.Random(args.seed)
    draws = {"primary": [], "comparison": [], "targeted": []}
    companions = {}
    for index, (video, companion) in enumerate(sorted(inventory.items()), 1):
        if video in excluded:
            continue
        path = Path(companion)
        source = identity(path)
        observed_video, primary, comparison = gap_pool(path)
        if observed_video != video or identity(path) != source:
            raise ValueError(f"Classical companion does not match inventory: {path}")
        for batch, pool in (("primary", primary), ("comparison", comparison)):
            if pool and (validation_batch == "primary" or batch == validation_batch):
                fly, start, stop = rng.choice(pool)
                draws[batch].append(dict(batch=batch, video=video, companion=companion, fly=fly,
                                         start=start, stop_exclusive=stop, category="",
                                         eligible_gaps_in_recording=len(pool)))
                companions[companion] = source
        if index % 100 == 0:
            print(f"Read {index} of {len(inventory)} inventory entries", flush=True)
    for (companion, fly, frame), category in probe_targets.items():
        video = videos_by_companion[companion]
        companions[companion] = identity(Path(companion))
        draws["targeted"].append(dict(batch="targeted", video=video, companion=companion, fly=fly,
                                     start=frame, stop_exclusive=frame+1, category=category,
                                     eligible_gaps_in_recording=""))
    rng.shuffle(draws["primary"])
    rng.shuffle(draws["comparison"])
    if (len(draws[validation_batch]) < args.target or
            (validation_batch == "primary" and len(draws["comparison"]) < args.comparison_cases)):
        raise ValueError("The eligible recording pools are too small for the requested sample")
    out = create_run(args.output)
    rows = [dict(row, draw=index) for batch in draws.values() for index, row in enumerate(batch, 1)]
    csv_write(out / "draws.csv", rows, MANIFEST_FIELDS)
    json_write(out / "plan.json", dict(
        policy=POLICY, seed=args.seed, target=args.target, comparison_cases=args.comparison_cases,
        validation_batch=validation_batch,
        sampling="Uniform recording order; one uniformly drawn eligible gap per recording per batch.",
        inventory=identity(args.inventory, content_hash=True), inventory_recordings=len(inventory),
        excluded_inventory_recordings=sorted(excluded & inventory.keys()),
        exclusions=[identity(path, content_hash=True) for path in args.exclude_labels],
        prior_cases=[identity(path, content_hash=True) for path in args.exclude_cases],
        targeted_inputs=[identity(path, content_hash=True) for path in args.target_selection],
        checkpoint=identity(args.checkpoint, content_hash=True), companions=companions,
        draws=identity(out / "draws.csv", content_hash=True), producer=producer(),
        scripts=code_sources(),
    ))
    print(f"Saved {len(draws[validation_batch])} {validation_batch} draws and reserves in {out}", flush=True)


def score_case(row, comp, torch, model, background, options, *, measurements=None,
               reader_factory=CachedFrameReader, policy=POLICY, device="cpu", timings=None):
    batch = row["batch"]
    slot, start, stop = (int(row[key]) for key in ("fly", "start", "stop_exclusive"))
    if str(comp.original.video) != row["video"] or not 0 <= start < stop <= comp.nframes:
        raise ValueError("The draw does not match the recording")
    roi = comp.crop(slot)
    measured = (measurement_frames(comp) if measurements is None else measurements)[slot]
    anchors = gap_anchors(measured, start, policy["anchor_offsets"])
    gap_start, gap_stop = start, stop
    if batch == "targeted" and source_center(comp.variant, slot, start) is None:
        x, y = (comp.variant.arrays[key][slot] for key in ("x", "y"))
        finite = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
        index = finite.searchsorted(start)
        gap_start = int(finite[index-1]) + 1 if index else 0
        gap_stop = int(finite[index]) if index < len(finite) else comp.nframes
    supported_gap = supported(anchors, gap_start, gap_stop, policy=policy)
    before, after = (source_center(comp.variant, slot, side[0]) if side[0] is not None else
                     (None, None) for side in anchors)
    cap = policy["primary_cap"] if batch == "primary" else policy["comparison_cap"]
    minimum = 1 if batch == "primary" else policy["primary_cap"] + 1
    if batch != "targeted" and not (supported_gap and minimum <= stop - start <= cap):
        raise ValueError("The draw no longer meets the gap support policy")
    rows, targets = {}, []
    for frame in range(start, stop):
        reason = comp.reason_names.get(int(comp.reasons[slot, frame]), "")
        offline = source_center(comp.variant, slot, frame)
        if offline is not None and batch != "targeted":
            raise ValueError("A sampled gap contains an offline center")
        decision = "ineligible_reason"
        if offline is not None:
            decision = "offline_present"
        elif reason in UNAVAILABLE:
            decision = reason
        rows[frame] = dict(
            batch=batch, gap_id=f"{batch}-{int(row['draw']):04d}", video=row["video"], companion=row["companion"],
            fly=slot, frame=frame, timestamp=float(comp.original.ts[frame]), start=gap_start,
            stop_exclusive=gap_stop, primary_policy_eligible=(
                offline is None and supported_gap and gap_stop - gap_start <= policy["primary_cap"]
                and reason in policy["reasons"]),
            offline_reason=reason, offline_status=comp.provenance(slot, frame), decision=decision,
            previous_context_frames=" ".join(str(i) for i in anchors[0] if i is not None),
            next_context_frames=" ".join(str(i) for i in anchors[1] if i is not None),
            before_x=before[0], before_y=before[1], after_x=after[0], after_y=after[1],
            roi=json.dumps(roi),
        )
        if offline is None and reason not in UNAVAILABLE and (batch == "targeted" or reason in policy["reasons"]):
            targets.append(Target(rows[frame], roi, None, None, reason, comp.nframes,
                                  anchors=anchors, residual_background=background))
    for target, pixels in pixel_crops(targets, reader_factory=reader_factory, **options):
        started = monotonic() if timings is not None else None
        heat, logit = model(image_tensor(torch, pixels).to(device))
        # Blocking copies finish the CUDA forward before stopping the timer.
        heat, logit = heat.cpu(), logit.cpu()
        if timings is not None:
            timings["inference_seconds"] += monotonic() - started
            timings["inference_frames"] += 1
        if not torch.isfinite(logit):
            raise ValueError("The detector returned a nonfinite localizability score")
        peaks = proposals(heat.numpy(), roi)
        top = peaks[0]
        score = float(logit.sigmoid())
        frame = target.row["frame"]
        speed = None
        if supported_gap:
            speed = comp.fps * max(math.dist(top.center, before)/(frame-gap_start+1),
                                   math.dist(top.center, after)/(gap_stop-frame))
        row = rows[frame]
        row.update(localizable_score=score, candidate_x=top.center[0], candidate_y=top.center[1],
                   required_speed_px_per_second=speed, decision="abstained")
        if len(peaks) > 1:
            rival = peaks[1]
            row.update(rival_x=rival.center[0], rival_y=rival.center[1], rival_relative_heat=rival.relative_heat)
        if score >= policy["cutoff"]:
            if batch == "targeted":
                row["decision"] = ("targeted_held_motion"
                                   if row["primary_policy_eligible"] and speed > policy["hold_speed_px_per_second"]
                                   else "targeted_above_cutoff")
            elif speed > policy["hold_speed_px_per_second"]:
                row["decision"] = "held_motion"
            else:
                row.update(decision="released_for_evaluation", backup_x=top.center[0], backup_y=top.center[1])
    return list(rows.values())


def load_frozen_detector(checkpoint, threads, device="cpu"):
    if device == "cuda":
        # Required by deterministic CUDA operations on applicable cuBLAS versions.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch = init_torch(threads, seed=7)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable in this PyTorch environment")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    options = dict(anchor_offsets=tuple(state.get("anchor_offsets", ())),
                   background_residual=state.get("background_residual", False),
                   context_step=state.get("context_step", 0),
                   context_seconds=tuple(state.get("context_seconds", ())))
    if (state["version"] != MODEL_VERSION or options["anchor_offsets"] != tuple(POLICY["anchor_offsets"])
            or not options["background_residual"] or state.get("clip_residual", True)
            or options["context_step"] or options["context_seconds"]):
        raise ValueError("Checkpoint does not use the frozen pilot input settings")
    model = build_model(torch, **options)
    model.load_state_dict(state["state"])
    model.eval()
    return torch, model.to(device), dict(options, clip_residual=False)


def score(args):
    plan_path = args.plan / "plan.json"
    config = json.loads(plan_path.read_text())
    validation_batch = config.get("validation_batch", "primary")
    if config["policy"] != POLICY:
        raise ValueError("The saved plan uses a different policy")
    assert_sources(dict(draws=config["draws"], checkpoint=config["checkpoint"]))
    assert_sources(config["scripts"])
    rng = random.Random(config["seed"] + 1)
    torch, model, options = load_frozen_detector(config["checkpoint"]["path"], args.threads)
    out = create_run(args.output)
    draws = read_csv(Path(config["draws"]["path"]))
    predictions, cases, selected = [], [], []
    sources = {}
    released = Counter()
    attempted = Counter()
    previous_companion = None
    with torch.inference_mode():
        for row in draws:
            batch, companion = row["batch"], row["companion"]
            if batch == validation_batch and released[batch] >= config["target"]:
                continue
            if batch != validation_batch and batch == "comparison" and attempted[batch] >= config["comparison_cases"]:
                continue
            attempted[batch] += 1
            try:
                if companion != previous_companion:
                    previous_companion = None
                    assert_sources(dict(offline=config["companions"][companion]))
                    comp = Comparison.load(companion)
                    background, bg_source = audited_background(comp)
                    sources[companion] = dict(**comp.original.sources(),
                                              offline=identity(Path(companion), content_hash=True),
                                              background=bg_source)
                    previous_companion = companion
                rows = score_case(row, comp, torch, model, background, options)
                n_released = sum(r["decision"] == "released_for_evaluation" for r in rows)
                released[batch] += bool(n_released)
                predictions.extend(rows)
                selected.extend(dict(companion=companion, fly=r["fly"], frame=r["frame"],
                                     gap_id=r["gap_id"], category=row["category"]) for r in rows)
                cases.append(dict(row, released_centers=n_released, error=""))
            except (OSError, ValueError, cv2.error) as exc:
                print(f"{batch} draw {row['draw']} could not be scored: {exc}", flush=True)
                cases.append(dict(row, released_centers=0, error=str(exc)))
            if batch == validation_batch and attempted[batch] % 25 == 0:
                print(f"Scored {attempted[batch]} {batch} draws, {released[batch]} with releases", flush=True)
    csv_write(out / "cases.csv", cases, (*MANIFEST_FIELDS, "released_centers", "error"))
    csv_write(out / "predictions.csv", predictions, PREDICTION_FIELDS)
    # Shuffle whole gaps so annotation order does not reveal the inference stopping point.
    for batch in ("primary", "comparison", "targeted"):
        if batch not in attempted and batch != validation_batch:
            continue
        groups = {}
        for row in selected:
            if row["gap_id"].startswith(batch + "-"):
                groups.setdefault(row["gap_id"], []).append(row)
        order = list(groups)
        rng.shuffle(order)
        csv_write(out / f"{batch}-blind.csv", (r for key in order for r in groups[key]), SELECTION_FIELDS)
    json_write(out / "summary.json", dict(
        plan=identity(plan_path, content_hash=True), policy=POLICY, checkpoint=config["checkpoint"],
        inputs=options, torch_version=str(torch.__version__),
        threads=args.threads, sources=sources, attempted=dict(attempted), released_gaps=dict(released),
        target=config["target"], validation_batch=validation_batch,
        technical_failures=dict(Counter(row["batch"] for row in cases if row["error"])),
        frame_decisions={batch: dict(Counter(r["decision"] for r in predictions if r["batch"] == batch))
                         for batch in attempted},
        predictions=identity(out / "predictions.csv", content_hash=True),
        validation_selection=identity(out / f"{validation_batch}-blind.csv", content_hash=True),
    ))
    print(f"Saved {released[validation_batch]} {validation_batch} gaps with releases and blind lists in {out}",
          flush=True)


def assess(args):
    summary = json.loads((args.run / "summary.json").read_text())
    batch = summary.get("validation_batch", "primary")
    selection = summary.get("validation_selection") or summary["primary_selection"]
    assert_sources(dict(predictions=summary["predictions"], selection=selection))
    fields, labels = read_selection(args.run / f"{batch}-blind.csv")
    predictions = [row for row in read_csv(args.run / "predictions.csv") if row["batch"] == batch]
    video_by_companion = {row["companion"]: row["video"] for row in predictions}
    for label in labels:
        label["video"] = video_by_companion[label["companion"]]
    if not args.labels.is_file():
        raise ValueError("Supply a completed blind annotation CSV")
    load_labels(args.labels, fields, labels)
    by_key = {target_key(row): row for row in labels}
    counts, released_gaps, failed_gaps = Counter(), set(), set()
    outcomes, errors = [], []
    for row in predictions:
        label = by_key[target_key(row)]
        status = label.get("status", "")
        truth = validate_label(label, json.loads(row["roi"]))
        counts[status or "unlabeled"] += 1
        error = None
        outcome = row["decision"]
        if outcome == "released_for_evaluation":
            released_gaps.add(row["gap_id"])
            counts["released"] += 1
            outcome = status or "unlabeled"
            if truth is not None:
                error = math.dist(truth, (float(row["backup_x"]), float(row["backup_y"])))
                errors.append(error)
                outcome = "correct" if error <= POLICY["accuracy_radius_px"] else "wrong_center"
            if outcome in ("no_fly", "wrong_center"):
                failed_gaps.add(row["gap_id"])
            counts[f"released_{outcome}"] += 1
        outcomes.append(dict(row, manual_status=status, manual_x=label.get("x"),
                             manual_y=label.get("y"), error_px=error, outcome=outcome))
    n, failures = len(released_gaps), len(failed_gaps)
    pending = counts["unclear"] + counts["unlabeled"]
    random_sample = summary.get("random_sample", True)
    bound = -math.expm1(math.log(.05)/n) if random_sample and n and not failures and not pending else None
    passed = (n >= summary["target"] and bound is not None and bound < .01
              and not summary["technical_failures"].get(batch, 0))
    out = create_run(args.output)
    csv_write(out / f"{batch}-reviewed.csv", outcomes,
              (*PREDICTION_FIELDS, "manual_status", "manual_x", "manual_y", "error_px", "outcome"))
    json_write(out / "assessment.json", dict(
        labels=identity(args.labels, content_hash=True), predictions=summary["predictions"], batch=batch,
        counts=counts, released_gaps=n, failed_gaps=failures, pending_frames=pending,
        random_sample=random_sample,
        median_error_px=float(np.median(errors)) if errors else None,
        p95_error_px=float(np.percentile(errors, 95)) if errors else None,
        one_sided_95_upper_if_zero_failures=bound, meets_random_sample_standard=passed,
        visible_recovery=counts["released_correct"]/counts["visible"] if counts["visible"] else None,
        wrong_release_fraction=(counts["released_wrong_center"] + counts["released_no_fly"]) /
        (counts["released"] - counts["released_unclear"] - counts["released_unlabeled"])
        if counts["released"] > counts["released_unclear"] + counts["released_unlabeled"] else None,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    planning = commands.add_parser("plan", help="Freeze a random draw before inference")
    planning.add_argument("inventory", type=Path)
    planning.add_argument("--checkpoint", required=True, type=Path)
    planning.add_argument("--exclude-labels", type=Path, action="append", default=[])
    planning.add_argument("--exclude-cases", type=Path, action="append", default=[],
                          help="Prior cases.csv whose recordings are excluded for the validation batch")
    planning.add_argument("--target-selection", type=Path, action="append", default=[])
    planning.add_argument("--validation-batch", choices=("primary", "comparison"), default="primary",
                          help="Validate 1–5 frame gaps or draw a standalone validation of 6–15 frame gaps")
    planning.add_argument("--seed", type=int, default=20261204)
    planning.add_argument("--target", type=int, default=300)
    planning.add_argument("--comparison-cases", type=int, default=30)
    planning.set_defaults(action=plan)
    scoring = commands.add_parser("score", help="Score planned draws and make blind annotation lists")
    scoring.add_argument("plan", type=Path)
    scoring.add_argument("--threads", type=int, default=4)
    scoring.set_defaults(action=score)
    assessment = commands.add_parser("assess", help="Join blind labels and evaluate the validation sample")
    assessment.add_argument("run", type=Path)
    assessment.add_argument("--labels", required=True, type=Path)
    assessment.set_defaults(action=assess)
    for command in (planning, scoring, assessment):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    for name in ("target", "comparison_cases", "threads"):
        if getattr(args, name, 1) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    try:
        args.action(args)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
