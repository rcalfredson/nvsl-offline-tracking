"""Run a frozen learned center backup on all missing positions in a saved recording."""

import argparse
import csv
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from learned_center_pilot import (
    CachedFrameReader, MODEL_VERSION, Target, audited_background, build_model,
    gap_anchors, init_torch, learned_center, measurement_frames, pixel_crops, score_crop,
)
from nvsl_offline.pipeline import assert_sources, create_run
from nvsl_offline.recording import identity, json_write
from nvsl_offline.replay import Comparison


FIELDS = (
    "video", "fly", "frame", "decision", "offline_reason", "localizable_score",
    "candidate_x", "candidate_y", "backup_x", "backup_y",
    "previous_context_frames", "next_context_frames",
)
UNAVAILABLE = ("excluded", "undecodable_frame")


def gap_positions(comparison, slots, start, stop):
    missing = np.zeros(comparison.original.shape[:1] + (stop - start,), dtype=bool)
    x = comparison.variant.arrays["x"][slots, start:stop]
    y = comparison.variant.arrays["y"][slots, start:stop]
    missing[slots] = ~(np.isfinite(x) & np.isfinite(y))
    unavailable = np.zeros_like(missing)
    if comparison.reasons is not None:
        codes = [code for code, name in comparison.reason_names.items() if name in UNAVAILABLE]
        unavailable = np.isin(comparison.reasons[:, start:stop], codes) & missing
    return missing & ~unavailable, unavailable


def gap_targets(comparison, companion, positions, start, offsets, background):
    measurements = measurement_frames(comparison) if offsets else None
    video = str(comparison.original.video)
    crops = [comparison.crop(slot) for slot in range(comparison.original.shape[0])]
    # Transpose so targets from multiple slots are in saved-frame order.
    for relative_frame, slot in zip(*np.nonzero(positions.T), strict=True):
        frame, slot = int(relative_frame) + start, int(slot)
        reason = (comparison.reason_names.get(int(comparison.reasons[slot, frame]), "")
                  if comparison.reasons is not None else "")
        yield Target(
            row=dict(video=video, companion=str(companion), fly=slot, frame=frame),
            roi=crops[slot], original=None, offline=None, offline_reason=reason,
            nframes=comparison.nframes, residual_background=background,
            anchors=gap_anchors(measurements[slot], frame, offsets) if offsets else ((), ()),
            fps=comparison.fps,
        )


def review_row(target, decision, backup):
    before, after = target.anchors
    return dict(
        **{key: target.row[key] for key in ("video", "fly", "frame")},
        decision=decision, offline_reason=target.offline_reason,
        localizable_score=target.score,
        candidate_x=target.candidate[0] if target.candidate else None,
        candidate_y=target.candidate[1] if target.candidate else None,
        backup_x=backup[0] if backup is not None else None,
        backup_y=backup[1] if backup is not None else None,
        previous_context_frames=" ".join(str(f) for f in before if f is not None),
        next_context_frames=" ".join(str(f) for f in after if f is not None),
    )


def run(args, torch):
    started = monotonic()
    companion = args.companion.resolve(strict=True)
    comparison = Comparison.load(companion)
    if comparison.calibration is None:
        raise ValueError("A saved chamber calibration is required")
    slots = args.fly if args.fly is not None else list(range(comparison.original.shape[0]))
    stop = comparison.nframes if args.stop is None else args.stop
    if not 0 <= args.start < stop <= comparison.nframes or any(
        slot >= comparison.original.shape[0] for slot in slots
    ):
        raise ValueError("Frame range or physical slot is outside the recording")

    sources = dict(
        **comparison.original.sources(),
        offline=identity(companion, content_hash=True),
        checkpoint=identity(args.checkpoint, content_hash=True),
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["version"] != MODEL_VERSION:
        raise ValueError("Checkpoint version does not match this pilot")
    threshold = args.cutoff if args.cutoff is not None else state["threshold"]
    offsets = tuple(state.get("anchor_offsets", (0,) if state.get("gap_context") else ()))
    options = dict(context_step=state.get("context_step", 0),
                   context_seconds=tuple(state.get("context_seconds", ())),
                   anchor_offsets=offsets,
                   background_residual=state.get("background_residual", False))
    clip_residual = state.get("clip_residual", True)
    model = build_model(torch, **options)
    model.load_state_dict(state["state"])
    model.eval()
    background = None
    if options["background_residual"]:
        background, background_source = audited_background(comparison)
        sources["background"] = identity(Path(background_source["path"]), content_hash=True)
        if sources["background"]["sha256"] != background_source["sha256"]:
            raise ValueError("Background changed after loading the audit")

    eligible, unavailable = gap_positions(comparison, slots, args.start, stop)
    counts = {
        slot: dict(total_frames=stop - args.start,
                   offline_present=stop - args.start - int(eligible[slot].sum() + unavailable[slot].sum()),
                   offline_missing=int(eligible[slot].sum() + unavailable[slot].sum()),
                   accepted=0, abstained=0, **{reason: 0 for reason in UNAVAILABLE})
        for slot in slots
    }
    total = int(eligible.sum())
    out = create_run(args.output)
    partial = out / "review.csv.partial"
    print(f"{comparison.original.video.name} | saved frames [{args.start}, {stop}) | "
          f"slots {', '.join(map(str, slots))} | {total:,} missing positions to score", flush=True)

    with partial.open("x", newline="") as stream, torch.inference_mode():
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for target in gap_targets(comparison, companion, unavailable, args.start, (), None):
            decision = target.offline_reason
            writer.writerow(review_row(target, decision, None))
            counts[target.row["fly"]][decision] += 1

        targets = gap_targets(comparison, companion, eligible, args.start, offsets, background)
        scored = pixel_crops(targets, **options, clip_residual=clip_residual,
                             reader_factory=CachedFrameReader, frame_ordered=True)
        scoring_started = monotonic()
        for i, (target, pixels) in enumerate(scored, 1):
            score_crop(torch, model, target, pixels)
            backup = learned_center(target, threshold)
            decision = "accepted" if backup is not None else "abstained"
            writer.writerow(review_row(target, decision, backup))
            counts[target.row["fly"]][decision] += 1
            if i % args.report_every == 0 or i == total:
                stream.flush()
                elapsed = monotonic() - scoring_started
                left_minutes = elapsed * (total - i) / i / 60
                accepted = sum(v["accepted"] for v in counts.values())
                print(f"Scored {i:,}/{total:,} | saved frame {target.row['frame']} | "
                      f"{accepted:,} accepted | about {left_minutes:.1f} min left", flush=True)

    assert_sources(sources)
    for values in counts.values():
        values["remaining_missing"] = values["offline_missing"] - values["accepted"]
    json_write(out / "summary.json", dict(
        sources=sources, cutoff=threshold, **options, clip_residual=clip_residual,
        frame_start=args.start, frame_stop_exclusive=stop, seconds=monotonic() - started,
        slots=counts,
    ))
    partial.rename(out / "review.csv")
    for slot, values in counts.items():
        print(f"Slot {slot} | {values['accepted']:,}/{values['offline_missing']:,} "
              f"missing positions proposed for review", flush=True)
    print(f"Results in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("companion", type=Path, help="Saved classical offline companion (.trx)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, help="Override the cutoff saved in the checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--fly", type=int, choices=range(4), action="append",
                        help="Physical slot to score. Repeat to choose multiple slots. Default is all slots.")
    parser.add_argument("--start", type=int, default=0, help="First saved frame, inclusive")
    parser.add_argument("--stop", type=int, help="Last saved frame, exclusive. Default is end of recording.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--report-every", type=int, default=1000)
    args = parser.parse_args()
    if args.cutoff is not None and not 0 <= args.cutoff <= 1:
        parser.error("--cutoff must be in [0, 1]")
    if args.threads < 1 or args.report_every < 1:
        parser.error("--threads and --report-every must be positive")
    if args.fly is not None:
        args.fly = sorted(set(args.fly))
    try:
        run(args, init_torch(args.threads, seed=7))
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
