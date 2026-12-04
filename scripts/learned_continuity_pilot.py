"""Review frozen detector peaks and offline anchors around labeled frames."""

import argparse
from dataclasses import replace
from functools import lru_cache
from math import dist
from pathlib import Path

from learned_center_pilot import (
    CachedFrameReader,
    MODEL_VERSION,
    build_model,
    gap_anchors,
    init_torch,
    measurement_frames,
    pixel_crops,
    read_targets,
    source_center,
    target_key,
)
from learned_mask_pilot import candidate_inputs
from nvsl_offline.pipeline import create_run, csv_write
from nvsl_offline.recording import identity, json_write
from nvsl_offline.replay import Comparison

WINDOW_OFFSETS = (-4, -2, -1, 0, 1, 2, 4)


def review_windows(torch, detector, targets, options, clip_residual):
    @lru_cache(maxsize=2)
    def load_measurements(companion):
        comparison = Comparison.load(companion)
        return comparison, measurement_frames(comparison)

    plans = []
    requested = {}
    for target in targets:
        video, slot, frame = target_key(target.row)
        companion = target.row["companion"]
        comparison, measurements = load_measurements(companion)
        measured = measurements[slot]
        frames, before, after = plan_window(comparison, slot, frame, measured)
        plans.append((target, frames, before, after))

        for index in frames.values():
            key = (companion, video, slot, index)
            if index is None or key in requested:
                continue
            # Recompute the frozen detector's image anchors at each neighbor.
            anchors = ((), ())
            if options["anchor_offsets"]:
                anchors = gap_anchors(measured, index, options["anchor_offsets"])
            row = dict(video=video, companion=companion, fly=slot, frame=index)
            requested[key] = replace(
                target,
                row=row,
                anchors=anchors,
                original=None,
                offline=None,
                offline_reason="",
                truth=None,
            )
    detector.eval()
    peaks = {}
    print(
        f"Decoding {len(requested)} unique slot frames for {len(plans)} windows",
        flush=True,
    )
    for target, pixels in pixel_crops(
        requested.values(),
        **options,
        clip_residual=clip_residual,
        reader_factory=CachedFrameReader,
    ):
        local_centers, _ = candidate_inputs(torch, detector, pixels)
        left, top, _, _ = target.roi
        key = (target.row["companion"], *target_key(target.row))
        peaks[key] = [
            (x + left, y + top) for x, y in local_centers
        ]

    rows = []
    for target, frames, before, after in plans:
        video, slot, frame = target_key(target.row)
        manual_x, manual_y = target.truth or (None, None)

        def add_row(role, offset, index, center=None, rank=None):
            x, y = center if center is not None else (None, None)
            error = (
                dist(center, target.truth)
                if role == "target" and center and target.truth
                else None
            )
            rows.append(
                dict(
                    video=video,
                    fly=slot,
                    target_frame=frame,
                    split=target.split,
                    status=target.status,
                    manual_x=manual_x,
                    manual_y=manual_y,
                    role=role,
                    offset_frames=offset,
                    elapsed_seconds=offset / target.fps if index is not None else None,
                    observation_frame=index,
                    available=index is not None,
                    peak_rank=rank,
                    x=x,
                    y=y,
                    target_error_px=error,
                )
            )

        for offset, index in frames.items():
            role = "target" if offset == 0 else "neighbor"
            if index is None:
                add_row(role, offset, None)
                continue
            for rank, center in enumerate(
                peaks[target.row["companion"], video, slot, index], 1
            ):
                add_row(role, offset, index, center, rank)

        for role, anchor in (("anchor_before", before), ("anchor_after", after)):
            if anchor is None:
                add_row(role, None, None)
            else:
                index, center = anchor
                add_row(role, index - frame, index, center)

    return rows


def plan_window(comparison, slot, frame, measured):
    """Pick nearby frames and the closest offline measurement on either side."""
    frames = {
        step: (frame + step if 0 <= frame + step < comparison.nframes else None)
        for step in WINDOW_OFFSETS
    }

    (before,), (after,) = gap_anchors(measured, frame, (0,))

    def anchor(index):
        if index is None:
            return None
        return index, source_center(comparison.variant, slot, index)

    return frames, anchor(before), anchor(after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--batch",
        nargs=2,
        action="append",
        required=True,
        metavar=("SELECTION", "LABELS"),
    )
    parser.add_argument(
        "--case",
        nargs=3,
        action="append",
        required=True,
        metavar=("VIDEO", "SLOT", "FRAME"),
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    wanted = {(video, int(slot), int(frame)) for video, slot, frame in args.case}
    torch = init_torch(2, 7)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["version"] != MODEL_VERSION:
        parser.error("Frozen detector checkpoint version does not match")
    options = dict(
        context_step=state.get("context_step", 0),
        context_seconds=tuple(state.get("context_seconds", ())),
        anchor_offsets=tuple(
            state.get("anchor_offsets", (0,) if state.get("gap_context") else ())
        ),
        background_residual=state.get("background_residual", False),
    )
    detector = build_model(torch, **options)
    detector.load_state_dict(state["state"])

    matching = {}
    for selection, labels in args.batch:
        targets, _ = read_targets(
            Path(selection),
            Path(labels),
            anchor_offsets=options["anchor_offsets"],
            background_residual=options["background_residual"],
        )
        for target in targets:
            video, slot, frame = target_key(target.row)
            key = (Path(video).name, slot, frame)
            if key in wanted and target.status:
                if key in matching:
                    parser.error(f"Case occurs in more than one batch: {key}")
                matching[key] = target
    if wanted - matching.keys():
        parser.error(f"Cases missing manual labels: {sorted(wanted - matching.keys())}")

    out = create_run(args.output)
    rows = review_windows(
        torch,
        detector,
        matching.values(),
        options,
        state.get("clip_residual", True),
    )
    csv_write(out / "window-review.csv", rows, list(rows[0]))
    json_write(
        out / "summary.json",
        dict(
            detector=identity(args.checkpoint, content_hash=True),
            cases=sorted(wanted),
            windows=len(wanted),
            rows=len(rows),
        ),
    )
    print(f"Saved {out / 'window-review.csv'}")


if __name__ == "__main__":
    main()
