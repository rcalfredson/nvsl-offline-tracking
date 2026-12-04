"""Review candidate windows and train or evaluate a learned continuity scorer."""

import argparse
from dataclasses import replace
from functools import lru_cache
from math import dist
from pathlib import Path

import numpy as np

from learned_center_pilot import (
    CachedFrameReader,
    MODEL_VERSION,
    acquisition_day,
    build_model,
    choose_threshold,
    gap_anchors,
    init_torch,
    measurement_frames,
    pixel_crops,
    read_targets,
    source_center,
    summarize,
    target_key,
    write_review,
)
from learned_mask_pilot import candidate_center_labels, candidate_inputs
from nvsl_offline.pipeline import create_run, csv_write
from nvsl_offline.recording import identity, json_write
from nvsl_offline.replay import Comparison

WINDOW_OFFSETS = (-4, -2, -1, 0, 1, 2, 4)


def assemble_windows(torch, detector, targets, options, clip_residual):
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
    candidates = {}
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
        local_centers, patches = candidate_inputs(torch, detector, pixels)
        left, top, _, _ = target.roi
        key = (target.row["companion"], *target_key(target.row))
        centers = [(x + left, y + top) for x, y in local_centers]
        candidates[key] = (centers, patches)
    return plans, candidates


def review_windows(torch, detector, targets, options, clip_residual):
    plans, candidates = assemble_windows(
        torch, detector, targets, options, clip_residual
    )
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
            centers, _ = candidates[target.row["companion"], video, slot, index]
            for rank, center in enumerate(centers, 1):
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


def make_window_example(torch, plan, candidates, *, radius_px=10.0):
    target, frames, before, after = plan
    video, slot, frame = target_key(target.row)
    prefix = (target.row["companion"], video, slot)
    centers, target_patches = candidates[(*prefix, frame)]
    target_xy = target_patches.new_tensor(centers)

    offsets = tuple(step for step in WINDOW_OFFSETS if step != 0)
    neighbors = [
        candidates[(*prefix, frames[step])] if frames[step] is not None else None
        for step in offsets
    ]
    counts = [len(item[0]) for item in neighbors if item is not None]
    width = max([len(centers), *counts])

    neighbor_xy = target_patches.new_zeros((len(offsets), width, 2))
    neighbor_patches = target_patches.new_zeros(
        (len(offsets), width, *target_patches.shape[1:])
    )
    neighbor_valid = neighbor_xy.new_zeros(neighbor_xy.shape[:2], dtype=torch.bool)

    for i, neighbor in enumerate(neighbors):
        if neighbor is None:
            continue
        neighbor_centers, patches = neighbor
        count = len(neighbor_centers)
        neighbor_xy[i, :count] = target_patches.new_tensor(neighbor_centers)
        neighbor_patches[i, :count] = patches
        neighbor_valid[i, :count] = True

    anchor_xy = target_patches.new_zeros((2, 2))
    anchor_seconds = target_patches.new_zeros(2)
    anchor_valid = anchor_xy.new_zeros(2, dtype=torch.bool)

    for i, anchor in enumerate((before, after)):
        if anchor is None:
            continue
        anchor_frame, center = anchor
        anchor_xy[i] = target_patches.new_tensor(center)
        anchor_seconds[i] = (anchor_frame - frame) / target.fps
        anchor_valid[i] = True

    neighbor_delta = neighbor_xy[None] - target_xy[:, None, None, :]
    anchor_delta = anchor_xy[None] - target_xy[:, None, :]

    return dict(
        target=target,
        centers=centers,
        target_patches=target_patches,
        labels=candidate_center_labels(target, centers, target_patches, radius_px),
        neighbor_patches=neighbor_patches,
        neighbor_delta=neighbor_delta.masked_fill(~neighbor_valid[None, :, :, None], 0),
        neighbor_seconds=target_patches.new_tensor(offsets) / target.fps,
        neighbor_valid=neighbor_valid,
        anchor_delta=anchor_delta.masked_fill(~anchor_valid[None, :, None], 0),
        anchor_seconds=anchor_seconds,
        anchor_valid=anchor_valid,
    )


def build_continuity_head(torch):
    nn = torch.nn
    features = 16
    neighbors = len(WINDOW_OFFSETS) - 1

    class ContinuityHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = nn.Sequential(
                nn.AdaptiveAvgPool2d((3, 3)),
                nn.Flatten(),
                nn.Linear(8 * 3 * 3, features),
                nn.ReLU(),
            )
            self.match = nn.Sequential(
                nn.Linear(2 * features + 3, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
            )
            self.score = nn.Sequential(
                nn.Linear(features + 2 * neighbors + 2 * 4, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
            )

        def forward(self, example):
            target = self.encode(example["target_patches"])
            patches = example["neighbor_patches"]
            frames, width = patches.shape[:2]
            nearby = self.encode(patches.flatten(0, 1)).reshape(
                frames, width, features,
            )
            count = target.shape[0]
            neighbor_time = torch.asinh(example["neighbor_seconds"])

            pairs = torch.cat((
                target[:, None, None, :].expand(-1, frames, width, -1),
                nearby[None].expand(count, -1, -1, -1),
                torch.asinh(example["neighbor_delta"] / 32),
                neighbor_time[None, :, None, None].expand(count, -1, width, 1),
            ), dim=-1)

            valid = example["neighbor_valid"]
            matches = self.match(pairs).squeeze(-1)
            best = matches.masked_fill(~valid[None], -torch.inf).amax(dim=-1)
            present = valid.any(dim=-1)[None].expand(count, -1)
            best = best.masked_fill(~present, 0)

            anchor_time = torch.asinh(example["anchor_seconds"])[None, :, None]
            anchor_present = example["anchor_valid"][None, :, None]
            anchors = torch.cat((
                torch.asinh(example["anchor_delta"] / 32),
                anchor_time.expand(count, -1, -1),
                anchor_present.expand(count, -1, -1).to(target.dtype),
            ), dim=-1).flatten(1)

            return self.score(torch.cat((
                target, best, present.to(target.dtype), anchors,
            ), dim=-1)).squeeze(-1)

    return ContinuityHead()


def example_for_run(torch, plan, candidates, *, use_context):
    example = make_window_example(torch, plan, candidates)
    if not use_context:
        example["neighbor_valid"].zero_()
        example["anchor_delta"].zero_()
        example["anchor_seconds"].zero_()
        example["anchor_valid"].zero_()
    return example


def fit_continuity_head(torch, head, examples, *, epochs, seed):
    positives = sum(int(example["labels"].sum().item()) for example in examples)
    total = sum(example["labels"].numel() for example in examples)
    negatives = total - positives
    if not positives or not negatives:
        raise ValueError("Continuity training needs both positive and negative candidates")
    print(
        f"{len(examples)} training windows | {positives} positive candidates | "
        f"{negatives} negative candidates",
        flush=True,
    )
    weight = examples[0]["labels"].new_tensor(negatives / positives)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    rng = np.random.default_rng(seed)
    history = []

    head.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for index in rng.permutation(len(examples)):
            example = examples[index]
            optimizer.zero_grad()
            logits = head(example)
            loss = loss_fn(logits, example["labels"])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / len(examples)
        history.append(average_loss)
        print(f"epoch {epoch + 1}/{epochs} | center loss {average_loss:.4f}", flush=True)
    return history


def score_continuity_winners(torch, head, examples):
    head.eval()
    winners = []
    with torch.no_grad():
        for example in examples:
            logits = head(example)
            if not bool(logits.isfinite().all()):
                raise ValueError("Continuity head returned a nonfinite score")
            winner = int(logits.argmax())
            target = example["target"]
            target.candidate = example["centers"][winner]
            target.score = float(logits[winner].sigmoid())
            winners.append(target)
    return winners


def run_training(torch, detector, targets, options, clip_residual, args, inputs):
    eligible = []
    seen = set()
    splits_by_day = {}
    for target in targets:
        if target.offline is not None or not target.status:
            continue
        if target.split == "train" and target.status == "unclear":
            continue
        key = target_key(target.row)
        if key in seen:
            raise ValueError(f"Duplicate labeled frame across batches: {key}")
        seen.add(key)
        day = acquisition_day(target.row["video"])
        if splits_by_day.setdefault(day, target.split) != target.split:
            raise ValueError(f"Acquisition day occurs in multiple splits: {day}")
        eligible.append(target)

    out = create_run(args.output)
    plans, candidates = assemble_windows(torch, detector, eligible, options, clip_residual)
    by_split = {
        split: [plan for plan in plans if plan[0].split == split]
        for split in ("train", "validation", "evaluation")
    }
    use_context = not args.without_context

    def examples(split):
        for plan in by_split[split]:
            yield example_for_run(torch, plan, candidates, use_context=use_context)

    head = build_continuity_head(torch)
    history = fit_continuity_head(
        torch, head, list(examples("train")), epochs=args.epochs, seed=args.seed,
    )
    validation = score_continuity_winners(torch, head, examples("validation"))
    threshold, calibration = choose_threshold(validation, radius=10.0)
    evaluation = score_continuity_winners(torch, head, examples("evaluation"))

    frozen_detector = identity(args.checkpoint, content_hash=True)
    torch.save(dict(
        state=head.state_dict(), use_context=use_context, threshold=threshold,
        frozen_detector=frozen_detector, window_offsets=WINDOW_OFFSETS,
    ), out / "head.pt")
    if validation or evaluation:
        write_review(out, validation + evaluation, threshold)
    json_write(out / "summary.json", dict(
        frozen_detector=frozen_detector, inputs=inputs,
        use_context=use_context, window_offsets=WINDOW_OFFSETS,
        epochs=args.epochs, seed=args.seed, threads=args.threads, loss=history,
        threshold=threshold, calibration=calibration,
        validation=summarize(validation, threshold, 10.0)["offline_missing"]["backup"],
        evaluation=summarize(evaluation, threshold, 10.0)["offline_missing"]["backup"],
    ))
    print(f"Validation cutoff {threshold} | results in {out}", flush=True)


def review_saved_head(torch, detector, targets, options, clip_residual, args):
    saved = torch.load(args.head, map_location="cpu", weights_only=True)
    frozen_detector = identity(args.checkpoint, content_hash=True)
    if frozen_detector["sha256"] != saved["frozen_detector"]["sha256"]:
        raise ValueError("The head was trained with a different frozen detector")
    if tuple(saved["window_offsets"]) != WINDOW_OFFSETS:
        raise ValueError("The head was trained with different window offsets")

    head = build_continuity_head(torch)
    head.load_state_dict(saved["state"])
    plans, candidates = assemble_windows(torch, detector, targets, options, clip_residual)
    examples = (
        example_for_run(torch, plan, candidates, use_context=saved["use_context"])
        for plan in plans
    )
    winners = score_continuity_winners(torch, head, examples)
    threshold = saved["threshold"]
    out = create_run(args.output)
    write_review(out, winners, threshold)
    json_write(out / "summary.json", dict(
        head=identity(args.head, content_hash=True),
        frozen_detector=frozen_detector,
        use_context=saved["use_context"],
        threshold=threshold,
        metrics=summarize(winners, threshold, 10.0),
    ))
    print(f"Saved {out / 'review.csv'}", flush=True)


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
        metavar=("VIDEO", "SLOT", "FRAME"),
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train", action="store_true", help="Train on labeled benchmark splits")
    parser.add_argument("--head", type=Path, help="Score selected cases with a trained continuity head")
    parser.add_argument("--without-context", action="store_true",
                        help="Train the same head with neighbor and anchor inputs disabled")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("--epochs and --threads must be positive")
    if args.train == bool(args.case):
        parser.error("Choose --train or supply one or more --case arguments")
    if args.without_context and not args.train:
        parser.error("--without-context requires --train")
    if args.head is not None and args.train:
        parser.error("--head scores selected cases and cannot be combined with --train")

    wanted = {(video, int(slot), int(frame)) for video, slot, frame in (args.case or [])}
    torch = init_torch(args.threads, args.seed)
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
    training_targets = []
    inputs = []
    for selection, labels in args.batch:
        targets, sources = read_targets(
            Path(selection),
            Path(labels),
            anchor_offsets=options["anchor_offsets"],
            background_residual=options["background_residual"],
        )
        if args.train:
            training_targets.extend(targets)
            inputs.append(dict(
                selection=identity(Path(selection), content_hash=True),
                labels=identity(Path(labels), content_hash=True),
                sources=sources,
            ))
            continue
        for target in targets:
            video, slot, frame = target_key(target.row)
            key = (Path(video).name, slot, frame)
            if key in wanted and target.status:
                if key in matching:
                    parser.error(f"Case occurs in more than one batch: {key}")
                matching[key] = target
    clip_residual = state.get("clip_residual", True)
    if args.train:
        run_training(
            torch, detector, training_targets, options, clip_residual, args, inputs,
        )
        return
    if wanted - matching.keys():
        parser.error(f"Cases missing manual labels: {sorted(wanted - matching.keys())}")
    if args.head is not None:
        review_saved_head(torch, detector, matching.values(), options, clip_residual, args)
        return

    out = create_run(args.output)
    rows = review_windows(
        torch,
        detector,
        matching.values(),
        options,
        clip_residual,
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
