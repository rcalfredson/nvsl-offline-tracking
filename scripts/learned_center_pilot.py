"""Train and review a center backup for missing saved offline positions."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import math
from pathlib import Path
import re

import cv2
import numpy as np

from annotate_benchmark import STATUSES, load_labels, read_selection
from nvsl_offline.pipeline import assert_sources, create_run, csv_write, producer
from nvsl_offline.recording import identity, json_write
from nvsl_offline.replay import Comparison, FrameReader

SPLITS = ("train", "validation", "evaluation")
MODEL_VERSION = 1
SIGMA_PX = 3.0


def acquisition_day(video):
    match = re.search(r"__(\d{4}-\d{2}-\d{2})__", Path(video).name)
    return match[1] if match else str(video)


def target_key(row):
    return str(Path(row["video"]).resolve()), int(row["fly"]), int(row["frame"])


def source_center(recording, fly, frame):
    x, y = (float(recording.arrays[axis][fly, frame]) for axis in ("x", "y"))
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def validate_label(label, roi):
    status = label.get("status", "")
    x, y = label.get("x", ""), label.get("y", "")
    if status == "visible":
        left, top, right, bottom = roi
        x, y = float(x), float(y)
        if left <= x < right and top <= y < bottom:
            return x, y
        raise ValueError(f"Manual center outside chamber crop: {target_key(label)}")
    if status not in ("", *STATUSES) or x or y:
        raise ValueError(f"Invalid annotation: {target_key(label)}")
    return None


@dataclass
class Target:
    row: dict
    roi: tuple
    original: tuple | None
    offline: tuple | None
    offline_reason: str
    nframes: int
    truth: tuple | None = None
    pixels: np.ndarray | None = None
    candidate: tuple | None = None
    score: float | None = None

    @property
    def status(self):
        return self.row.get("status", "")

    @property
    def split(self):
        return self.row.get("split", "")


def read_targets(selection, labels=None):
    fields, rows = read_selection(selection)
    targets = [None] * len(rows)
    sources = []
    seen = set()
    # Load and validate each saved companion once.
    order = sorted(enumerate(rows), key=lambda item: item[1]["companion"])
    for companion, group in groupby(order, key=lambda item: item[1]["companion"]):
        comp = Comparison.load(companion)
        sources.append(dict(**comp.original.sources(),
                            offline=identity(Path(companion), content_hash=True)))
        for index, row in group:
            row["video"] = str(comp.original.video)
            key = target_key(row)
            _, fly, frame = key
            if key in seen or frame >= comp.nframes:
                raise ValueError(f"Duplicate or out-of-range target: {key}")
            seen.add(key)
            roi = comp.crop(fly)
            reason = (comp.reason_names.get(int(comp.reasons[fly, frame]), "")
                      if comp.reasons is not None else "")
            targets[index] = Target(row, roi,
                                    source_center(comp.original, fly, frame),
                                    source_center(comp.variant, fly, frame), reason, comp.nframes)
    if labels is not None:
        if not labels.is_file():
            raise ValueError(f"Missing labels CSV: {labels}")
        load_labels(labels, fields, rows)
        sessions = {}
        for target in targets:
            session = acquisition_day(target.row["video"])
            if target.split not in SPLITS or sessions.setdefault(session, target.split) != target.split:
                raise ValueError(f"{session}: assign every target to one of {', '.join(SPLITS)}")
            target.truth = validate_label(target.row, target.roi)
    return targets, sources


def pixel_crops(targets, context_step=0):
    offsets = (-context_step, 0, context_step) if context_step else (0,)
    order = sorted(targets, key=lambda t: (t.row["video"], int(t.row["frame"])))
    for video, group in groupby(order, key=lambda t: t.row["video"]):
        reader = FrameReader(video)
        try:
            for target in group:
                frame = int(target.row["frame"])
                left, top, right, bottom = target.roi
                crops = []
                for offset in offsets:
                    index = min(max(frame + offset, 0), target.nframes - 1)
                    image = reader.read(index)
                    crops.append(cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY))
                yield target, np.stack(crops)
        finally:
            reader.close()


def init_torch(threads, seed):
    try:
        import torch
    except ImportError as exc:
        raise ValueError("Training and prediction need PyTorch. Install the optional [learned] extra.") from exc
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return torch


def build_model(torch, context_step=0):
    nn = torch.nn

    def block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.ReLU(),
        )

    class CenterUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.high = block(1, 8)
            self.low = block(8, 16)
            self.bridge = block(16, 24)
            self.decode_low = block(24 + 16, 16)
            self.decode_high = block(16 + 8, 8)
            self.center = nn.Conv2d(8, 1, 1)
            self.localizable = nn.Linear(2 * (24 + 8), 1)

        def forward(self, image):
            f = nn.functional
            high = self.high(image)
            low = self.low(f.max_pool2d(high, 2, ceil_mode=True))
            bridge = self.bridge(f.max_pool2d(low, 2, ceil_mode=True))
            up = f.interpolate(bridge, size=low.shape[-2:], mode="nearest")
            up = self.decode_low(torch.cat((up, low), dim=1))
            up = f.interpolate(up, size=high.shape[-2:], mode="nearest")
            decoded = self.decode_high(torch.cat((up, high), dim=1))
            # The score combines whole-chamber context with local features.
            pooled = torch.cat([feature for layer in (bridge, decoded)
                                for feature in (layer.mean((-2, -1)), layer.amax((-2, -1)))], dim=1)
            return self.center(decoded)[0, 0], self.localizable(pooled).squeeze()

    model = CenterUNet()
    if context_step:
        # Start each experiment with the same target-frame predictor.
        target_conv = model.high[0]
        context_conv = nn.Conv2d(3, 8, 3, padding=1)
        with torch.no_grad():
            context_conv.weight.zero_()
            context_conv.weight[:, 1:2].copy_(target_conv.weight)
            context_conv.bias.copy_(target_conv.bias)
        model.high[0] = context_conv
    return model


def image_tensor(torch, target):
    return torch.from_numpy(target.pixels)[None].float().div_(255)


def heatmap_target(torch, target):
    left, top, _, _ = target.roi
    x, y = target.truth
    height, width = target.pixels.shape[-2:]
    dx = torch.arange(width, dtype=torch.float32) - (x - left)
    dy = torch.arange(height, dtype=torch.float32) - (y - top)
    heatmap = torch.exp(-(dy[:, None].square() + dx.square()) / (2 * SIGMA_PX**2))
    return heatmap.flatten() / heatmap.sum()


def fit(torch, model, targets, epochs, seed):
    # Equal total classification weight for each class despite sparse negatives.
    counts = Counter(target.truth is not None for target in targets)
    weights = {label: len(targets) / (2 * count) for label, count in counts.items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(epochs):
        total = 0.
        for index in rng.permutation(len(targets)):
            target = targets[index]
            heat, score = model(image_tensor(torch, target))
            visible = target.truth is not None
            loss = weights[visible] * torch.nn.functional.binary_cross_entropy_with_logits(
                score, torch.tensor(float(visible)))
            if visible:
                log_heat = heat.flatten().log_softmax(0)
                loss = loss - (heatmap_target(torch, target) * log_heat).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append(total / len(targets))
        print(f"epoch {epoch + 1}/{epochs} loss {history[-1]:.4f}", flush=True)
    return history


def infer(torch, model, targets, context_step=0):
    model.eval()
    pending = [target for target in targets if target.offline is None and target.score is None]
    with torch.inference_mode():
        for target, pixels in pixel_crops(pending, context_step):
            target.pixels = pixels
            heat, score = model(image_tensor(torch, target))
            y, x = divmod(int(heat.argmax()), heat.shape[1])
            left, top, _, _ = target.roi
            target.candidate = (left + x, top + y)
            target.score = float(score.sigmoid())
            if not math.isfinite(target.score) or not bool(heat.isfinite().all()):
                raise ValueError(f"Nonfinite prediction at {target_key(target.row)}")
            target.pixels = None


def center_error(center, truth):
    return math.dist(center, truth) if center is not None and truth is not None else None


def choose_threshold(validation, radius):
    eligible = [target for target in validation if target.offline is None and target.status]
    positive = [target for target in eligible if target.status == "visible"]
    negative = [target for target in eligible if target.status in ("no_fly", "unclear")]
    counts = dict(Counter(target.status for target in eligible))
    if not positive or not negative:
        return None, dict(status="insufficient_eligible_labels", eligible_labels=counts)
    good_scores = [target.score for target in positive
                   if center_error(target.candidate, target.truth) <= radius]
    best_negative = max(target.score for target in negative)
    passing = [score for score in good_scores if score > best_negative]
    # The lowest passing true positive retains the most correct recoveries.
    # It is also the highest cutoff that retains all of those recoveries.
    threshold = min(passing) if passing else None
    return threshold, dict(status="calibrated" if passing else "abstain_all",
                           eligible_labels=counts, correct_recoveries=len(passing),
                           max_false_accepts=0)


def learned_center(target, threshold):
    if (target.offline is None and target.score is not None
            and threshold is not None and target.score >= threshold):
        return target.candidate
    return None


def centers(target, threshold):
    backup = learned_center(target, threshold)
    return dict(original=target.original, offline=target.offline, backup=backup,
                offline_with_backup=target.offline or backup)


def review_rows(targets, threshold):
    for target in targets:
        backup = learned_center(target, threshold)
        decision = "offline_present" if target.offline is not None else (
            "accepted" if backup is not None else "abstained")
        row = dict(video=target.row["video"], fly=target.row["fly"], frame=target.row["frame"],
                   companion=target.row["companion"], split=target.split,
                   category=target.row.get("category", ""), status=target.status,
                   label_x=target.row.get("x", ""), label_y=target.row.get("y", ""),
                   offline_reason=target.offline_reason, decision=decision, localizable_score=target.score,
                   candidate_x=target.candidate[0] if target.candidate else None,
                   candidate_y=target.candidate[1] if target.candidate else None,
                   candidate_error_px=center_error(target.candidate, target.truth))
        for source, center in centers(target, threshold).items():
            row.update({f"{source}_x": center[0] if center else None,
                        f"{source}_y": center[1] if center else None,
                        f"{source}_error_px": center_error(center, target.truth)})
        yield row


def summarize(targets, threshold, radius):
    labels = [target for target in targets if target.status]
    counts = dict(pending=len(targets) - len(labels),
                  **{status: sum(target.status == status for target in labels) for status in STATUSES})
    metrics = {}
    for subset, group in (("all", labels), ("offline_missing", [t for t in labels if t.offline is None])):
        results = {}
        for source in ("original", "offline", "backup", "offline_with_backup"):
            # The backup is evaluated exclusively on the frames where it runs.
            if source == "backup" and subset == "all":
                continue
            visible = [t for t in group if t.status == "visible"]
            errors = [center_error(centers(t, threshold)[source], t.truth) for t in visible]
            finite = [error for error in errors if error is not None]
            results[source] = dict(
                visible=len(visible), visible_with_center=len(finite),
                visible_within_radius=sum(error <= radius for error in finite),
                median_error_px=float(np.median(finite)) if finite else None,
                p90_error_px=float(np.percentile(finite, 90)) if finite else None,
            )
            for status in ("no_fly", "unclear"):
                negatives = [t for t in group if t.status == status]
                results[source].update({status: len(negatives),
                                        f"{status}_with_center": sum(centers(t, threshold)[source] is not None
                                                                     for t in negatives)})
        metrics[subset] = results
    return dict(labels=counts, **metrics)


def write_review(out, targets, threshold):
    rows = list(review_rows(targets, threshold))
    csv_write(out / "review.csv", rows, list(rows[0]))


def train(args, torch):
    selection, labels = args.selection.resolve(), args.labels.resolve()
    inputs = {name: identity(path, content_hash=True) for name, path in
              (("selection", selection), ("labels", labels), ("script", Path(__file__)))}
    targets, sources = read_targets(selection, labels)
    groups = {split: [t for t in targets if t.split == split] for split in SPLITS}
    training = [t for t in groups["train"] if t.status]
    if {t.truth is not None for t in training} != {False, True}:
        raise ValueError("Training needs visible centers and at least one no_fly or unclear manual label")
    out = create_run(args.output)
    for target, pixels in pixel_crops(training, args.context_step):
        target.pixels = pixels
    model = build_model(torch, args.context_step)
    history = fit(torch, model, training, args.epochs, args.seed)
    validation = [t for t in groups["validation"] if t.status]
    infer(torch, model, validation, args.context_step)
    threshold, calibration = choose_threshold(validation, args.radius_px)
    infer(torch, model, targets, args.context_step)
    assert_sources(inputs)
    torch.save(dict(version=MODEL_VERSION, state=model.state_dict(), threshold=threshold,
                    context_step=args.context_step),
               out / "checkpoint.pt")
    write_review(out, targets, threshold)
    summary = dict(
        producer=producer(), torch_version=str(torch.__version__), model_version=MODEL_VERSION,
        **inputs,
        sources=sources, seed=args.seed, threads=args.threads, epochs=args.epochs, loss=history,
        context_step=args.context_step, sigma_px=SIGMA_PX, radius_px=args.radius_px,
        threshold=threshold, calibration=calibration,
        metrics={split: summarize(group, threshold, args.radius_px) for split, group in groups.items()},
    )
    json_write(out / "summary.json", summary)
    print(f"Validation threshold {threshold} ({calibration['status']}). Results in {out}")


def predict(args, torch):
    targets, sources = read_targets(args.selection.resolve())
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["version"] != MODEL_VERSION:
        raise ValueError("Checkpoint version does not match this pilot")
    context_step = state.get("context_step", 0)
    model = build_model(torch, context_step)
    model.load_state_dict(state["state"])
    infer(torch, model, targets, context_step)
    out = create_run(args.output)
    write_review(out, targets, state["threshold"])
    json_write(out / "summary.json", dict(checkpoint=identity(args.checkpoint, content_hash=True),
                                          selection=identity(args.selection, content_hash=True),
                                          sources=sources, context_step=context_step,
                                          threshold=state["threshold"]))
    print(f"Results in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Fit, calibrate and review using manual labels")
    train_parser.add_argument("--labels", required=True, type=Path)
    train_parser.add_argument("--epochs", type=int, default=12)
    train_parser.add_argument("--radius-px", type=float, default=10.)
    train_parser.add_argument("--context-step", type=int, default=0,
                              help="Use frames this many saved indices before and after the target; 0 uses the target alone")
    predict_parser = commands.add_parser("predict", help="Apply a saved model to a selection CSV")
    predict_parser.add_argument("--checkpoint", required=True, type=Path)
    for command in (train_parser, predict_parser):
        command.add_argument("selection", type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.threads < 1 or (args.command == "train" and
                            (args.epochs < 1 or not math.isfinite(args.radius_px) or args.radius_px <= 0)):
        parser.error("Threads, epochs and localization radius must be positive and finite")
    if args.command == "train" and args.context_step < 0:
        parser.error("Context step must be nonnegative")
    try:
        torch = init_torch(args.threads, args.seed)
        (train if args.command == "train" else predict)(args, torch)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
