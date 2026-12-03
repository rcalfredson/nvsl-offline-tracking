import argparse
import math
from pathlib import Path

import numpy as np

from learned_center_pilot import (
    MODEL_VERSION,
    build_model,
    choose_threshold,
    image_tensor,
    init_torch,
    pixel_crops,
    read_targets,
    summarize,
    write_review,
)
from nvsl_offline.pipeline import create_run
from nvsl_offline.recording import identity, json_write


def build_candidate_head(torch, *, use_mask=True):
    nn = torch.nn

    class CandidateHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.mask = nn.Sequential(
                nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 1, 1)
            )
            self.score = nn.Sequential(
                nn.Conv2d(9, 8, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(8 * 4 * 4, 1),
            )

        def forward(self, patches):
            if use_mask:
                mask_logits = self.mask(patches)
                mask_probabilities = mask_logits.sigmoid()
            else:
                mask_logits = None
                mask_probabilities = torch.zeros_like(patches[:, :1])

            score_input = torch.cat((patches, mask_probabilities), dim=1)
            center_logits = self.score(score_input).squeeze(1)
            return mask_logits, center_logits

    return CandidateHead()


def candidate_patches(torch, decoded, centers, radius=16):
    """Extract a feature patch around each crop-local (x, y) center."""
    width = 2 * radius + 1
    padded = torch.nn.functional.pad(decoded, (radius,) * 4)
    return torch.stack([padded[0, :, y : y + width, x : x + width] for x, y in centers])


def separated_peaks(heat, limit=4, min_separation=20):
    """Return crop-local (x, y) peaks in descending heatmap order."""
    if not np.isfinite(heat).all():
        raise ValueError("The detector returned a nonfinite heatmap")

    remaining = heat.copy()
    yy, xx = np.ogrid[: heat.shape[0], : heat.shape[1]]
    centers = []

    for _ in range(limit):
        y, x = np.unravel_index(remaining.argmax(), remaining.shape)
        if not np.isfinite(remaining[y, x]):
            break
        centers.append((int(x), int(y)))
        nearby = (xx - x) ** 2 + (yy - y) ** 2 <= min_separation**2
        remaining[nearby] = -np.inf

    return centers


def candidate_inputs(torch, detector, pixels):
    """Get candidate centers and feature patches from a frozen detector."""
    with torch.no_grad():
        _, decoded = detector.forward_features(image_tensor(torch, pixels))
        heat = detector.center(decoded)[0, 0]

    centers = separated_peaks(heat.cpu().numpy())
    patches = candidate_patches(torch, decoded, centers)
    return centers, patches


def iter_center_examples(
    torch, detector, targets, *, radius_px=10.0, include_unclear=False, **context
):
    """Yield candidate features and center labels for annotated offline gaps."""
    statuses = (
        ("visible", "no_fly", "unclear") if include_unclear else ("visible", "no_fly")
    )
    eligible = [
        target
        for target in targets
        if target.offline is None and target.status in statuses
    ]
    detector.eval()

    for target, pixels in pixel_crops(eligible, **context):
        local_centers, patches = candidate_inputs(torch, detector, pixels)
        left, top, _, _ = target.roi
        centers = [(x + left, y + top) for x, y in local_centers]

        if target.status == "visible":
            center_targets = [
                float(math.dist(center, target.truth) <= radius_px)
                for center in centers
            ]
        elif target.status == "no_fly":
            center_targets = [0.0] * len(centers)
        else:
            center_targets = None

        labels = None if center_targets is None else patches.new_tensor(center_targets)

        yield target, centers, patches, labels


def fit_center_control(torch, head, examples, *, epochs, seed):
    positives = sum(int(labels.sum().item()) for _, _, _, labels in examples)
    total = sum(labels.numel() for _, _, _, labels in examples)
    negatives = total - positives
    print(
        f"{len(examples)} frames | {positives} positive candidates "
        f"| {negatives} negative candidates",
        flush=True,
    )
    if not positives or not negatives:
        raise ValueError(
            "Candidate training requires both positive and negative labels"
        )

    pos_weight = examples[0][3].new_tensor(negatives / positives)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    rng = np.random.default_rng(seed)
    history = []

    head.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for index in rng.permutation(len(examples)):
            _, _, patches, labels = examples[index]
            optimizer.zero_grad()
            _, center_logits = head(patches)
            loss = loss_fn(center_logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / len(examples)
        history.append(average_loss)
        print(
            f"epoch {epoch + 1}/{epochs} | center loss {average_loss:.4f}", flush=True
        )
    return history


def score_winners(torch, head, examples):
    head.eval()
    winners = []
    with torch.no_grad():
        for target, centers, patches, _ in examples:
            _, logits = head(patches)
            if not bool(logits.isfinite().all()):
                raise ValueError("Candidate head returned a nonfinite score")

            winner = int(logits.argmax())
            target.candidate = centers[winner]
            target.score = float(logits[winner].sigmoid())
            winners.append(target)
    return winners


def main():
    parser = argparse.ArgumentParser(
        description="Training the center-only candidate scorer"
    )
    parser.add_argument("selection", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Frozen center detector checkpoint",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("--epochs and --threads must be positive")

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
    context = dict(**options, clip_residual=state.get("clip_residual", True))
    detector = build_model(torch, **options)
    detector.load_state_dict(state["state"])

    targets, sources = read_targets(
        args.selection,
        args.labels,
        anchor_offsets=options["anchor_offsets"],
        background_residual=options["background_residual"],
    )
    out = create_run(args.output)
    groups = {
        split: [target for target in targets if target.split == split]
        for split in ("train", "validation", "evaluation")
    }

    print("Building training candidate patches", flush=True)
    training = list(iter_center_examples(torch, detector, groups["train"], **context))
    head = build_candidate_head(torch, use_mask=False)
    history = fit_center_control(
        torch, head, training, epochs=args.epochs, seed=args.seed
    )

    print("Scoring validation and held-out candidates", flush=True)
    validation = score_winners(
        torch,
        head,
        iter_center_examples(
            torch, detector, groups["validation"], include_unclear=True, **context
        ),
    )
    threshold, calibration = choose_threshold(validation, radius=10.0)
    evaluation = score_winners(
        torch,
        head,
        iter_center_examples(
            torch, detector, groups["evaluation"], include_unclear=True, **context
        ),
    )

    frozen_detector = identity(args.checkpoint, content_hash=True)
    torch.save(
        dict(
            state=head.state_dict(),
            use_mask=False,
            threshold=threshold,
            frozen_detector=frozen_detector,
        ),
        out / "head.pt",
    )
    write_review(out, validation + evaluation, threshold)
    json_write(
        out / "summary.json",
        dict(
            frozen_detector=frozen_detector,
            selection=identity(args.selection, content_hash=True),
            labels=identity(args.labels, content_hash=True),
            sources=sources,
            seed=args.seed,
            epochs=args.epochs,
            loss=history,
            threshold=threshold,
            calibration=calibration,
            validation=summarize(validation, threshold, 10.0)["offline_missing"][
                "backup"
            ],
            evaluation=summarize(evaluation, threshold, 10.0)["offline_missing"][
                "backup"
            ],
        ),
    )
    print(f"Validation cutoff {threshold} | results in {out}", flush=True)


if __name__ == "__main__":
    main()
