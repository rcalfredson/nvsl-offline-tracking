"""Prepare the learned-center pilot selection and seed it with existing manual labels."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from annotate_benchmark import INPUT_FIELDS, LABEL_FIELDS, read_rows, save_labels
from learned_center_pilot import acquisition_day, target_key, validate_label
from nvsl_offline.pipeline import create_run, csv_write
from nvsl_offline.replay import Comparison

# Use the inventory's trajectory_index, which identifies the physical slot.
HARD_SLOTS = {
    "c62__2025-06-05__11-51-22.avi": 0,
    "c52__2025-07-15__12-26-44.avi": 3,
    "c41__2025-07-19__15-23-29.avi": 2,
    "c32__2025-07-19__12-44-27.avi": 3,
    "c42__2025-07-21__14-47-58.avi": 2,
    "c61__2025-07-21__14-52-34.avi": 3,
    "c31__2025-08-13__13-02-28.avi": 2,
    "c31__2025-08-13__15-37-33.avi": 2,
}
EVAL_WINDOWS = {
    "c31__2025-07-20__21-08-45.avi": [
        (1823, 3846, 12, "dark_wall_gap"),
    ],
    "c51__2025-07-25__12-02-51.avi": [
        (40551, 40705, 8, "competing_flies"),
        (43573, 43583, 4, "competing_flies"),
    ],
}
EMPTY_SLOTS = {
    "c62__2025-07-20__21-17-10.avi": 3,
    "c52__2025-07-27__17-03-54.avi": 3,
    "c32__2025-08-01__21-56-23.avi": 3,
}
RIM_ARTIFACT = "c51__2025-05-30__19-22-58.avi"
# The old benchmark was split by window. Group every recording on a date together.
EVAL_DAYS = {"2025-07-17", "2025-07-20", "2025-07-25"}
VALIDATION_DAYS = {"2025-07-21", "2025-07-27"}
FIELDS = (*INPUT_FIELDS, "split", "category", "notes")


def split_of(video):
    day = acquisition_day(video)
    if day in EVAL_DAYS:
        return "evaluation"
    return "validation" if day in VALIDATION_DAYS else "train"


def spread(frames, count):
    if len(frames) > count:
        frames = frames[np.linspace(0, len(frames) - 1, count, dtype=int)]
    return frames


def sample_runs(mask, count, per_run):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    intervals = sorted(zip(edges[::2], edges[1::2]), key=lambda pair: -(pair[1] - pair[0]))
    for first, stop in intervals[:count]:
        yield from spread(np.arange(first, stop), per_run)


def prepare(inventory, manual_labels, output):
    _, inventory_rows = read_rows(inventory)
    by_slot = {}
    for row in inventory_rows:
        key = Path(row["video"]).name, int(row["trajectory_index"])
        previous = by_slot.setdefault(key, row)
        if previous["companion"] != row["companion"]:
            raise ValueError(f"Multiple inventory companions for {key}")

    _, manual = read_rows(manual_labels)
    targets = {}
    seeded = {}
    companions = {}
    for label in manual:
        if not label["status"]:
            continue
        video = Path(label["video"]).resolve(strict=True)
        companion = (manual_labels.parent / label["companion"]).resolve(strict=True)
        if companions.setdefault(video.name, companion) != companion:
            raise ValueError(f"Manual labels name multiple companions for {video}")
        key = target_key(label)
        if key in seeded:
            raise ValueError(f"Duplicate manual label {key}")
        targets[key] = dict(companion=str(companion), fly=str(key[1]), frame=str(key[2]),
                            split=split_of(video), category=label.get("category", "existing_manual"),
                            notes="Existing manual annotation")
        seeded[key] = {**{name: label[name] for name in LABEL_FIELDS}, "video": str(video)}

    slots = {**HARD_SLOTS, **dict.fromkeys(EVAL_WINDOWS, 0), **EMPTY_SLOTS, RIM_ARTIFACT: 1}
    for name, slot in slots.items():
        row = by_slot[name, slot]
        if name in EMPTY_SLOTS and row["no_trajectory"].lower() != "true":
            raise ValueError(f"Inventory does not identify {name} slot {slot} as empty")
        companions.setdefault(name, (inventory.parent / row["companion"]).resolve(strict=True))

    for name, companion in sorted(companions.items()):
        comp = Comparison.load(companion)
        video = comp.original.video
        if video.name != name:
            raise ValueError(f"Unexpected companion video {video}")
        for key, label in seeded.items():
            if Path(key[0]).name == name:
                fly, frame = key[1:]
                if key[0] != str(video) or not 0 <= frame < comp.nframes:
                    raise ValueError(f"Manual label does not match companion video or frame range: {key}")
                validate_label(label, comp.crop(fly))

        if name not in slots:
            continue
        slot = slots[name]

        def add(frames, category, notes, *, fly=slot):
            for frame in frames:
                if not 0 <= frame < comp.nframes:
                    raise ValueError(f"Frame {frame} outside {video}")
                key = (str(video), fly, int(frame))
                targets.setdefault(key, dict(companion=str(companion), fly=str(fly), frame=str(frame),
                                             split=split_of(video), category=category, notes=notes))

        off_x, off_y = (comp.variant.arrays[axis][slot] for axis in ("x", "y"))
        rt_x, rt_y = (comp.original.arrays[axis][slot] for axis in ("x", "y"))
        offline = np.isfinite(off_x) & np.isfinite(off_y)
        realtime = np.isfinite(rt_x) & np.isfinite(rt_y)
        reasons = {value: key for key, value in comp.reason_names.items()}
        if name in EVAL_WINDOWS:
            for start, stop, count, category in EVAL_WINDOWS[name]:
                add(spread(np.arange(start, stop + 1), count), category, "Named evaluation interval")
                add((start - 1, stop + 1), "gap_boundary", "Frame just outside the named interval")
        elif name in EMPTY_SLOTS:
            add(spread(np.arange(300, comp.nframes, 900), 8), "empty_slot",
                "Inventory reports no trajectory; verify the slot visually")
            continue
        elif name == RIM_ARTIFACT:
            add((49, 63, 211, 212, 213), "reviewed_rim_artifact",
                "Startup rim lock in the May 30 review (docs/false_positive_testing.md)")
        else:
            loss = float(by_slot[name, slot]["loss_pct"])
            if comp.reasons is not None and "ambiguous" in reasons:
                ambiguous = comp.reasons == reasons["ambiguous"]
                most_ambiguous = int(ambiguous.sum(axis=1).argmax())
                add(sample_runs(ambiguous[most_ambiguous], 4, 1), "ambiguity_candidate",
                    "Offline detector rejected competing candidates; check identity", fly=most_ambiguous)
            add(sample_runs(~offline & ~realtime, 3, 3), "both_missing",
                f"Both trackers missing; offline trajectory loss {loss:.2f}%")
            add(sample_runs(~offline & realtime, 2, 2), "offline_missing",
                "Inspect the fly and possible wall or reflection artifacts")

        left, top, right, bottom = comp.calibration.floor(slot)
        distances = [abs(x - edge) for x in (off_x, rt_x) for edge in (left, right)]
        distances += [abs(y - edge) for y in (off_y, rt_y) for edge in (top, bottom)]
        near_wall = np.minimum.reduce(distances) <= 35
        agreement = np.hypot(off_x - rt_x, off_y - rt_y)
        add(spread(np.flatnonzero(near_wall & (agreement >= 15)), 5), "wall_or_reflection_candidate",
            "Finite tracker centers disagree near the wall; inspect for reflections or wall lock")
        add(spread(np.flatnonzero(offline & realtime & (agreement <= 5)), 4), "ordinary_candidate",
            "Saved centers agree; verify the body center")

    keys = sorted(targets)
    rows = [targets[key] for key in keys]
    labels = [dict(targets[key], **seeded.get(key, dict(video=key[0], status="", x="", y="")))
              for key in keys]
    out = create_run(output)
    csv_write(out / "selection.csv", rows, FIELDS)
    save_labels(out / "labels.csv", [*FIELDS, *LABEL_FIELDS], labels)
    print(f"{len(rows)} selected, {len(seeded)} existing labels")
    for split in ("train", "validation", "evaluation"):
        print(split, dict(Counter(label["status"] or "pending" for label in labels if label["split"] == split)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--manual-labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        prepare(args.inventory, args.manual_labels, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
