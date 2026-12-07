"""Label image-plane fly centers on a selected list of saved video frames."""

import argparse
import csv
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from nvsl_offline.replay import (
    Comparison, FrameReader, ORIGINAL_COLOR, VARIANT_COLOR, fit_text,
)


WINDOW = "Fly benchmark annotation"
INPUT_FIELDS = ("companion", "fly", "frame")
LABEL_FIELDS = ("video", "status", "x", "y")
OUTLINE_FIELDS = ("video", "fly", "frame", "vertices")
STATUSES = ("visible", "no_fly", "unclear")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not rows or len(set(fields)) != len(fields) or any(
        None in row or None in row.values() for row in rows
    ):
        raise ValueError(f"{path}: expected a nonempty CSV with consistent columns")
    return fields, rows


def read_selection(path):
    fields, rows = read_rows(path)
    if not set(INPUT_FIELDS) <= set(fields) or set(LABEL_FIELDS) & set(fields):
        raise ValueError("Selection needs companion, fly, frame and may include fields such as split and notes")
    for row in rows:
        if not row["companion"].strip():
            raise ValueError("Each selection row needs a companion path")
        companion = (path.parent / row["companion"].strip()).resolve(strict=True)
        fly, frame = int(row["fly"]), int(row["frame"])
        if not 0 <= fly <= 3 or frame < 0:
            raise ValueError("Use zero-based fly slots 0–3 and nonnegative saved frames")
        row.update(companion=str(companion), fly=str(fly), frame=str(frame))
    return [*fields, *LABEL_FIELDS], rows


def load_labels(output, fields, rows):
    if not output.exists():
        return
    saved_fields, saved_rows = read_rows(output)
    if saved_fields != fields or len(saved_rows) != len(rows):
        raise ValueError("Output CSV does not match the selection")
    for current, saved in zip(rows, saved_rows):
        if any(current[key] != saved[key] for key in current if key != "video"):
            raise ValueError("Output CSV does not match the selected rows; use the original selection")
        values = label_values(saved)
        video = saved["video"]
        if ((values["status"] and not video)
                or (video and current.get("video", video) != video)):
            raise ValueError("Output CSV does not match the selected video")
        if video:
            current["video"] = video
        current.update(values)


def label_values(row):
    status, x, y = (row[key] for key in ("status", "x", "y"))
    if status == "visible":
        if not all(math.isfinite(float(value)) for value in (x, y)):
            raise ValueError("Visible labels require finite x and y coordinates")
    elif status not in ("", "no_fly", "unclear") or x or y:
        raise ValueError("Invalid annotation status or coordinates")
    return dict(status=status, x=x, y=y)


def seed_labels(path, rows):
    fields, seeds = read_rows(path)
    if not set((*INPUT_FIELDS, *LABEL_FIELDS)) <= set(fields):
        raise ValueError("Seed CSV must contain saved frame annotations")

    def key(row):
        return str(Path(row["companion"]).resolve()), int(row["fly"]), int(row["frame"])

    targets = {key(row): row for row in rows}
    seen, updates = set(), []
    for row in seeds:
        identity = key(row)
        if identity in seen:
            raise ValueError(f"Duplicate frame in seed labels: {identity}")
        seen.add(identity)
        values = label_values(row)
        if not values["status"]:
            continue
        target = targets.get(identity)
        if target is None:
            raise ValueError(f"Labeled seed frame does not match the selection: {identity}")
        if not row["video"]:
            raise ValueError(f"Labeled seed frame has no source video: {identity}")
        video = str(Path(row["video"]).resolve())
        if target.get("video", video) != video:
            raise ValueError(f"Seed label does not match the selected video: {identity}")
        if target.get("status"):
            if label_values(target) != values:
                raise ValueError(f"Seed label conflicts with an existing annotation: {identity}")
        else:
            updates.append((target, dict(values, video=video)))
    for target, values in updates:
        target.update(values)
    return len(updates)


def save_labels(output, fields, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def outline_key(row):
    return str(Path(row['video']).resolve()), int(row['fly']), int(row['frame'])


def load_outlines(path):
    if not path.exists():
        return {}

    fields, rows = read_rows(path)
    if fields != list(OUTLINE_FIELDS):
        raise ValueError(f"{path}: expected outline columns {OUTLINE_FIELDS}")

    outlines = {}
    for row in rows:
        key = outline_key(row)
        if key in outlines:
            raise ValueError(f"{path}: duplicate outline for {key}")
        outlines[key] = json.loads(row['vertices'])
    return outlines

def save_outlines(path, outlines):
    rows = [
        dict(video=video, fly=fly, frame=frame, vertices=json.dumps(vertices))
        for (video, fly, frame), vertices in sorted(outlines.items())
    ]
    save_labels(path, OUTLINE_FIELDS, rows)


def click_position(x, y, roi, scale):
    left, top, right, bottom = roi
    if not (0 <= x < (right-left)*scale and 0 <= y < (bottom-top)*scale):
        return None
    return left + x//scale, top + y//scale


def start_index(rows, *, case=None, item=None, outlines=None):
    if item is not None:
        if not 1 <= item <= len(rows):
            raise ValueError(f"Item {item} is outside the annotation sequence (1 to {len(rows)})")
        return item - 1
    candidates = range(len(rows))
    if case is not None:
        matches = {}
        for i, row in enumerate(rows):
            gap_id = row.get("gap_id", "")
            _, separator, number = gap_id.rpartition("-")
            if separator and number.isdecimal() and int(number) == case:
                matches.setdefault(gap_id, []).append(i)
        if not matches:
            raise ValueError(f"Case {case} is not in the annotation selection")
        if len(matches) != 1:
            raise ValueError(f"Case {case} is ambiguous in this annotation selection")
        candidates = sorted(next(iter(matches.values())), key=lambda i: int(rows[i]["frame"]))
    if outlines is None:
        return next((i for i in candidates if not rows[i].get("status")), candidates[0])
    return next((i for i in candidates if outline_key(rows[i]) not in outlines), candidates[0])


def annotate(selection, output, *, scale, outline_output=None, seed_path=None, case=None, item=None):
    selection, output = Path(selection).resolve(), Path(output).resolve()
    if output == selection or output.suffix.lower() != ".csv":
        raise ValueError("Choose a separate .csv file for annotations")
    fields, rows = read_selection(selection)
    by_companion, selected_frames = {}, set()
    for row in rows:
        key = (row["companion"], row["fly"], row["frame"])
        if key in selected_frames:
            raise ValueError(f"Duplicate companion, fly, and frame: {key}")
        selected_frames.add(key)
        by_companion.setdefault(row["companion"], []).append(row)
    load_labels(output, fields, rows)
    if seed_path is not None:
        seed_path = Path(seed_path).resolve()
        if seed_path in (selection, output):
            raise ValueError("Choose a separate CSV for seed labels")
        imported = seed_labels(seed_path, rows)
        if imported:
            save_labels(output, fields, rows)
            print(f"Imported {imported} labeled frames from {seed_path.name}", flush=True)

    outlines = {}
    drafts = {}
    if outline_output is not None:
        outline_output = Path(outline_output).resolve()
        if outline_output in (selection, output) or outline_output.suffix.lower() != ".csv":
            raise ValueError("Choose a separate .csv file for outlines")
        if not output.is_file():
            raise ValueError("Outline annotation requires an existing center label CSV")

        outlines = load_outlines(outline_output)
        rows = [row for row in rows if row.get("status") == "visible"]
        if not rows:
            raise ValueError("The center label CSV has no visible targets")

    if "NONE" in cv2.getBuildInformation().split("GUI:")[-1].splitlines()[0]:
        raise ValueError("Annotation requires GUI-enabled OpenCV")
    if os.name == "posix" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("Annotation requires a desktop display")

    source_frames = {}

    @lru_cache(maxsize=2)
    def comparisons(companion):
        comp = Comparison.load(companion)
        video = str(comp.original.video)
        # Validate source identity and bounds when the annotator first needs the recording.
        for row in by_companion[companion]:
            fly, frame = int(row["fly"]), int(row["frame"])
            comp.crop(fly)
            if frame >= comp.nframes:
                raise ValueError(f"Frame {frame} is outside {comp.original.video.name}")
            if row.get("video", video) != video:
                raise ValueError(f"Saved annotation does not match the source video: {video}")
            key = (video, fly, frame)
            if source_frames.setdefault(key, companion) != companion:
                raise ValueError(f"Duplicate recording, fly, and frame: {key}")
            row["video"] = video
        return comp

    index = start_index(rows, case=case, item=item, outlines=outlines if outline_output is not None else None)

    offset = 0
    overlay = False
    reader = None
    opened_video = None
    pending_click = None

    def on_mouse(event, x, y, flags, data):
        nonlocal pending_click
        if event == cv2.EVENT_LBUTTONDOWN:
            pending_click = (x, y)

    def label(row, status, position=None):
        x, y = position if position is not None else ("", "")
        row.update(status=status, x=x, y=y)
        save_labels(output, fields, rows)

    # An autosized window keeps callback positions in displayed image pixels.
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(WINDOW, on_mouse)
        while True:
            row = rows[index]
            if outline_output is not None:
                row_key = outline_key(row)
                draft = drafts.setdefault(row_key, list(outlines.get(row_key) or []))
            comp = comparisons(row["companion"])
            fly, target = int(row["fly"]), int(row["frame"])
            frame = target + offset
            roi = comp.crop(fly)
            if opened_video != comp.original.video:
                if reader is not None:
                    reader.close()
                reader = FrameReader(comp.original.video)
                opened_video = comp.original.video
            left, top, right, bottom = roi
            crop = reader.read(frame)[top:bottom, left:right]
            image = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            if overlay:
                for rec, color in [(comp.original, ORIGINAL_COLOR), (comp.variant, VARIANT_COLOR)]:
                    x, y = (rec.arrays[k][fly, frame] for k in ("x", "y"))
                    if np.isfinite([x, y]).all():
                        center = (round((x-left)*scale), round((y-top)*scale))
                        cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 11, 1)
            if not offset and row.get("status") == "visible":
                center = (round((float(row["x"])-left)*scale), round((float(row["y"])-top)*scale))
                cv2.drawMarker(image, center, (255, 200, 60), cv2.MARKER_CROSS, 15, 1)
            if outline_output is not None and not offset and draft:
                points = np.array([
                    ((x - left) * scale, (y - top) * scale)
                    for x, y in draft
                ], dtype=np.int32)
                if len(points) >= 2:
                    cv2.polylines(image, [points], len(points) >= 3, (0, 255, 255), 1)
                for point in points:
                    cv2.circle(image, tuple(map(int, point)), 2, (0, 255, 255), -1)
            height = image.shape[0]
            image = cv2.copyMakeBorder(image, 0, 83, 0, max(0, 530-image.shape[1]),
                                       cv2.BORDER_CONSTANT, value=(0, 0, 0))
            status = row.get("status") or "unlabeled"
            view = f"target {target}" if not offset else f"context {frame} (target {target})"
            position = f"{index+1}/{len(rows)}"
            if row.get("gap_id"):
                position += f"  {row['gap_id']}"
            lines = [
                f"{position}  {comp.original.video.name}  fly {fly}",
                f"{view} | {status}" + (" | tracker centers on" if overlay else ""),
                "Click: visible   a: no fly   u: unclear   x: clear   q: quit",
                "n/p: next/prev target   ,/.: context   t: target   o: overlays",
            ]
            if outline_output is not None:
                if row_key not in outlines:
                    outline_status = "pending"
                elif outlines[row_key] is None:
                    outline_status = "skipped"
                else:
                    outline_status = "saved"
                lines[1] += f" | outline {outline_status} | {len(draft)} vertices"
                lines[2] = "Click: vertex  z: undo  x: clear draft  w: save  u: skip  q: quit"
            for i, line in enumerate(lines):
                fit_text(image, line, (8, height+17+20*i), (255, 255, 255), .45)
            cv2.imshow(WINDOW, image)
            code = cv2.waitKey(30)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            click, pending_click = pending_click, None
            if click is not None and not offset:
                pos = click_position(*click, roi, scale)
                if pos is not None:
                    if outline_output is None:
                        label(row, "visible", pos)
                    else:
                        draft.append(pos)
            key = chr(code & 255) if code >= 0 else ""
            if key == "q":
                break
            if key in ("n", "p"):
                index = min(len(rows)-1, max(0, index + (1 if key == "n" else -1)))
                offset, overlay = 0, False
            elif key in (",", "."):
                offset = min(comp.nframes-1, max(0, frame + (1 if key == "." else -1))) - target
            elif key == "t":
                offset = 0
            elif key == "o":
                overlay = not overlay
            elif not offset and outline_output is not None:
                if key == "z" and draft:
                    draft.pop()
                elif key == "x":
                    draft.clear()
                elif key == "w":
                    if len(draft) >= 3 and cv2.contourArea(
                        np.asarray(draft, dtype=np.int32)
                    ) > 0:
                        outlines[row_key] = [list(point) for point in draft]
                        save_outlines(outline_output, outlines)
                    else:
                        print('Add at least three vertices enclosing an area.', flush=True)
                elif key == "u":
                    outlines[row_key] = None
                    save_outlines(outline_output, outlines)
                    draft.clear()
            elif not offset and key in ("a", "u", "x"):
                label(row, {"a": "no_fly", "u": "unclear", "x": ""}[key])
    finally:
        if reader is not None:
            reader.close()
        cv2.destroyAllWindows()
    if outline_output is None:
        labeled = sum(bool(row.get("status")) for row in rows)
        print(f"{labeled}/{len(rows)} labeled. Output: {output}")
    else:
        keys = [outline_key(row) for row in rows]
        drawn = sum(outlines.get(key) is not None for key in keys)
        skipped = sum(key in outlines and outlines[key] is None for key in keys)
        pending = len(keys) - drawn - skipped
        print(
            f"{drawn}/{len(keys)} outlines drawn | {skipped} skipped | "
            f"{pending} pending. Output: {outline_output}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", help="CSV with companion, fly, and frame columns")
    parser.add_argument("--output", required=True, help="Annotation CSV, reused to resume")
    parser.add_argument("--seed-labels", type=Path, help="Import existing labels for a subset of selected frames")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--case", type=int, help="Open a numbered gap case at its first unlabeled frame")
    start.add_argument("--item", type=int, help="Open an exact one-based position in the annotation sequence")
    parser.add_argument("--outlines", type=Path, help="Separate outline CSV, reused to resume")
    parser.add_argument("--scale", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    if args.case is not None and args.case < 1:
        parser.error("--case must be positive")
    try:
        annotate(args.selection, args.output, outline_output=args.outlines, scale=args.scale,
                 seed_path=args.seed_labels, case=args.case, item=args.item)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
