"""Review scored learned-center gaps without changing tracks or labels."""

import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .pipeline import assert_sources
from .recording import identity
from .replay import Comparison, Controls, FrameReader, VARIANT_COLOR, clock, fit_text


WINDOW = "Learned gap review"
PROPOSAL_COLOR = (255, 90, 235)
HELD_COLOR = (30, 185, 255)
RIVAL_COLOR = (255, 225, 70)
MANUAL_COLOR = (240, 240, 240)
TEXT = (235, 235, 235)
HELP = "n/p next/previous case   m midpoint   ,/. step   Space play   o overlays   v rival   q quit"


@dataclass
class GapCase:
    gap_id: str
    companion: Path
    video: Path
    slot: int
    start: int
    stop: int
    frames: dict

    @property
    def midpoint(self):
        return (self.start + self.stop - 1) // 2

    def controls(self, comparison, context):
        if not 0 <= self.start < self.stop <= comparison.nframes:
            raise ValueError(f"{self.gap_id}: case lies outside the recording")
        if self.video != comparison.original.video:
            raise ValueError(f"{self.gap_id}: proposal video does not match the companion")
        comparison.crop(self.slot)
        return Controls(max(0, self.start-context), min(comparison.nframes, self.stop+context),
                        self.midpoint, self.slot)


def load_cases(run, batch):
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    predictions = run / "predictions.csv"
    if identity(predictions, content_hash=True)["sha256"] != summary["predictions"]["sha256"]:
        raise ValueError("Predictions CSV does not match the scored pilot")
    cases = {}
    with predictions.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["batch"] != batch:
                continue
            gap_id, frame = row["gap_id"], int(row["frame"])
            companion, video = Path(row["companion"]), Path(row["video"])
            slot = int(row["fly"])
            # Targeted draws are selected frames within an audit, sometimes far from the gap midpoint.
            start, stop = ((frame, frame+1) if batch == "targeted" else
                           (int(row["start"]), int(row["stop_exclusive"])))
            case = cases.setdefault(gap_id, GapCase(gap_id, companion, video, slot, start, stop, {}))
            if ((companion, video, slot, start, stop) !=
                    (case.companion, case.video, case.slot, case.start, case.stop)
                    or not start <= frame < stop or frame in case.frames):
                raise ValueError(f"{gap_id}: inconsistent or duplicate prediction row")
            case.frames[frame] = row
    if not cases:
        raise ValueError(f"No scored cases for batch {batch}")
    for case in cases.values():
        if len(case.frames) != case.stop - case.start:
            raise ValueError(f"{case.gap_id}: missing prediction rows")
    if batch == "targeted":
        nearby = {}
        for case in cases.values():
            nearby.setdefault((case.companion, case.slot), {}).update(case.frames)
        for case in cases.values():
            case.frames = nearby[case.companion, case.slot]
    return list(cases.values()), summary["sources"]


def csv_center(row, x, y):
    return (float(row[x]), float(row[y])) if row.get(x) and row.get(y) else None


def render_gap(comparison, case, image, state, position, total, *, scale, overlays=True, rival=False):
    left, top, right, bottom = comparison.crop(case.slot)
    crop = cv2.resize(image[top:bottom, left:right], None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_NEAREST)
    frame = state.index
    row = case.frames.get(frame, {})
    shown = comparison.variant.arrays
    offline = (shown["x"][case.slot, frame], shown["y"][case.slot, frame])
    has_offline = np.isfinite(offline).all()
    proposal = csv_center(row, "backup_x", "backup_y") or csv_center(row, "candidate_x", "candidate_y")
    manual = csv_center(row, "manual_x", "manual_y")
    decision = row.get("decision", "")
    held = decision in ("held_motion", "targeted_held_motion")
    accepted = decision in ("released_for_evaluation", "targeted_above_cutoff")
    color = PROPOSAL_COLOR if accepted else HELD_COLOR if held else (185, 185, 185)

    def point(center):
        return round((center[0]-left)*scale), round((center[1]-top)*scale)

    if overlays:
        if proposal is not None:
            for label, keys in (("prev", ("before_x", "before_y")), ("next", ("after_x", "after_y"))):
                center = csv_center(row, *keys)
                if center is not None:
                    x, y = point(center)
                    cv2.circle(crop, (x, y), 7, VARIANT_COLOR, 1, cv2.LINE_AA)
                    fit_text(crop, label, (max(0, min(x+8, crop.shape[1]-32)), max(11, y-5)),
                             VARIANT_COLOR, .35)
            marker = cv2.MARKER_CROSS if accepted else cv2.MARKER_DIAMOND
            cv2.drawMarker(crop, point(proposal), color, marker, 17, 2, cv2.LINE_AA)
            alternate = csv_center(row, "rival_x", "rival_y") if rival else None
            if alternate is not None:
                cv2.drawMarker(crop, point(alternate), RIVAL_COLOR, cv2.MARKER_TILTED_CROSS, 15, 2, cv2.LINE_AA)
        if has_offline:
            cv2.drawMarker(crop, point(offline), VARIANT_COLOR, cv2.MARKER_CROSS, 15, 2, cv2.LINE_AA)
        if manual is not None:
            cv2.circle(crop, point(manual), 10, MANUAL_COLOR, 2, cv2.LINE_AA)

    image_bottom = 56 + crop.shape[0]
    canvas = np.full((image_bottom+92, max(610, crop.shape[1]), 3), 24, np.uint8)
    canvas[56:image_bottom, :crop.shape[1]] = crop
    fit_text(canvas, f"{position}/{total}  {case.gap_id}  |  {case.video.name}  |  slot {case.slot}",
             (8, 21), TEXT, .51)
    span = f"Review frame {case.start}"
    if case.stop > case.start+1:
        span += f" to {case.stop-1}"
    detail = (f"Frame {frame}  |  {clock(frame/comparison.fps)}  |  "
              f"{span}  |  {'Paused' if state.paused else 'Playing'}")
    fit_text(canvas, detail, (8, 42), TEXT, .47)
    offline_text = f"Offline: {comparison.provenance(case.slot, frame)}"
    if row.get("offline_reason"):
        offline_text += f" ({row['offline_reason'].replace('_', ' ')})"
    fit_text(canvas, offline_text, (8, image_bottom+19), VARIANT_COLOR, .47)
    learned_text = f"Learned: {decision.replace('_', ' ') if row else 'outside sampled frames'}"
    if row.get("localizable_score"):
        learned_text += f"  |  score {float(row['localizable_score']):.5f}"
    if row.get("error_px"):
        learned_text += f"  |  error {float(row['error_px']):.2f} px"
    if rival and row.get("rival_relative_heat"):
        learned_text += f"  |  rival heat {float(row['rival_relative_heat']):.3f}"
    fit_text(canvas, learned_text, (8, image_bottom+39), color, .47)
    legend = ("White ring: manual   Pink cross: released   Green: offline and anchors"
              if "manual_status" in row else
              "Green: offline and anchors   Pink: proposed   Amber: held   Gray: below cutoff   Cyan: rival")
    fit_text(canvas, state.notice or legend,
             (8, image_bottom+59), TEXT, .42)
    fit_text(canvas, HELP, (8, image_bottom+79), TEXT, .44)
    return canvas


def review_gaps(run, *, batch="primary", case=1, context=12, scale=2.):
    cases, sources = load_cases(run, batch)
    if not 1 <= case <= len(cases) or context < 0 or not np.isfinite(scale) or not .5 <= scale <= 4:
        raise ValueError(f"Use case 1–{len(cases)}, context ≥0, and scale between 0.5 and 4")
    if "NONE" in cv2.getBuildInformation().split("GUI:")[-1].splitlines()[0]:
        raise ValueError("Gap review requires GUI-enabled OpenCV")
    if os.name == "posix" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("Gap review requires a desktop display")

    index = case-1
    current = cases[index]
    reader = comparison = None
    overlays, rival = True, False
    first_view = True
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            if comparison is None or current.companion != comparison.variant.trx_path:
                if reader is not None:
                    reader.close()
                    reader = None
                assert_sources(dict(offline=sources[str(current.companion)]["offline"]))
                comparison = Comparison.load(current.companion)
                reader = FrameReader(comparison.original.video)
            state = current.controls(comparison, context)
            deadline = monotonic()
            view = None
            while True:
                key_view = (state.index, state.paused, state.notice, overlays, rival)
                if key_view != view:
                    rendered = render_gap(comparison, current, reader.read(state.index), state,
                                          index+1, len(cases), scale=scale, overlays=overlays, rival=rival)
                    view = key_view
                    if first_view:
                        cv2.resizeWindow(WINDOW, rendered.shape[1], rendered.shape[0])
                        first_view = False
                    cv2.imshow(WINDOW, rendered)
                code = cv2.waitKey(10)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return dict(last_case=index+1, gap_id=current.gap_id)
                if code >= 0:
                    key = chr(code & 255)
                    if key == "q":
                        return dict(last_case=index+1, gap_id=current.gap_id)
                    if key in ("n", "p"):
                        target = index + (1 if key == "n" else -1)
                        if 0 <= target < len(cases):
                            index, current = target, cases[target]
                            break
                        state.notice = "No further cases in that direction"
                    elif key == "m":
                        state.seek(current.midpoint)
                    elif key == "o":
                        overlays = not overlays
                    elif key == "v":
                        rival = not rival
                    elif key in (" ", ",", ".", "+", "-"):
                        state.key(key, comparison)
                    deadline = monotonic()
                if not state.paused and monotonic()-deadline >= 1/(comparison.fps*state.speed):
                    if state.index+1 == state.stop:
                        state.paused = True
                    else:
                        state.index += 1
                    deadline = monotonic()
    finally:
        if reader is not None:
            reader.close()
        cv2.destroyAllWindows()
