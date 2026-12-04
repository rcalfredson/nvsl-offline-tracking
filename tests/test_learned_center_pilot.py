"""Verify offline gating, threshold calibration, and recording-level splits."""

import csv
from pathlib import Path
import pickle
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from test_replay import pair
from nvsl_offline.pipeline import audit
from nvsl_offline.replay import FrameReader


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import learned_center_pilot

    return learned_center_pilot


def test_validation_threshold_recovers_only_eligible_centers(pilot):
    def target(status, score, candidate, offline=None):
        truth = (20, 30) if status == "visible" else None
        return pilot.Target(
            {"status": status},
            (0, 0, 50, 50),
            None,
            offline,
            "",
            1,
            truth=truth,
            candidate=candidate,
            score=score,
        )

    good = target("visible", 0.80, (21, 31))
    wrong = target("visible", 0.90, (40, 45))
    below_cutoff = target("visible", 0.50, (20, 30))
    ambiguous = target("unclear", 0.60, (22, 34))
    absent = target("no_fly", 0.30, (0, 0))
    offline_finite = target("no_fly", None, None, offline=(40, 40))
    targets = [good, wrong, below_cutoff, ambiguous, absent, offline_finite]

    threshold, report = pilot.choose_threshold(targets, radius=5)
    assert threshold == 0.80
    assert report["correct_recoveries"] == 1
    metrics = pilot.summarize(targets, threshold, radius=5)
    assert metrics["offline_missing"]["backup"]["visible_with_center"] == 2
    assert metrics["offline_missing"]["backup"]["visible_within_radius"] == 1
    assert metrics["offline_missing"]["backup"]["unclear_with_center"] == 0
    assert metrics["all"]["offline_with_backup"]["no_fly_with_center"] == 1
    assert pilot.centers(offline_finite, threshold)["offline_with_backup"] == (40, 40)

    threshold, report = pilot.choose_threshold([good, offline_finite], radius=5)
    assert threshold is None
    assert report["status"] == "insufficient_eligible_labels"


def test_recording_cannot_appear_in_multiple_splits(pilot, pair, tmp_path):
    comparison, companion, _ = pair
    selection, labels = tmp_path / "selection.csv", tmp_path / "labels.csv"
    selection.write_text(
        f"companion,fly,frame,split\n{companion},0,1,train\n{companion},0,2,evaluation\n"
    )
    with labels.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["companion", "fly", "frame", "split", "video", "status", "x", "y"]
        )
        for frame, split in ((1, "train"), (2, "evaluation")):
            writer.writerow(
                [
                    companion,
                    0,
                    frame,
                    split,
                    comparison.original.video,
                    "no_fly",
                    "",
                    "",
                ]
            )
    with pytest.raises(ValueError, match="assign every target to one"):
        pilot.read_targets(selection, labels)


def test_context_is_ordered_and_clamped_at_recording_edges(pilot, pair, tmp_path):
    comparison, companion, _ = pair
    selection = tmp_path / "selection.csv"
    selection.write_text(
        f"companion,fly,frame\n{companion},0,0\n{companion},0,4\n{companion},0,8\n"
    )
    targets, _ = pilot.read_targets(selection)
    expected_frames = [(0, 0, 3), (1, 4, 7), (5, 8, 8)]
    reader = FrameReader(comparison.original.video)
    try:
        for (target, stack), frames in zip(
            pilot.pixel_crops(targets, 3), expected_frames, strict=True
        ):
            left, top, right, bottom = target.roi
            for crop, index in zip(stack, frames, strict=True):
                expected = cv2.cvtColor(
                    reader.read(index)[top:bottom, left:right], cv2.COLOR_BGR2GRAY
                )
                np.testing.assert_array_equal(crop, expected)
    finally:
        reader.close()


@pytest.mark.parametrize(
    ("frame", "expected_frames"),
    [
        (100, [20, 60, 80, 92, 96, 98, 100, 102, 104, 108, 120, 140, 180]),
        (0, [0, 0, 0, 0, 0, 0, 0, 2, 4, 8, 20, 40, 80]),
        (199, [119, 159, 179, 191, 195, 197, 199, 199, 199, 199, 199, 199, 199]),
    ],
)
def test_seconds_context_is_ordered_and_clamped_at_recording_edges(
    pilot, frame, expected_frames
):
    class FakeReader:
        def __init__(self, _path):
            pass

        def read(self, index):
            return np.full((2, 2, 3), index, dtype=np.uint8)

        def close(self):
            pass

    target = pilot.Target(
        row={"video": "fake.avi", "frame": frame},
        roi=(0, 0, 2, 2),
        original=None,
        offline=None,
        offline_reason="",
        nframes=200,
        fps=8,
    )

    _, stack = next(
        pilot.pixel_crops(
            [target],
            context_seconds=(0.25, 0.5, 1, 2.5, 5, 10),
            reader_factory=FakeReader,
        )
    )

    np.testing.assert_array_equal(stack[:, 0, 0], expected_frames)


def test_candidate_examples_use_saved_frame_coordinates(pilot, monkeypatch):
    torch = pytest.importorskip("torch")
    import learned_mask_pilot as mask_pilot

    roi = (100, 200, 160, 260)
    visible = pilot.Target(
        {"status": "visible"}, roi, None, None, "", 1, truth=(110, 205)
    )
    empty = pilot.Target({"status": "no_fly"}, roi, None, None, "", 1)
    patches = torch.zeros((2, 8, 33, 33))

    def fake_crops(targets, **context):
        for target in targets:
            yield target, None

    def fake_candidate_inputs(torch, detector, pixels):
        return [(20, 5), (45, 5)], patches

    monkeypatch.setattr(mask_pilot, "pixel_crops", fake_crops)
    monkeypatch.setattr(mask_pilot, "candidate_inputs", fake_candidate_inputs)

    examples = list(
        mask_pilot.iter_center_examples(torch, torch.nn.Identity(), [visible, empty])
    )

    assert len(examples) == 2
    for example, target, expected in zip(
        examples, [visible, empty], [[1.0, 0.0], [0.0, 0.0]], strict=True
    ):
        actual_target, centers, actual_patches, labels = example
        assert actual_target is target
        assert centers == [(120, 205), (145, 205)]
        assert labels.shape == (actual_patches.shape[0],)
        torch.testing.assert_close(labels, patches.new_tensor(expected))


def test_continuity_windows_keep_peaks_separate_by_companion(pilot, monkeypatch):
    import learned_continuity_pilot as continuity

    video = str(Path("same.avi").resolve())
    centers = {"first.trx": (2, 2), "second.trx": (3, 3)}
    targets = [
        pilot.Target(
            dict(video=video, companion=companion, fly=0, frame=frame, status="visible"),
            (0, 0, 40, 40), None, None, "", 30, truth=centers[companion], fps=10,
        )
        for frame, companion in ((10, "first.trx"), (11, "second.trx"))
    ]
    comparison = SimpleNamespace(nframes=30)
    monkeypatch.setattr(continuity.Comparison, "load", lambda path: comparison)
    monkeypatch.setattr(
        continuity, "measurement_frames", lambda comp: [np.array([], dtype=int)]
    )

    def fake_crops(requested, **context):
        for target in requested:
            yield target, target.row["companion"]

    def fake_candidates(torch, detector, companion):
        return [centers[companion]], None

    monkeypatch.setattr(continuity, "pixel_crops", fake_crops)
    monkeypatch.setattr(continuity, "candidate_inputs", fake_candidates)
    detector = SimpleNamespace(eval=lambda: None)
    rows = continuity.review_windows(
        None, detector, targets, {"anchor_offsets": ()}, clip_residual=False,
    )
    assert [
        (row["target_frame"], row["x"], row["y"], row["target_error_px"])
        for row in rows if row["role"] == "target"
    ] == [(10, 2, 2, 0.0), (11, 3, 3, 0.0)]


def test_gap_context_uses_offline_measurements_and_repeats_target_when_missing(
    pilot, pair, tmp_path
):
    comparison, companion, _ = pair
    selection = tmp_path / "selection.csv"
    selection.write_text(
        f"companion,fly,frame\n{companion},0,0\n{companion},0,5\n{companion},0,8\n"
        f"{companion},1,5\n"
    )
    targets, _ = pilot.read_targets(selection, anchor_offsets=(0,))
    # Frame 4 has a saved interpolated center and is skipped as an anchor.
    assert [target.anchors for target in targets] == [
        ((None,), (2,)),
        ((3,), (6,)),
        ((7,), (None,)),
        ((None,), (None,)),
    ]
    target = targets[1]
    left, top, right, bottom = target.roi
    _, stack = next(pilot.pixel_crops([target], context_step=2, anchor_offsets=(0,)))
    reader = FrameReader(comparison.original.video)
    try:
        for crop, index in zip(stack, (3, 3, 5, 7, 6), strict=True):
            expected = cv2.cvtColor(
                reader.read(index)[top:bottom, left:right], cv2.COLOR_BGR2GRAY
            )
            np.testing.assert_array_equal(crop, expected)
    finally:
        reader.close()

    _, empty_stack = next(pilot.pixel_crops([targets[3]], anchor_offsets=(0,)))
    np.testing.assert_array_equal(empty_stack[0], empty_stack[1])
    np.testing.assert_array_equal(empty_stack[1], empty_stack[2])

    offsets = (0, 1, 2)
    targets, _ = pilot.read_targets(selection, anchor_offsets=offsets)
    target = targets[1]
    # The prior stack skips a missing frame and the next stack pads at the end.
    assert target.anchors == ((3, 2, 0), (6, 7, 7))
    _, stack = next(pilot.pixel_crops([target], anchor_offsets=offsets))
    reader = FrameReader(comparison.original.video)
    try:
        for crop, index in zip(stack, (0, 2, 3, 5, 6, 7, 7), strict=True):
            expected = cv2.cvtColor(
                reader.read(index)[top:bottom, left:right], cv2.COLOR_BGR2GRAY
            )
            np.testing.assert_array_equal(crop, expected)
    finally:
        reader.close()


def test_residual_channel_uses_the_companion_audit_and_keeps_raw_pixels(
    pilot, pair, tmp_path
):
    comparison, companion, payload = pair
    selection = tmp_path / "selection.csv"
    selection.write_text(f"companion,fly,frame\n{companion},0,5\n")
    with pytest.raises(ValueError, match="requires a saved audit"):
        pilot.read_targets(selection, background_residual=True)

    path = tmp_path / "audit"
    audit(comparison.original.video, path, layout="large2", margin=3, samples=3)
    recording, manifest, background, calibration = pilot.load_run(path)
    metadata = payload["tracking_metadata"]
    metadata.update(audit=str(path), background_sha256=manifest["background_sha256"])
    with companion.open("wb") as stream:
        pickle.dump(payload, stream)
    targets, sources = pilot.read_targets(
        selection, anchor_offsets=(0,), background_residual=True
    )
    assert sources[0]["background"]["sha256"] == manifest["background_sha256"]
    _, raw = next(pilot.pixel_crops(targets, anchor_offsets=(0,)))
    target, stack = next(
        pilot.pixel_crops(targets, anchor_offsets=(0,), background_residual=True)
    )
    np.testing.assert_allclose(stack[:-1], raw.astype(np.float32) / 255)
    reader = FrameReader(recording.video)
    try:
        residual = background.residual(reader.read(5))
    finally:
        reader.close()
    offset = pilot.global_offset(
        residual, [calibration.roi(slot) for slot in range(4)]
    ).offset
    left, top, right, bottom = target.roi
    expected = (residual[top:bottom, left:right] + offset) / pilot.RESIDUAL_SCALE
    np.testing.assert_array_equal(stack[-1], np.clip(expected, -1, 1))
    _, unclipped = next(
        pilot.pixel_crops(
            targets, anchor_offsets=(0,), background_residual=True, clip_residual=False
        )
    )
    np.testing.assert_array_equal(unclipped[:-1], stack[:-1])
    np.testing.assert_array_equal(unclipped[-1], expected)

    # The three changed pixels leave the frame-wide illumination offset at zero.
    frame = np.full((32, 32, 3), 100, np.uint8)
    frame[0, :3] = np.array([20, 84, 180], np.uint8)[:, None]
    roi = (0, 0, 32, 32)
    fixed = pilot.ResidualBackground(np.full((32, 32), 100, np.float32), (roi,))
    np.testing.assert_array_equal(fixed.crop(frame, roi)[0, :3], [1, 0.5, -1])
    np.testing.assert_array_equal(
        fixed.crop(frame, roi, clip=False)[0, :3], [2.5, 0.5, -2.5]
    )


def test_full_backup_only_targets_missing_selected_slots_in_frame_order(pilot, pair):
    from run_learned_gap_backup import gap_positions, gap_targets

    comparison, companion, _ = pair
    comparison.reason_names.update({8: "excluded", 9: "undecodable_frame"})
    comparison.reasons[2, 1] = 8
    comparison.reasons[2, 2] = 9
    comparison.variant.arrays["y"][0, 2] = np.nan
    eligible, unavailable = gap_positions(comparison, [0, 2], 1, 4)
    targets = list(gap_targets(comparison, companion, eligible, 1, (), None))
    skipped = list(gap_targets(comparison, companion, unavailable, 1, (), None))
    assert [(t.row["frame"], t.row["fly"]) for t in targets] == [(1, 0), (2, 0), (3, 2)]
    assert [(t.row["frame"], t.offline_reason) for t in skipped] == [
        (1, "excluded"),
        (2, "undecodable_frame"),
    ]
