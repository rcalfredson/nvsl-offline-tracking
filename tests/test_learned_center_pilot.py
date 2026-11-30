"""Verify offline gating, threshold calibration, and recording-level splits."""

import csv
from pathlib import Path

import pytest

from test_replay import pair


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import learned_center_pilot

    return learned_center_pilot


def test_validation_threshold_recovers_only_eligible_centers(pilot):
    def target(status, score, candidate, offline=None):
        truth = (20, 30) if status == "visible" else None
        return pilot.Target({"status": status}, (0, 0, 50, 50), None, offline, "",
                            truth=truth, candidate=candidate, score=score)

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
    selection.write_text(f"companion,fly,frame,split\n{companion},0,1,train\n{companion},0,2,evaluation\n")
    with labels.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["companion", "fly", "frame", "split", "video", "status", "x", "y"])
        for frame, split in ((1, "train"), (2, "evaluation")):
            writer.writerow([companion, 0, frame, split, comparison.original.video, "no_fly", "", ""])
    with pytest.raises(ValueError, match="assign every target to one"):
        pilot.read_targets(selection, labels)
