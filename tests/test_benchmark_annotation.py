"""Exercise saved-frame annotation and resume with a mocked desktop."""

import csv
import importlib.util
from pathlib import Path

import cv2
import pytest

from test_replay import pair


spec = importlib.util.spec_from_file_location(
    "annotate_benchmark", Path(__file__).resolve().parents[1] / "scripts/annotate_benchmark.py"
)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def test_annotation_saves_target_click_and_resumes_unlabeled_rows(pair, tmp_path, monkeypatch):
    comparison, companion, _ = pair
    selection = tmp_path / "selection.csv"
    selection.write_text(
        f"companion,fly,frame,split\n{companion.name},0,2,tune\n{companion.name},1,4,evaluation\n"
    )
    output = tmp_path / "labels.csv"
    monkeypatch.setenv("DISPLAY", ":mock")
    monkeypatch.setattr(cv2, "getBuildInformation", lambda: "GUI: MOCK")
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    mouse = []
    monkeypatch.setattr(cv2, "setMouseCallback", lambda window, callback: mouse.append(callback))

    def interact(events):
        inputs = iter(events)

        def wait(delay):
            key, click = next(inputs)
            if click:
                mouse[-1](cv2.EVENT_LBUTTONDOWN, *click, 0, None)
            return ord(key) if key else -1

        monkeypatch.setattr(cv2, "waitKey", wait)
        tool.annotate(selection, output, scale=2)

    # A click while looking at a neighbor must not overwrite the target label.
    interact([("", (59, 101)), (".", None), ("", (90, 90)), ("q", None)])
    _, rows = tool.read_rows(output)
    left, top, _, _ = comparison.crop(0)
    assert (rows[0]["status"], rows[0]["x"], rows[0]["y"]) == (
        "visible", str(left+29), str(top+50)
    )
    assert rows[1]["status"] == ""

    interact([("a", None), ("q", None)])
    with output.open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert saved[0] == rows[0]
    assert (saved[1]["status"], saved[1]["x"], saved[1]["y"]) == ("no_fly", "", "")
    assert saved[1]["split"] == "evaluation"

    selection.write_text(selection.read_text().replace(",1,4,", ",1,5,"))
    with pytest.raises(ValueError, match="does not match the selected rows"):
        tool.annotate(selection, output, scale=2)


def test_seed_labels_follow_frame_keys_and_preserve_existing_annotations(tmp_path):
    video, companion = str(tmp_path / "recording.avi"), str(tmp_path / "recording.offline.trx")
    earlier = dict(video=video, companion=companion, fly="1", frame="4")
    later = dict(video=video, companion=companion, fly="1", frame="5")
    unmarked = dict(video=video, companion=companion, fly="1", frame="6")
    seed = tmp_path / "seed.csv"
    visible = dict(status="visible", x="44", y="80")
    tool.save_labels(seed, (*tool.INPUT_FIELDS, *tool.LABEL_FIELDS),
                     [dict(earlier, **visible), dict(later, status="no_fly"), unmarked])
    rows = [later.copy(), unmarked.copy(), dict(earlier, **visible)]
    assert tool.seed_labels(seed, rows) == 1
    assert rows[0]["status"] == "no_fly"
    assert "status" not in rows[1]
    assert tool.seed_labels(seed, rows) == 0
    rows[-1]["x"] = "47"
    with pytest.raises(ValueError, match="conflicts"):
        tool.seed_labels(seed, rows)


def test_annotation_loads_only_the_recording_being_viewed(pair, tmp_path, monkeypatch):
    comparison, companion, _ = pair
    later = tmp_path / "later.offline.trx"
    later.write_bytes(companion.read_bytes())
    selection = tmp_path / "selection.csv"
    selection.write_text(f"companion,fly,frame\n{companion.name},0,2\n{later.name},1,4\n")
    output = tmp_path / "labels.csv"
    opened = []
    original_load = tool.Comparison.load

    def load(path):
        opened.append(Path(path))
        return original_load(path)

    monkeypatch.setattr(tool.Comparison, "load", load)
    monkeypatch.setenv("DISPLAY", ":mock")
    monkeypatch.setattr(cv2, "getBuildInformation", lambda: "GUI: MOCK")
    for name in ("namedWindow", "setMouseCallback", "destroyAllWindows", "imshow"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)

    def interact(keys):
        inputs = iter(map(ord, keys))
        monkeypatch.setattr(cv2, "waitKey", lambda delay: next(inputs))
        tool.annotate(selection, output, scale=1)

    interact("aq")
    assert opened == [companion]
    _, saved = tool.read_rows(output)
    assert saved[1]["video"] == ""
    fields, expected = tool.read_selection(selection)
    for row in expected:
        row["video"] = str(comparison.original.video)
    tool.load_labels(output, fields, expected)
    assert expected[1]["status"] == ""

    interact("uq")
    assert opened == [companion, later]
    _, saved = tool.read_rows(output)
    assert [row["status"] for row in saved] == ["no_fly", "unclear"]
    assert all(row["video"] == str(comparison.original.video) for row in saved)


def test_start_case_uses_gap_number_and_first_unlabeled_frame():
    rows = [
        dict(gap_id="primary-0033", frame="11"),
        dict(gap_id="primary-0157", frame="1586"),
        dict(gap_id="primary-0157", frame="1583", status="visible"),
        dict(gap_id="primary-0157", frame="1584"),
    ]
    assert tool.start_index(rows) == 0
    assert tool.start_index(rows, case=157) == 3
    assert tool.start_index(rows, item=3) == 2  # Open this item even though it is already labeled.
    assert tool.start_index(rows, item=4) == 3
    for item in (0, 5):
        with pytest.raises(ValueError, match="outside the annotation sequence"):
            tool.start_index(rows, item=item)
    rows[1].update(status="visible")
    rows[3].update(status="unclear")
    assert tool.start_index(rows, case=157) == 2
    with pytest.raises(ValueError, match="Case 2 is not"):
        tool.start_index(rows, case=2)
