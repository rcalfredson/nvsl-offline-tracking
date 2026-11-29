import pickle
import shutil
import subprocess

import numpy as np
import pytest

from nvsl_offline.avi_recovery import AviDecodeGap, _packets
from nvsl_offline.pipeline import audit, inspect, track
from nvsl_offline.recording import FIELDS, identity
from nvsl_offline.replay import compare
from nvsl_offline.video import frames
from test_baseline import recording


def test_h264_avi_gap_recovery_preserves_indices_and_timestamps(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is required for opt-in H.264 recovery")

    clean = recording(tmp_path, nframes=24)
    recovered = tmp_path / "recovery.avi"
    encoded = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(clean), "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-x264-params", "keyint=6:min-keyint=6:scenecut=0:repeat-headers=1",
        str(recovered),
    ], capture_output=True, text=True)
    if "Unknown encoder" in encoded.stderr:
        pytest.skip("FFmpeg build lacks libx264")
    assert encoded.returncode == 0, encoded.stderr

    expected = dict(frames(recovered))
    packets = _packets(recovered)
    # Leave both boundary IDRs readable and zero intermediate AVI chunks.
    start, stop = 6, 12
    chunk_start = int(packets[start + 1]["pos"]) - 8
    restart = int(packets[stop]["pos"])
    with recovered.open("r+b") as stream:
        stream.seek(chunk_start)
        stream.write(bytes(restart - 8 - chunk_start))
    for suffix in (".trx", ".data"):
        shutil.copyfile(clean.with_suffix(suffix), recovered.with_suffix(suffix))

    digest = identity(recovered, content_hash=True)["sha256"]
    gap = AviDecodeGap(start, stop, restart, digest)
    with pytest.raises(ValueError, match="SHA-256 differs"):
        audit(recovered, tmp_path/"wrong-sha", layout="large2",
              decode_gap=AviDecodeGap(start, stop, restart, "0" * 64))
    with pytest.raises(ValueError, match="Resume packet offset"):
        list(frames(recovered, decode_gap=AviDecodeGap(start, stop, restart + 1, digest)))
    with pytest.raises(ValueError, match="refusing partial output"):
        audit(recovered, tmp_path/"ordinary", layout="large2")

    decoded = dict(frames(recovered, decode_gap=gap))
    assert set(decoded) == set(expected) - set(range(start, stop))
    for i, frame in decoded.items():
        np.testing.assert_array_equal(frame, expected[i])

    out = tmp_path / "audit"
    manifest = audit(recovered, out, layout="large2", samples=24, decode_gap=gap)
    assert manifest["sample_indices"] == list(decoded)
    assert manifest["decoded_frames"] == len(decoded)
    with pytest.raises(ValueError, match="inside the audited decode gap"):
        inspect(out, tmp_path/"review", indices=[start], configs=[])
    output = tmp_path / "offline.trx"
    track(out, output)
    with output.open("rb") as stream:
        companion = pickle.load(stream)
    with clean.with_suffix(".trx").open("rb") as stream:
        original = pickle.load(stream)
    np.testing.assert_array_equal(companion["ts"], original["ts"])
    for field in FIELDS:
        assert companion[field].shape == original[field].shape
        assert np.isnan(companion[field][:, start:stop]).all()
    quality = companion["tracking_quality"]
    assert (quality["reason"][:, start:stop] == quality["reason_codes"]["undecodable_frame"]).all()
    assert companion["tracking_metadata"]["decode_gap"] == manifest["decode_gap"]
    with pytest.raises(ValueError, match="frame-aligned"):
        compare(output, snapshot=tmp_path/"overlay.png")
