"""Decode the two intact sections of a verified H.264 AVI frame gap."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


@dataclass(frozen=True)
class AviDecodeGap:
    """Original zero-based saved-frame bounds, with an exclusive stop."""

    start: int
    stop: int
    resume_packet_pos: int
    video_sha256: str

    def expected_decoded_frames(self, nframes):
        if (any(type(v) is not int for v in (self.start, self.stop, self.resume_packet_pos))
                or not 0 < self.start < self.stop < nframes or self.resume_packet_pos <= 0):
            raise ValueError("Expected a nonempty interior frame gap and positive resume packet offset")
        if not isinstance(self.video_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", self.video_sha256):
            raise ValueError("Expected a lowercase SHA-256 for the damaged AVI")
        return nframes - (self.stop - self.start)


def _packets(path):
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
        "-show_streams", "-show_entries", "packet=pos,size,flags:stream=codec_name",
        "-of", "json", str(path),
    ]
    output = subprocess.run(command, capture_output=True, text=True)
    if output.returncode or output.stderr:
        raise ValueError(f"Cannot inspect AVI packets: {output.stderr.strip()}")
    result = json.loads(output.stdout)
    if [s["codec_name"] for s in result["streams"]] != ["h264"]:
        raise ValueError("Frame-gap recovery requires an H.264 AVI")
    return result["packets"]


def _decode_segment(path, info, start, count):
    # With closed IDR boundaries, every retained packet must produce one frame.
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
        "-threads", "4", "-f", "h264", "-i", str(path), "-map", "0:v:0",
        "-vsync", "0", "-pix_fmt", "bgr24", "-threads", "1",
        "-f", "rawvideo", "pipe:1",
    ]
    size = info.height * info.width * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            for index in range(start, start + count):
                raw = process.stdout.read(size)
                if len(raw) != size:
                    raise ValueError(f"Recovery decode is incomplete at saved frame {index}")
                yield index, np.frombuffer(raw, dtype=np.uint8).reshape(info.height, info.width, 3)
            if process.stdout.read(1) or process.wait() != 0:
                raise ValueError(f"Recovery segment failed or exceeded its {count} expected frames")
        finally:
            if process.poll() is None:
                process.kill()


def recovered_frames(path, info, gap):
    path = Path(path)
    if path.suffix.lower() != ".avi":
        raise ValueError("Frame-gap recovery requires an H.264 AVI")
    gap.expected_decoded_frames(info.header_frames)
    packets = _packets(path)
    suffix_count = info.header_frames - gap.stop
    split = len(packets) - suffix_count
    if not gap.start <= split <= gap.stop:
        raise ValueError("Too few packets outside the declared AVI gap")
    if int(packets[split]["pos"]) != gap.resume_packet_pos:
        raise ValueError("Resume packet offset or suffix length differs from the AVI gap plan")

    # Also require the first discarded packet to be an IDR. This makes the
    # prefix boundary independent of subsequent decoded/presentation order.
    with path.open("rb") as source:
        def payload(packet):
            source.seek(int(packet["pos"]))
            size = int(packet["size"])
            data = source.read(size)
            if len(data) != size:
                raise ValueError("Truncated packet in recovery segment")
            return data

        for packet in (packets[0], packets[gap.start], packets[split]):
            data = payload(packet)
            nal_types = {data[m.end()] & 31 for m in re.finditer(rb"\x00\x00\x01(?=.)", data, re.S)}
            if "K" not in packet["flags"] or not {5, 7, 8} <= nal_types:
                raise ValueError("AVI recovery boundaries must be independent H.264 IDR packets")

        for start, segment in ((0, packets[:gap.start]), (gap.stop, packets[split:])):
            with TemporaryDirectory(prefix="nvsl-avi-segment-") as temporary:
                bitstream = Path(temporary) / "segment.h264"
                with bitstream.open("wb") as output:
                    for packet in segment:
                        output.write(payload(packet))
                yield from _decode_segment(bitstream, info, start, len(segment))
