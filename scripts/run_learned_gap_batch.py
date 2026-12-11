"""Score eligible classical gaps and save per-recording proposal sidecars."""

import argparse
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np

from learned_center_pilot import CachedFrameReader, audited_background, measurement_frames
from nvsl_offline.avi_recovery import AviDecodeGap, recovered_frames
from nvsl_offline.pipeline import assert_sources, producer
from nvsl_offline.recording import identity, json_write
from nvsl_offline.replay import Comparison
from nvsl_offline.video import VideoInfo
from pilot_learned_gap_fills import (
    POLICY, PREDICTION_FIELDS, code_sources, eligible_gap_pools, load_frozen_detector, read_csv, score_case,
)


MAX_GAP_LENGTH = 45


class RecoveryReader:
    """Cache intact frames in their original numbering during the audited AVI decode."""

    def __init__(self, comp, gap, *, maxsize=64):
        info = VideoInfo(comp.width, comp.height, comp.fps, comp.nframes)
        self.stream = recovered_frames(comp.original.video, info, AviDecodeGap(**gap))
        self.cache = OrderedDict()
        self.maxsize = maxsize

    def read(self, index):
        if index not in self.cache:
            if self.cache and index < next(reversed(self.cache)):
                raise ValueError(f"Cannot recover saved frame {index} in the audited AVI")
            for frame, image in self.stream:
                self.cache[frame] = image
                if len(self.cache) > self.maxsize:
                    self.cache.popitem(last=False)
                if frame >= index:
                    break
        if index not in self.cache:
            raise ValueError(f"Cannot recover saved frame {index} in the audited AVI")
        return self.cache[index]

    def close(self):
        self.stream.close()


class SharedReader:
    """Let successive gaps reuse the recording decoder and its frame cache."""

    def __init__(self, reader, timings):
        self.reader = reader
        self.timings = timings

    def read(self, index):
        if self.timings is None:
            return self.reader.read(index)
        started = monotonic()
        frame = self.reader.read(index)
        self.timings["frame_read_seconds"] += monotonic() - started
        return frame

    def close(self):
        pass


def freeze(inventory, checkpoint, policy):
    recordings = {}
    for row in read_csv(inventory):
        video = str(Path(row["video"]).resolve())
        companion = str(Path(row["companion"]).resolve(strict=True))
        if recordings.setdefault(video, companion) != companion:
            raise ValueError(f"Multiple classical companions for {video}")
    if not recordings:
        raise ValueError("The recording inventory is empty")
    scripts = code_sources()
    scripts.pop("annotate_benchmark.py")  # Interactive labeling can evolve independently of this batch.
    scripts[Path(__file__).name] = identity(Path(__file__), content_hash=True)
    return dict(
        policy=policy, inventory=identity(inventory, content_hash=True),
        checkpoint=identity(checkpoint, content_hash=True),
        scripts=scripts,
        recordings=[dict(id=f"{i:04d}", video=video, companion=identity(Path(recordings[video])))
                    for i, video in enumerate(sorted(recordings), 1)],
    )


def initialize(checkpoint, threads, device):
    global detector
    cv2.setNumThreads(1)
    detector = load_frozen_detector(checkpoint, threads, device)


def score_recording(job, output, policy, minimum, length_labels, device, profile, fly):
    start_time = monotonic()
    torch, model, options = detector
    offline = job["companion"]
    assert_sources(dict(companion=offline))
    companion = offline["path"]
    comp = Comparison.load(companion)
    if str(comp.original.video) != job["video"]:
        raise ValueError("Classical companion belongs to a different recording")
    background, background_source = audited_background(comp)
    sources = dict(**comp.original.sources(), offline=identity(Path(companion), content_hash=True),
                   background=identity(Path(background_source["path"]), content_hash=True))
    if sources["background"]["sha256"] != background_source["sha256"]:
        raise ValueError("Background changed since it was audited")
    primary, comparison = eligible_gap_pools(comp.variant.raw, policy=policy, minimum=minimum)
    if fly is not None:
        comp.crop(fly)
    gaps = sorted((gap for gap in primary + comparison if fly is None or gap[0] == fly),
                  key=lambda gap: (gap[1], gap[0]))
    measurements = measurement_frames(comp)
    recovery = comp.variant.raw["tracking_metadata"].get("decode_gap")
    # Overlapping gaps in different slots can revisit frames behind the latest anchor.
    maxsize = max(64, policy["comparison_cap"] + 2 * policy["anchor_radius_frames"])
    reader = (RecoveryReader(comp, recovery, maxsize=maxsize) if recovery else
              CachedFrameReader(comp.original.video, maxsize=maxsize)) if gaps else None
    timings = dict(inference_seconds=0.0, inference_frames=0, frame_read_seconds=0.0) if profile else None
    shared = SharedReader(reader, timings) if reader is not None else None
    counts = {slot: Counter(total_frames=comp.nframes, offline_missing=int(np.count_nonzero(
        ~(np.isfinite(x) & np.isfinite(y))))) for slot, (x, y) in
        enumerate(zip(comp.variant.arrays["x"], comp.variant.arrays["y"], strict=True))}
    by_length = {label: Counter() for label in length_labels.values()}
    try:
        with TemporaryDirectory(prefix=f".{job['id']}-", dir=output) as name:
            temporary = Path(name)
            review = temporary / "proposals.csv"
            with review.open("x", newline="") as stream, torch.inference_mode():
                writer = csv.DictWriter(stream, fieldnames=PREDICTION_FIELDS)
                writer.writeheader()
                for draw, (slot, start, stop) in enumerate(gaps, 1):
                    short = stop-start <= policy["primary_cap"]
                    draw_row = dict(batch="primary" if short else "comparison", draw=draw,
                                    video=job["video"], companion=companion, fly=slot,
                                    start=start, stop_exclusive=stop)
                    rows = score_case(draw_row, comp, torch, model, background, options,
                                      measurements=measurements, reader_factory=lambda path: shared,
                                      policy=policy, device=device, timings=timings)
                    writer.writerows(rows)
                    decisions = Counter(row["decision"] for row in rows)
                    released = decisions["released_for_evaluation"]
                    totals = by_length[length_labels[short]]
                    totals.update(decisions)
                    totals.update(gaps=1, gaps_with_proposals=int(released > 0),
                                  fully_proposed_gaps=int(released == stop-start))
                    counts[slot].update(decisions)
            assert_sources(sources)
            for values in counts.values():
                values["remaining_if_proposed_applied"] = values["offline_missing"] - values["released_for_evaluation"]
            result = dict(id=job["id"], video=job["video"], sources=sources, slots=counts,
                          by_length=by_length, seconds=monotonic()-start_time)
            if timings is not None:
                result["timings"] = timings
            json_write(temporary / "summary.json", result)
            temporary.rename(output / job["id"])
            return result
    finally:
        if reader is not None:
            reader.close()


def write_status(output, total, completed, failures, length_labels):
    frames, slots = Counter(), Counter()
    by_length = {label: Counter() for label in length_labels.values()}
    for result in completed.values():
        for values in result["slots"].values():
            slots.update(values)
        for length, values in result["by_length"].items():
            by_length[length].update(values)
    for length in by_length.values():
        frames.update(length)
    payload = dict(recordings=total, complete=len(completed), failed=len(failures),
                   pending=total-len(completed)-len(failures), processed=frames, slots=slots,
                   by_length=by_length, failures=failures)
    temporary = output / ".status.json.partial"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, output / "status.json")


def run(args):
    minimum, maximum = args.gap_range
    policy = dict(POLICY, comparison_cap=maximum)
    cap = policy["primary_cap"]
    length_labels = {}
    if minimum <= cap:
        length_labels[True] = f"{minimum}-{min(maximum, cap)}"
    if maximum > cap:
        length_labels[False] = f"{max(minimum, cap + 1)}-{maximum}"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"A batch already holds the lock for {output}") from exc
        plan_path = output / "plan.json"
        runtime = producer()
        plan = dict(freeze(args.inventory, args.checkpoint, policy), package_sha256=runtime["package_sha256"],
                    gap_range=[minimum, maximum], device=args.device, workers=args.workers,
                    threads=args.threads, profile=args.profile)
        if args.fly is not None:
            plan["fly"] = args.fly
        if plan_path.exists():
            if json.loads(plan_path.read_text())["inputs"] != plan:
                raise ValueError("Batch inputs changed. Choose a fresh output directory.")
        else:
            json_write(plan_path, dict(inputs=plan, producer=runtime))
        recordings = output / "recordings"
        recordings.mkdir(exist_ok=True)
        jobs, completed = [], {}
        for job in plan["recordings"]:
            directory = recordings / job["id"]
            if directory.exists():
                result = json.loads((directory / "summary.json").read_text())
                if result["id"] != job["id"] or result["video"] != job["video"] or not (directory / "proposals.csv").is_file():
                    raise ValueError(f"Invalid completed recording {directory}")
                completed[job["id"]] = result
            else:
                jobs.append(job)
        total = len(plan["recordings"])
        failures = {}
        write_status(output, total, completed, failures, length_labels)
        print(f"{total} recordings, {len(completed)} already complete. Starting {args.workers} workers.", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize,
                                 initargs=(plan["checkpoint"]["path"], args.threads, args.device)) as pool:
            submitted = {pool.submit(score_recording, job, recordings, policy, minimum, length_labels,
                                     args.device, args.profile, args.fly): job for job in jobs}
            for future in as_completed(submitted):
                job = submitted[future]
                try:
                    completed[job["id"]] = future.result()
                    outcome = "complete"
                except Exception as exc:
                    failures[job["id"]] = dict(video=job["video"], error=f"{type(exc).__name__}: {exc}")
                    outcome = failures[job["id"]]["error"]
                write_status(output, total, completed, failures, length_labels)
                print(f"{len(completed)}/{total} complete | {Path(job['video']).name} | {outcome}", flush=True)
        if failures:
            raise ValueError(f"{len(failures)} recordings failed. See status.json and rerun to retry them.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="Output directory. Reuse it with the same inputs to resume.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2, help="Torch CPU threads per worker")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gap-range", type=int, nargs=2, metavar=("MIN", "MAX"), default=(1, 15),
                        help="Inclusive gap-length range in frames (default: 1 15)")
    parser.add_argument("--fly", type=int, choices=range(4),
                        help="Score only this physical fly slot (default: all slots)")
    parser.add_argument("--profile", action="store_true",
                        help="Record frame read and inference time per recording")
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1:
        parser.error("--workers and --threads must be positive")
    if not 1 <= args.gap_range[0] <= args.gap_range[1] <= MAX_GAP_LENGTH:
        parser.error(f"--gap-range must satisfy 1 <= MIN <= MAX <= {MAX_GAP_LENGTH}")
    try:
        run(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
