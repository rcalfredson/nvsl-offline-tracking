"""Evaluate a temporal second pass over frozen detector proposals on labeled gaps."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
import math
from pathlib import Path

import cv2
import numpy as np

from learned_center_pilot import (MODEL_VERSION, build_model, image_tensor, init_torch,
                                  measurement_frames, pixel_crops, read_targets, target_key)
from nvsl_offline.pipeline import create_run, csv_write
from nvsl_offline.recording import identity, json_write
from nvsl_offline.replay import Comparison, FrameReader
from nvsl_offline.temporal_centers import Proposal, link_proposals, supported_anchor


INPUT_FIELDS = ("companion", "fly", "frame")
HEAT_COST = .35
ACCURACY_RADIUS_PX = 10.


class CachedFrameReader(FrameReader):
    def __init__(self, path):
        super().__init__(path)
        self.cached_read = lru_cache(maxsize=20)(super().read)

    def read(self, index):
        return self.cached_read(index)

    def close(self):
        self.cached_read.cache_clear()
        super().close()


def gap_windows(comparison, slot, frames, window_radius, max_full_gap):
    finite = np.flatnonzero(np.isfinite(comparison.variant.arrays["x"][slot]))
    windows = []
    for frame in sorted(frames):
        i = finite.searchsorted(frame)
        start = int(finite[i-1])+1 if i else 0
        stop = int(finite[i]) if i<len(finite) else comparison.nframes
        if stop-start > max_full_gap:
            start, stop = max(start,frame-window_radius), min(stop,frame+window_radius+1)
        if windows and start <= windows[-1][1]:
            previous_start, previous_stop = windows.pop()
            start, stop = previous_start, max(stop, previous_stop)
        windows.append((start,stop))
    return windows


def expand_windows(labels, args):
    expanded, windows = [], []
    order = sorted(labels, key=lambda key: (labels[key].row["companion"],key[1],key[2]))
    for companion, group in groupby(order,key=lambda key: labels[key].row["companion"]):
        comparison = Comparison.load(companion)
        measurements = measurement_frames(comparison)
        for slot, slot_keys in groupby(group,key=lambda key:key[1]):
            track = comparison.variant.arrays
            support = measurements[slot]
            for start,stop in gap_windows(comparison,slot,[key[2] for key in slot_keys],
                                           args.window_radius,args.max_full_gap):
                offline = {int(i): (float(track["x"][slot,i]),float(track["y"][slot,i]))
                           for i in support[np.searchsorted(support,start-13):np.searchsorted(support,stop+13)]}
                before = supported_anchor(offline,start,-1,max_step=args.max_step)
                after = supported_anchor(offline,stop-1,1,max_step=args.max_step)
                windows.append((str(comparison.original.video),slot,start,stop,before,after))
                expanded.extend(dict(companion=companion,fly=slot,frame=f) for f in range(start,stop))
    return expanded, windows


def proposals(heat, roi):
    if not np.isfinite(heat).all():
        raise ValueError("The detector returned a nonfinite heatmap")
    y, x = np.unravel_index(heat.argmax(), heat.shape)
    left, top, _, _ = roi
    result = [Proposal((int(x) + left, int(y) + top), 1., 0.)]
    yy, xx = np.ogrid[:heat.shape[0], :heat.shape[1]]
    outside = (xx - x)**2 + (yy - y)**2 > 20**2
    if outside.any():
        rival = np.where(outside, heat, -np.inf)
        ry, rx = np.unravel_index(rival.argmax(), rival.shape)
        margin = float(heat[y, x] - rival[ry, rx])
        result.append(Proposal((int(rx) + left, int(ry) + top), math.exp(-margin), HEAT_COST * margin))
    return result


def classify_center(position, target):
    if position is None:
        return None, "abstained"
    if target.truth is None:
        return None, target.status
    error = math.dist(position, target.truth)
    return error, "correct" if error <= ACCURACY_RADIUS_PX else "wrong_center"

def evaluate(args, torch):
    labels, inputs = {}, []
    for batch in args.batch:
        selection, annotation = map(Path,batch)
        inputs.append(dict(selection=identity(selection,content_hash=True),
                           labels=identity(annotation,content_hash=True)))
        targets,_ = read_targets(selection,annotation)
        for target in targets:
            if target.split == args.split and target.offline is None:
                key = target_key(target.row)
                if not target.status or key in labels:
                    raise ValueError(f"Missing or duplicate annotation at {key}")
                labels[key] = target
    if not labels:
        raise ValueError("No labeled offline gaps selected")

    state = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if state["version"] != MODEL_VERSION:
        raise ValueError("Checkpoint version does not match this pilot")
    offsets = state.get("anchor_offsets",(0,) if state.get("gap_context") else ())
    options = dict(context_step=state.get("context_step",0),anchor_offsets=offsets,
                   background_residual=state.get("background_residual",False))
    model = build_model(torch,**options)
    model.load_state_dict(state["state"])
    model.eval()

    expanded, windows = expand_windows(labels,args)
    out = create_run(args.output)
    csv_write(out/"expanded-selection.csv",expanded,INPUT_FIELDS)
    targets,sources = read_targets(out/"expanded-selection.csv",anchor_offsets=offsets,
                                   background_residual=options["background_residual"])
    print(f"Scoring {len(targets)} frames in {len(windows)} windows for {len(labels)} labels",flush=True)
    predictions = {}
    with torch.inference_mode():
        for target,pixels in pixel_crops(targets,**options,clip_residual=state.get("clip_residual",True),
                                         reader_factory=CachedFrameReader):
            if target.offline is not None:
                raise ValueError(f"Expanded window contains a saved offline center: {target_key(target.row)}")
            heat, logit = model(image_tensor(torch, pixels))
            if not torch.isfinite(logit):
                raise ValueError(f"Nonfinite localizability score at {target_key(target.row)}")
            predictions[target_key(target.row)] = (float(logit.sigmoid()), proposals(heat.numpy(), target.roi))
            if len(predictions)%250 == 0:
                print(f"Scored {len(predictions)}/{len(targets)} frames",flush=True)

    output, summary = [], defaultdict(Counter)
    for video,slot,start,stop,before,after in windows:
        frames = list(range(start,stop))
        values = [predictions[video,slot,frame] for frame in frames]
        eligible = [peaks if score >= args.cutoff else [] for score,peaks in values]
        linked = link_proposals(frames,eligible,before=before,after=after,
                                max_step=args.max_step,speed_cost=args.speed_cost)
        for frame, (score,peaks), chosen in zip(frames,values,linked,strict=True):
            target = labels.get((video,slot,frame))
            baseline = peaks[0].center if score >= args.cutoff else None
            center = peaks[chosen].center if chosen is not None else None
            alternate = peaks[1] if len(peaks) > 1 else None
            row = dict(video=video,fly=slot,frame=frame,window_start=start,window_stop=stop,
                       before_anchor=before[0] if before else None,after_anchor=after[0] if after else None,
                       score=score,rival_relative_heat=alternate.relative_heat if alternate else None,
                       temporal_choice=("abstain" if chosen is None else "top" if chosen==0 else "alternate"),
                       manual_status=target.status if target else "",
                       category=target.row.get("category","") if target else "")
            for name, position in (("top",peaks[0].center),("alternate",alternate.center if alternate else None),
                                   ("cutoff",baseline),("temporal",center),("manual",target.truth if target else None)):
                row[f"{name}_x"],row[f"{name}_y"] = position if position else (None,None)
            if target:
                outcomes = []
                for name,position in (("cutoff",baseline),("temporal",center)):
                    error, outcome = classify_center(position, target)
                    row[f"{name}_error_px"],row[f"{name}_outcome"] = error,outcome
                    outcomes.append(outcome)
                for key in dict.fromkeys(("all", row["category"] or "uncategorized")):
                    summary[key][f"{outcomes[0]}_to_{outcomes[1]}"] += 1
            else:
                row.update(cutoff_error_px=None,cutoff_outcome="",temporal_error_px=None,temporal_outcome="")
            output.append(row)
    csv_write(out/"frame-review.csv",output,list(output[0]))
    json_write(out/"summary.json",dict(checkpoint=identity(args.checkpoint,content_hash=True),
        inputs=inputs,sources=sources,cutoff=args.cutoff,split=args.split,
        window_radius=args.window_radius,max_full_gap=args.max_full_gap,
        max_step=args.max_step,speed_cost=args.speed_cost,heat_cost=HEAT_COST,
        accuracy_radius_px=ACCURACY_RADIUS_PX,labeled=len(labels),transitions=summary))
    print(f"Transitions on {len(labels)} labeled gaps: {dict(summary['all'])}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--batch",nargs=2,action="append",required=True,metavar=("SELECTION","LABELS"))
    parser.add_argument("--cutoff",type=float,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--split",choices=("train","validation","evaluation"),default="evaluation")
    parser.add_argument("--window-radius",type=int,default=12)
    parser.add_argument("--max-full-gap",type=int,default=180)
    parser.add_argument("--max-step",type=float,default=25.)
    parser.add_argument("--speed-cost",type=float,default=.004,
                        help="Penalty for squared travel speed, weighted by elapsed frames")
    parser.add_argument("--threads",type=int,default=4)
    args = parser.parse_args()
    if not 0<=args.cutoff<=1 or min(args.threads,args.window_radius,args.max_full_gap)<1 or not (
        math.isfinite(args.max_step) and args.max_step>0
        and math.isfinite(args.speed_cost) and args.speed_cost>=0
    ):
        parser.error("Use a cutoff in [0, 1], positive window sizes, step size, and thread count")
    try:
        evaluate(args,init_torch(args.threads,seed=7))
    except (ValueError,OSError,cv2.error) as exc:
        parser.exit(2,f"error: {exc}\n")


if __name__ == "__main__":
    main()
