"""Link image-supported center proposals across one consecutive offline gap."""

from dataclasses import dataclass
from math import dist, inf


@dataclass(frozen=True)
class Proposal:
    center: tuple[float, float]
    relative_heat: float
    cost: float


def supported_anchor(offline, edge, direction, *, max_step=25., search=12):
    """Find a nearby offline center supported by the next measurement outward."""
    ordered = sorted(
        (frame for frame in offline if 0 < (frame - edge) * direction <= search + 1),
        reverse=direction < 0,
    )
    for first, second in zip(ordered, ordered[1:]):
        separation = abs(first - second)
        if (abs(first - edge) <= search and separation <= 3
                and dist(offline[first], offline[second]) <= max_step * separation):
            return first, offline[first]
    return None


def link_proposals(frames, proposals, *, before=None, after=None, max_step=25.,
                   skip_cost=1.5, motion_cost=.04, speed_cost=.004, max_skip=5):
    """Find a minimum-cost path, with paid skips and a limit on travel per frame.

    Return candidate indices or None for skipped frames. Connections across
    skipped frames use their full elapsed time. An all-blank path is always
    available. With no supported boundary, use only the top proposals.
    """
    if len(frames) != len(proposals) or any(b != a + 1 for a, b in zip(frames, frames[1:])):
        raise ValueError("Path linking requires consecutive frames and a proposal list for each frame")
    if not frames:
        return []
    if (before and before[0] >= frames[0]) or (after and after[0] <= frames[-1]):
        raise ValueError("Anchors must be outside the linked frames")

    def travel(start_frame, start, end_frame, end):
        elapsed = end_frame - start_frame
        distance = dist(start, end)
        if distance > max_step * elapsed:
            return inf
        return distance * motion_cost + speed_cost * distance**2 / elapsed

    costs, parents = [], []
    best = len(frames) * skip_cost
    last = None
    for i, (frame, items) in enumerate(zip(frames, proposals)):
        positions = items if before or after else items[:1]
        costs.append([])
        parents.append([])
        for k, proposal in enumerate(positions):
            approach = travel(*before, frame, proposal.center) if before else 0.
            exit_cost = travel(frame, proposal.center, *after) if after else 0.
            cost, parent = i * skip_cost + approach, None
            if approach < inf and exit_cost < inf:
                for j in range(max(0, i - max_skip - 1), i):
                    for h, previous_cost in enumerate(costs[j]):
                        delta = travel(frames[j], proposals[j][h].center, frame, proposal.center)
                        via = previous_cost + (i - j - 1) * skip_cost + delta
                        if via < cost:
                            cost, parent = via, (j, h)
            else:
                cost = inf
            cost += proposal.cost
            costs[i].append(cost)
            parents[i].append(parent)
            total = cost + (len(frames) - i - 1) * skip_cost + exit_cost
            if total < best:
                best, last = total, (i, k)

    result = [None] * len(frames)
    while last is not None:
        i, k = last
        result[i] = k
        last = parents[i][k]
    return result
