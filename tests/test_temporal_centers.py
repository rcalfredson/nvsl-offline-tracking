from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nvsl_offline.temporal_centers import Proposal, link_proposals, supported_anchor


def peak(x, y=0, cost=0.):
    return Proposal((x, y), 1., cost)


def test_coherent_alternate_beats_a_jump_to_a_persistent_distractor():
    frames = list(range(1, 6))
    proposals = [[peak(2*f), peak(110, cost=.2)] for f in frames]
    for i in (1, 2, 3):
        proposals[i].reverse()
    assert link_proposals(frames, proposals, before=(0,(0,0)), after=(6,(12,0))) == [
        0, 1, 1, 1, 0,
    ]


def test_unsupported_offline_anchor_and_unreachable_peaks_are_rejected():
    offline = {319:(43,60),320:(44,60),321:(45,61),322:(175,94),
               329:(60,60),330:(65,60),332:(73,59)}
    before = supported_anchor(offline,323,-1)
    after = supported_anchor(offline,328,1)
    assert before == (321,(45,61))
    assert after == (329,(60,60))
    assert link_proposals([323,324,325,326,327,328], [
        [peak(292,189),peak(50,60,cost=.3)], *([[peak(177,93),peak(290,190)]]*5)
    ], before=before,after=after) == [1, None, None, None, None, None]


def test_skip_keeps_elapsed_time_and_unanchored_path_uses_top_only():
    frames = [1,2,3]
    assert link_proposals(frames, [[peak(10)], [], [peak(40)]],
                          before=(0,(0,0)), skip_cost=4) == [0,None,0]
    assert link_proposals(frames, [[peak(1),peak(90)], [peak(2),peak(91)], [peak(3),peak(92)]]) == [0,0,0]
    with pytest.raises(ValueError, match="consecutive"):
        link_proposals([1,3], [[peak(1)], [peak(3)]])


@pytest.fixture
def evaluator(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate_temporal_centers

    return evaluate_temporal_centers


def test_proposals_allow_a_crop_with_only_one_possible_peak(evaluator):
    heat = np.zeros((9, 9), dtype=np.float32)
    heat[4, 3] = 2
    assert evaluator.proposals(heat, (20, 30, 29, 39)) == [peak(23, 34)]
    heat[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite heatmap"):
        evaluator.proposals(heat, (20, 30, 29, 39))


def test_labeled_windows_merge_and_do_not_cross_offline_centers(evaluator):
    track = np.full((1, 24), np.nan)
    track[0, [0, 15, 20]] = 1
    comparison = SimpleNamespace(variant=SimpleNamespace(arrays={"x": track}), nframes=24)
    assert evaluator.gap_windows(comparison, 0, [4, 7, 18], window_radius=2, max_full_gap=5) == [
        (2, 10), (16, 20),
    ]
