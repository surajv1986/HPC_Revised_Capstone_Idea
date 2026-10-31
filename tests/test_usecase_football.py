"""Tests for the football Expected Threat use case (no download, no binary needed)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "usecase" / "football"))
from football_xt import GRIDS, actions, transition_model, xt_added, xt_series, zone_of


def event(kind, location, **extra):
    return {"type": {"name": kind}, "location": location, "player": {"name": extra.pop("player", "P")},
            "team": {"name": "T"}, **extra}


EVENTS = [
    event("Pass", [10, 40], **{"pass": {"end_location": [70, 40]}}),                         # completed
    event("Pass", [70, 40], **{"pass": {"end_location": [110, 40], "outcome": {"name": "Incomplete"}}}),
    event("Carry", [70, 40], player="Q", carry={"end_location": [112, 38]}),
    event("Shot", [112, 38], shot={"statsbomb_xg": 0.4, "type": {"name": "Open Play"}}),
    event("Shot", [108, 40], shot={"statsbomb_xg": 0.76, "type": {"name": "Penalty"}}),      # excluded
    event("Dispossessed", [112, 38]),
    {"type": {"name": "Half Start"}},                                                        # no location
]


class FootballTests(unittest.TestCase):
    def test_grids_match_the_abstract_sizes(self):
        self.assertEqual({n: nx * ny for n, (nx, ny) in GRIDS.items()}, {n: n for n in (256, 512, 1024, 2048)})

    def test_zones_cover_the_pitch_including_edges(self):
        np.testing.assert_array_equal(zone_of([[0, 0], [120, 80], [60, 40]], 16, 16), [0, 255, 8 * 16 + 8])

    def test_actions_split_moves_failures_and_non_penalty_shots(self):
        acts = actions(EVENTS)
        self.assertEqual(len(acts["moves"]), 2)
        self.assertEqual(len(acts["failed"]), 2)
        self.assertEqual(acts["shots"], [([112, 38], 0.4)])

    def test_transition_rows_are_probabilities(self):
        m, reward, stats = transition_model(actions(EVENTS), 16, 16)
        self.assertEqual(m.shape, (256, 256))
        self.assertTrue(np.all(m.sum(axis=1) <= 1 + 1e-12))
        box = zone_of([[112, 38]], 16, 16)[0]
        self.assertAlmostEqual(reward[box], 0.5 * 0.4)        # one shot and one dispossession in that zone
        self.assertEqual(stats["shots"], 1)

    def test_doubling_equals_the_explicit_series(self):
        rng = np.random.default_rng(1)
        m = rng.random((6, 6))
        m *= 0.9 / m.sum(axis=1, keepdims=True)
        expected = sum(np.linalg.matrix_power(m, k) for k in range(8))
        calls = []
        result = xt_series(m, 3, lambda a, b, tag: calls.append(tag) or a @ b)
        np.testing.assert_allclose(result, expected, rtol=1e-12)
        self.assertEqual(calls, ["PS1", "PP1", "PS2", "PP2", "PS3"])   # 2 * steps - 1 products

    def test_xt_added_ranks_players(self):
        acts = actions(EVENTS)
        xt = np.zeros(256)
        xt[zone_of([[112, 38]], 16, 16)[0]] = 0.3
        ranking = xt_added(acts, xt, 16, 16, 2)
        self.assertEqual(ranking[0]["player"], "Q")
        self.assertAlmostEqual(ranking[0]["xt_added"], 0.3)


if __name__ == "__main__":
    unittest.main()
