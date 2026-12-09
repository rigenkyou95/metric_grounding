"""Tests of the E-A2 selection rule and the E-A3 decision rule (scripts/run_e_a2_e_a3_eval.py)."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "run_e_a2_e_a3_eval", Path(__file__).resolve().parents[1] / "scripts" / "run_e_a2_e_a3_eval.py")
ev = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ev)


def a2_row(cfg, err, valid=1, date="2011_09_26", drive="d1", speed=5.0, t=10):
    return {"config_id": cfg, "valid": valid, "err_pitch_deg": err, "err_roll_deg": 0.0,
            "date": date, "drive": drive, "o2_ok": 1, "speed": speed, "frame_t": f"{t:010d}",
            "t_norm": 0.5, "o2_H": 1.65, "oxts_dist_m": 0.825}


class TestSelection(unittest.TestCase):
    def test_stratum(self):
        rows = [a2_row("a", 0.1, speed=1.0), a2_row("a", 0.1, t=3), a2_row("a", 0.1)]
        rows.append(dict(a2_row("a", 0.1), o2_ok=0))
        self.assertEqual(len(ev.stratum(rows, 5)), 1)

    def test_stats_and_translation(self):
        rows = [a2_row("a", e) for e in (-0.2, 0.1, 0.3)] + [a2_row("a", 0.0, valid=0)]
        s = ev.a2_stats(rows)
        self.assertEqual((s["frames"], s["valid"]), (4, 3))
        self.assertAlmostEqual(s["coverage"], 0.75)
        self.assertAlmostEqual(s["pitch_median_abs"], 0.2)
        self.assertAlmostEqual(s["pitch_median"], 0.1)
        self.assertAlmostEqual(s["translation_prior_1.65"]["median_ratio"], 1.0)

    def test_select_rule(self):
        per = {"a": {"frames": 10, "coverage": 0.99, "pitch_median_abs": 0.30,
                     "max_date_abs_bias": 0.05},
               "b": {"frames": 10, "coverage": 0.90, "pitch_median_abs": 0.10,
                     "max_date_abs_bias": 0.01},      # not eligible (coverage)
               "c": {"frames": 10, "coverage": 0.96, "pitch_median_abs": 0.205,
                     "max_date_abs_bias": 0.10},
               "d": {"frames": 10, "coverage": 0.97, "pitch_median_abs": 0.20,
                     "max_date_abs_bias": 0.12},
               "e": {"frames": 10, "coverage": 0.99, "pitch_median_abs": 0.212,
                     "max_date_abs_bias": 0.00}}     # outside the 0.01 tie band
        chosen, info = ev.select_config(per, ["a", "b", "c", "d", "e"])
        self.assertEqual(chosen, "c")                  # tie band {c, d}: smaller date bias
        self.assertEqual(sorted(info["tied"]), ["c", "d"])
        per["c"]["max_date_abs_bias"] = 0.12
        chosen, _ = ev.select_config(per, ["a", "b", "c", "d", "e"])
        self.assertEqual(chosen, "d")                  # equal bias: larger coverage
        chosen, _ = ev.select_config({"b": per["b"]}, ["b"])
        self.assertIsNone(chosen)


class TestRule(unittest.TestCase):
    def rows(self, scale, affine, drives=None):
        out = []
        for i, (s, a) in enumerate(zip(scale, affine)):
            r = {"drive": (drives or ["d"] * len(scale))[i], "date": "2011_09_26"}
            for rule, (sr, ar) in ev.RULE_PAIRS.items():
                r[f"monodepth2_all_heldout_{rule}_{sr}_AbsRel"] = s
                r[f"monodepth2_all_heldout_{rule}_{ar}_AbsRel"] = a
                r[f"monodepth2_all_heldout_{rule}_{ar}_failed_frac"] = 0.0
            out.append(r)
        return out

    def test_verdicts(self):
        v = ev.rule_verdict(self.rows([0.10] * 10, [0.085] * 10), "monodepth2", "all_heldout",
                            "E-A3a", None)
        self.assertEqual(v["verdict"], "affine needed")
        self.assertAlmostEqual(v["relative_improvement"], 0.15)
        v = ev.rule_verdict(self.rows([0.10] * 10, [0.098] * 10), "monodepth2", "all_heldout",
                            "E-A3a", None)
        self.assertEqual(v["verdict"], "affine not needed")
        v = ev.rule_verdict(self.rows([0.10] * 10, [0.11] * 10), "monodepth2", "all_heldout",
                            "E-A3b", None)
        self.assertEqual(v["verdict"], "affine not needed")
        # 15 % mean improvement but affine wins only 5 / 10 frames -> inconclusive
        s = [0.10] * 5 + [0.30] * 5
        a = [0.11] * 5 + [0.21] * 5
        v = ev.rule_verdict(self.rows(s, a), "monodepth2", "all_heldout", "E-A3a", None)
        self.assertAlmostEqual(v["affine_win_frac"], 0.5)
        self.assertEqual(v["verdict"], "inconclusive")

    def test_frames_need_all_four_rows(self):
        rows = self.rows([0.1, 0.1], [0.08, 0.08])
        del rows[1]["monodepth2_all_heldout_E-A3b_m4s_affine_AbsRel"]
        v = ev.rule_verdict(rows, "monodepth2", "all_heldout", "E-A3a", None)
        self.assertEqual(v["frames"], 1)

    def test_bootstrap_runs(self):
        rows = self.rows(list(np.linspace(0.1, 0.2, 8)), list(np.linspace(0.09, 0.17, 8)),
                         drives=["a", "a", "b", "b", "c", "c", "d", "d"])
        v = ev.rule_verdict(rows, "monodepth2", "all_heldout", "E-A3a",
                            {"resamples": 200, "seed": 1})
        self.assertLessEqual(v["ci_relative_improvement"]["lo"], v["relative_improvement"])
        self.assertGreaterEqual(v["ci_relative_improvement"]["hi"], v["relative_improvement"])


if __name__ == "__main__":
    unittest.main()
