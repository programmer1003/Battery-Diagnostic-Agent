"""Data Analyst on the generated fixtures (python evals/make_fixtures.py).

Rule checks run without the model; the TF-GDC check needs best_model.pth.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "evals"))

from data_analyst import analyze  # noqa: E402
from make_fixtures import SCENARIOS  # noqa: E402

FIXTURES = ROOT / "evals" / "fixtures"
WEIGHTS = ROOT / "best_model.pth"


def load(name):
    path = FIXTURES / f"{name}.csv"
    if not path.exists():
        path = FIXTURES / "scenarios" / f"{name}.csv"
    return pd.read_csv(path)


@unittest.skipUnless((FIXTURES / "scenarios").exists(), "run evals/make_fixtures.py first")
class RuleMappingTests(unittest.TestCase):
    def test_each_scenario_maps_to_expected_entries(self):
        for name, spec in SCENARIOS.items():
            with self.subTest(name):
                self.assertEqual(sorted(analyze(load(name)).candidate_entries), sorted(spec["expected"]))

    def test_fault_fixture(self):
        result = analyze(load("fault_battery"))
        self.assertEqual(set(result.candidate_entries), {"P3102", "P3201", "\u70ed\u5931\u63a7\u9884\u8b66"})
        self.assertEqual(result.status, "abnormal")
        runaway = [f for f in result.findings if f.rule == "rapid_temperature_rise"][0]
        self.assertEqual(runaway.certainty, "suspected")

    def test_healthy_fixture_is_normal(self):
        self.assertEqual(analyze(load("healthy_battery")).status, "normal")

    def test_sensor_fault_is_not_reported_as_under_voltage(self):
        self.assertNotIn("P3102", analyze(load("sense_wire_open")).candidate_entries)

    def test_chemistry_override_changes_limits(self):
        frame = pd.DataFrame({"Time(s)": range(600), "Voltage(V)": np.full(600, 3.7),
                              "Current(A)": np.full(600, 1.0), "Temperature(C)": np.full(600, 25.0)})
        self.assertIn("P3101", analyze(frame, chemistry="LFP").candidate_entries)
        self.assertEqual(analyze(frame, chemistry="NCM").candidate_entries, [])

    def test_long_under_voltage_keeps_ncm_limits(self):
        # 400 of 600 samples below the NCM limit: the whole-record median looks like LFP.
        volt = np.concatenate([np.full(200, 3.7), np.full(400, 2.6)])
        frame = pd.DataFrame({"Time(s)": range(600), "Voltage(V)": volt,
                              "Current(A)": np.full(600, 1.0), "Temperature(C)": np.full(600, 25.0)})
        result = analyze(frame)
        self.assertEqual(result.chemistry, "NCM")
        self.assertEqual(result.candidate_entries, ["P3102"])
        self.assertEqual(result.chemistry_source, "inferred_ambiguous")
        self.assertEqual(result.findings[0].certainty, "suspected")
        self.assertTrue(any("NCM/LFP" in note for note in result.notes))

    def test_clear_chemistry_is_not_ambiguous(self):
        for volt, chemistry in ((3.28, "LFP"), (3.7, "NCM")):
            with self.subTest(chemistry):
                frame = pd.DataFrame({"Time(s)": range(600), "Voltage(V)": np.full(600, volt),
                                      "Current(A)": np.full(600, 1.0), "Temperature(C)": np.full(600, 25.0)})
                result = analyze(frame)
                self.assertEqual((result.chemistry, result.chemistry_source), (chemistry, "inferred"))
                self.assertEqual(result.notes, [])

    def test_missing_columns_is_invalid(self):
        self.assertEqual(analyze(pd.DataFrame({"a": [1.0, 2.0]})).status, "invalid")


@unittest.skipUnless(WEIGHTS.exists() and (FIXTURES / "scenarios").exists(), "needs best_model.pth and fixtures")
class TfGdcTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from tf_gdc import TF_GDC

        cls.model = TF_GDC(win_size=512, input_c=3, patch_size=16)
        cls.model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
        cls.model.eval()

    def test_pattern_only_anomaly_is_flagged_without_entry(self):
        result = analyze(load("current_spike"), self.model)
        self.assertEqual(result.status, "abnormal")
        self.assertTrue(any(f.rule == "tfgdc_pattern" and f.entry_id is None for f in result.findings))

    def test_normal_data_scores_below_threshold(self):
        for name in ("healthy_battery", "noisy_normal"):
            with self.subTest(name):
                result = analyze(load(name), self.model)
                self.assertEqual(result.tfgdc["flagged"], [])


if __name__ == "__main__":
    unittest.main()