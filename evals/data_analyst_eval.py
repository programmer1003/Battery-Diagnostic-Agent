"""Data Analyst evaluation on the generated CSV scenarios. No LLM.

    python evals/make_fixtures.py         # creates the CSVs
    python evals/data_analyst_eval.py

For each scenario it compares the analyst's candidate entries with the expected
ones, and reports what the old single window-MSE rule (>= 0.65) would have said.
Writes evals/results/data_analyst_eval.md.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

import pandas as pd
import torch

from data_analyst import analyze
from make_fixtures import SCENARIOS
from tf_gdc import TF_GDC

FIXTURES = ROOT / "evals" / "fixtures"
CASES = {
    "fault_battery": {"expected": ["P3102", "P3201", "\u70ed\u5931\u63a7\u9884\u8b66"], "desc": "voltage sag to 2.5 V and temperature jump to 55 C in the last 20 s"},
    "healthy_battery": {"expected": [], "desc": "stable operation, very low noise"},
    **SCENARIOS,
}


def main() -> None:
    model = TF_GDC(win_size=512, input_c=3, patch_size=16)
    model.load_state_dict(torch.load(ROOT / "best_model.pth", map_location="cpu"))
    model.eval()
    threshold = float(os.getenv("TFGDC_SCORE_THRESHOLD", "20"))

    rows, normal_peaks, abnormal_peaks = [], [], []
    for name, case in CASES.items():
        folder = FIXTURES if name in ("fault_battery", "healthy_battery") else FIXTURES / "scenarios"
        evidence = analyze(pd.read_csv(folder / f"{name}.csv"), model, "cpu", score_threshold=threshold)
        expected = case["expected"]
        peak = max(evidence.tfgdc["scores"].values())
        (abnormal_peaks if evidence.status == "abnormal" or expected else normal_peaks).append(peak)
        legacy = evidence.tfgdc["legacy_mse_abnormal"]
        rows.append({
            "name": name,
            "fault": bool(expected) or name == "current_spike",
            "expected": expected,
            "got": evidence.candidate_entries,
            "status": evidence.status,
            "exact": sorted(evidence.candidate_entries) == sorted(expected),
            "scores": evidence.tfgdc["scores"],
            "mse": evidence.tfgdc["window_mse"],
            "legacy": legacy,
        })

    n = len(rows)
    detect = sum((r["status"] == "abnormal") == r["fault"] for r in rows)
    legacy = sum(r["legacy"] == r["fault"] for r in rows)
    exact = sum(r["exact"] for r in rows)
    lines = [
        f"# Data Analyst eval ({n} CSV scenarios, TF-GDC score threshold {threshold:g})",
        "",
        "Synthetic, seeded scenarios from `evals/make_fixtures.py`. `current_spike` is a real anomaly",
        "that crosses no manual threshold, so the right answer is \"abnormal, no fault code\".",
        "",
        "| metric | old: window MSE >= 0.65 | new: TF-GDC local score + manual rules |",
        "|---|---|---|",
        f"| anomaly detection accuracy | {legacy}/{n} | {detect}/{n} |",
        f"| exact fault-entry mapping | not available | {exact}/{n} |",
        "",
        f"TF-GDC peak score: normal max {max(normal_peaks):.1f}, abnormal min {min(abnormal_peaks):.1f}.",
        "",
        "| scenario | expected | analyst | window MSE (old verdict) | TF-GDC scores V / I / T |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        s = r["scores"]
        old = "abnormal" if r["legacy"] else "normal"
        lines.append(f"| {r['name']} | {', '.join(r['expected']) or '-'} | {', '.join(r['got']) or r['status']} "
                     f"| {r['mse']} ({old}) | {s['voltage']} / {s['current']} / {s['temperature']} |")
    out = ROOT / "evals" / "results" / "data_analyst_eval.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()