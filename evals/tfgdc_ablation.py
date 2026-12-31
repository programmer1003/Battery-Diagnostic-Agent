"""TF-GDC ablation on seeded synthetic scenarios. No LLM.

    python evals/tfgdc_ablation.py [--seeds 10]

Question: what does TF-GDC add to the Data Analyst beyond the manual threshold rules,
and would a cheap reconstruction do as well?

Every detector shares the same rules and the same anomaly score (per-step squared
reconstruction error of the last 512 samples, smoothed over 16 samples, divided by
the channel's median error). Only the reconstruction differs:
  rules           manual thresholds only
  rules+tfgdc     TF-GDC (best_model.pth), deployed threshold 20
  rules+median    rolling median (15 samples) as the reconstruction
  rules+zscore    the window median as the reconstruction
Baseline thresholds are calibrated on the 9 dev fixtures with the rule used for
TF-GDC (geometric mean of the normal max and abnormal min peak), never on the test
scenarios. Test scenarios use seeds different from evals/make_fixtures.py and place
each anomaly at a random time inside the last 512 samples.
Writes evals/results/tfgdc_ablation.md and .json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

import numpy as np
import pandas as pd
import torch

from data_analyst import ROLL, WINDOW, analyze
from tf_gdc import TF_GDC

FIXTURES = ROOT / "evals" / "fixtures"
ROWS = 600
T = np.arange(ROWS, dtype=float)
TFGDC_THRESHOLD = 20.0
RUNAWAY = "\u70ed\u5931\u63a7\u9884\u8b66"


def base(rng, volt=3.7, current=10.0, temp=25.0, noise=(0.01, 0.1, 0.5)):
    return [rng.normal(volt, noise[0], ROWS), rng.normal(current, noise[1], ROWS), rng.normal(temp, noise[2], ROWS)]


def start(rng, length):
    """Random start so the event lies inside the last WINDOW samples."""
    return int(rng.integers(ROWS - WINDOW + 20, ROWS - length - 5))


# ---- manual-threshold faults: the rules should map them to an entry ----
def under_voltage(rng):
    v, i, t = base(rng); s = start(rng, 30)
    v[s:s + 30] = np.linspace(3.6, 2.6, 30) + rng.normal(0, 0.01, 30)
    v[s + 30:] = rng.normal(2.6, 0.01, ROWS - s - 30)
    return v, i, t


def over_voltage(rng):
    v, i, t = base(rng); s = start(rng, 40)
    v[s:s + 40] = np.linspace(3.7, 4.3, 40) + rng.normal(0, 0.01, 40)
    v[s + 40:] = rng.normal(4.3, 0.01, ROWS - s - 40)
    return v, i, t


def slow_over_temp(rng):
    v, i, _ = base(rng)
    return v, i, np.linspace(30.0, rng.uniform(56, 59), ROWS) + rng.normal(0, 0.3, ROWS)


def rapid_rise(rng):
    v, i, t = base(rng); s = start(rng, 40); level = 25 + rng.uniform(12, 18)
    t[s:s + 20] = np.linspace(25.0, level, 20)
    t[s + 20:] = rng.normal(level, 0.5, ROWS - s - 20)
    return v, i, t


def sense_wire(rng):
    v, i, t = base(rng); n = int(rng.integers(10, 40)); s = start(rng, n)
    v[s:s + n] = 0.0
    return v, i, t


def ntc_open(rng):
    v, i, t = base(rng); n = int(rng.integers(10, 40)); s = start(rng, n)
    t[s:s + n] = -40.0
    return v, i, t


# ---- sub-threshold anomalies: correct answer is "abnormal, no entry" ----
def current_spike(rng):
    v, i, t = base(rng)
    for _ in range(2):
        s = start(rng, 5); i[s:s + 5] = rng.normal(rng.uniform(40, 70), 2.0, 5)
    return v, i, t


def voltage_dip(rng):
    v, i, t = base(rng); s = start(rng, 10)
    v[s:s + 10] -= rng.uniform(0.1, 0.2)
    return v, i, t


def temp_step(rng):
    v, i, t = base(rng); s = start(rng, 15); step = rng.uniform(5, 8)
    t[s:s + 15] += np.linspace(0, step, 15)
    t[s + 15:] += step
    return v, i, t


def noise_burst(rng):
    v, i, t = base(rng); s = start(rng, 30)
    v[s:s + 30] += rng.normal(0, 0.08, 30)
    return v, i, t


def voltage_flatline(rng):
    v, i, t = base(rng); s = start(rng, 60)
    v[s:s + 60] = v[s]
    return v, i, t


def current_dropout(rng):
    v, i, t = base(rng); s = start(rng, 10)
    i[s:s + 10] = 0.0
    return v, i, t


# ---- normal operation ----
def quiet(rng):
    return base(rng)


def noisy_drive(rng):
    v, i, t = base(rng, noise=(0.03, 1.5, 1.0))
    i = i + 8.0 * np.sin(T / rng.uniform(30, 50))
    return v - 0.004 * (i - 10.0), i, t


def discharge_drift(rng):
    v = np.linspace(3.95, 3.6, ROWS) + rng.normal(0, 0.01, ROWS)
    t = np.linspace(25.0, 32.0, ROWS) + rng.normal(0, 0.5, ROWS)
    return v, rng.normal(10.0, 0.1, ROWS), t


def load_steps(rng):
    edges = np.sort(rng.choice(np.arange(60, ROWS - 30), 5, replace=False))
    levels = rng.choice([5.0, 15.0, 25.0, 40.0], 6)
    i = levels[np.searchsorted(edges, T, side="right")] + rng.normal(0, 0.2, ROWS)
    v = 3.75 - 0.002 * i + rng.normal(0, 0.01, ROWS)
    t = np.linspace(25.0, 30.0, ROWS) + rng.normal(0, 0.5, ROWS)
    return v, i, t


def lfp_plateau(rng):
    return base(rng, volt=3.28, current=20.0, temp=30.0, noise=(0.005, 0.2, 0.5))


def warm_steady(rng):
    return base(rng, current=30.0, temp=40.0)


FAMILIES = [
    ("under_voltage", "rule", ["P3102"], under_voltage),
    ("over_voltage", "rule", ["P3101"], over_voltage),
    ("slow_over_temp", "rule", ["P3201"], slow_over_temp),
    ("rapid_rise", "rule", [RUNAWAY], rapid_rise),
    ("sense_wire", "rule", ["P3105"], sense_wire),
    ("ntc_open", "rule", ["P3204"], ntc_open),
    ("current_spike", "subthreshold", [], current_spike),
    ("voltage_dip", "subthreshold", [], voltage_dip),
    ("temp_step", "subthreshold", [], temp_step),
    ("noise_burst", "subthreshold", [], noise_burst),
    ("voltage_flatline", "subthreshold", [], voltage_flatline),
    ("current_dropout", "subthreshold", [], current_dropout),
    ("quiet", "normal", [], quiet),
    ("noisy_drive", "normal", [], noisy_drive),
    ("discharge_drift", "normal", [], discharge_drift),
    ("load_steps", "normal", [], load_steps),
    ("lfp_plateau", "normal", [], lfp_plateau),
    ("warm_steady", "normal", [], warm_steady),
]


def frame(v, i, t):
    return pd.DataFrame({"Time(s)": T.astype(int), "Voltage(V)": v, "Current(A)": i, "Temperature(C)": t})


def normalized_window(df):
    w = df[["Voltage(V)", "Current(A)", "Temperature(C)"]].astype(float).tail(WINDOW).to_numpy()
    return (w - w.mean(axis=0)) / (w.std(axis=0) + 1e-8)


def peak(error):
    """Same score as data_analyst.tfgdc_scores: max over time of smoothed error / median error."""
    rolling = pd.DataFrame(error).rolling(ROLL).mean().to_numpy()[ROLL - 1:]
    return float((rolling / (np.median(error, axis=0) + 1e-6)).max())


def median_error(z):
    recon = pd.DataFrame(z).rolling(15, center=True, min_periods=1).median().to_numpy()
    return (recon - z) ** 2


def zscore_error(z):
    return (z - np.median(z, axis=0)) ** 2


BASELINES = {"rules+median": median_error, "rules+zscore": zscore_error}
DETECTORS = ["rules", "rules+tfgdc", *BASELINES]


def calibrate(dev):
    """dev: list of (peak, is_abnormal). Geometric mean if separable, else best accuracy."""
    normal = [p for p, a in dev if not a]
    abnormal = [p for p, a in dev if a]
    if min(abnormal) > max(normal):
        return float(np.sqrt(max(normal) * min(abnormal))), True
    candidates = sorted(p for p, _ in dev)
    best = max(candidates, key=lambda c: sum((p >= c) == a for p, a in dev))
    return float(best), False


def ensure_fixtures():
    if not (FIXTURES / "scenarios" / "noisy_normal.csv").exists():
        import make_fixtures
        FIXTURES.mkdir(parents=True, exist_ok=True)
        make_fixtures.make_csvs()
        make_fixtures.make_scenarios()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()

    model = TF_GDC(win_size=512, input_c=3, patch_size=16)
    model.load_state_dict(torch.load(ROOT / "best_model.pth", map_location="cpu"))
    model.eval()

    ensure_fixtures()
    dev_names = ["fault_battery", "healthy_battery", "under_voltage_only", "slow_over_temp", "rapid_temp_rise",
                 "current_spike", "sense_wire_open", "ntc_open", "noisy_normal"]
    dev_normal = {"healthy_battery", "noisy_normal"}
    thresholds, calib = {"rules+tfgdc": TFGDC_THRESHOLD}, {}
    for name, fn in BASELINES.items():
        dev = []
        for case in dev_names:
            folder = FIXTURES if case in ("fault_battery", "healthy_battery") else FIXTURES / "scenarios"
            z = normalized_window(pd.read_csv(folder / f"{case}.csv"))
            dev.append((peak(fn(z)), case not in dev_normal))
        thresholds[name], separable = calibrate(dev)
        calib[name] = {"threshold": round(thresholds[name], 2), "dev_separable": separable,
                       "dev_normal_max": round(max(p for p, a in dev if not a), 1),
                       "dev_abnormal_min": round(min(p for p, a in dev if a), 1)}

    rows, infer_ms, mismatch = [], [], 0
    for fi, (family, kind, expected, build) in enumerate(FAMILIES):
        for seed in range(args.seeds):
            rng = np.random.default_rng(1000 + 97 * fi + seed)
            df = frame(*build(rng))
            rules = analyze(df, None)
            began = time.perf_counter()
            full = analyze(df, model, "cpu", score_threshold=TFGDC_THRESHOLD)
            infer_ms.append((time.perf_counter() - began) * 1000)
            z = normalized_window(df)
            scores = {"rules+tfgdc": max(full.tfgdc["scores"].values())}
            scores.update({name: peak(fn(z)) for name, fn in BASELINES.items()})
            flags = {
                "rules": rules.status == "abnormal",
                "rules+tfgdc": full.status == "abnormal",
                **{name: rules.status == "abnormal" or scores[name] >= thresholds[name] for name in BASELINES},
            }
            if (rules.status == "abnormal" or scores["rules+tfgdc"] >= TFGDC_THRESHOLD) != flags["rules+tfgdc"]:
                mismatch += 1
            rows.append({
                "family": family, "kind": kind, "seed": seed, "expected": expected,
                "rule_entries": rules.candidate_entries,
                "entry_exact": sorted(rules.candidate_entries) == sorted(expected),
                "flags": flags, "scores": {k: round(v, 1) for k, v in scores.items()},
            })

    def summary(name):
        tp = sum(r["flags"][name] and r["kind"] != "normal" for r in rows)
        fp = sum(r["flags"][name] and r["kind"] == "normal" for r in rows)
        fn = sum(not r["flags"][name] and r["kind"] != "normal" for r in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        by_kind = {k: sum(r["flags"][name] for r in rows if r["kind"] == k) for k in ("rule", "subthreshold", "normal")}
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 3), "recall": round(recall, 3),
                "f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
                "by_kind": by_kind}

    totals = {k: sum(r["kind"] == k for r in rows) for k in ("rule", "subthreshold", "normal")}
    result = {
        "seeds": args.seeds, "cases": len(rows), "totals": totals,
        "thresholds": {k: round(v, 2) for k, v in thresholds.items()}, "calibration": calib,
        "detectors": {d: summary(d) for d in DETECTORS},
        "entry_exact_rule_faults": sum(r["entry_exact"] for r in rows if r["kind"] == "rule"),
        "entries_on_subthreshold": sum(bool(r["rule_entries"]) for r in rows if r["kind"] == "subthreshold"),
        "entries_on_normal": sum(bool(r["rule_entries"]) for r in rows if r["kind"] == "normal"),
        "analyze_with_tfgdc_ms_mean": round(float(np.mean(infer_ms)), 1),
        "consistency_mismatches": mismatch,
        "rows": rows,
    }

    lines = [
        f"# TF-GDC ablation ({len(rows)} synthetic cases: {len(FAMILIES)} families x {args.seeds} seeds)",
        "",
        "Same rules and same anomaly score for every detector; only the reconstruction differs.",
        "Baseline thresholds calibrated on the 9 dev fixtures, TF-GDC uses its deployed threshold 20.",
        "",
        f"Cases: {totals['rule']} manual-threshold faults, {totals['subthreshold']} sub-threshold anomalies, "
        f"{totals['normal']} normal.",
        "",
        "| detector | threshold | threshold faults | sub-threshold anomalies | false alarms on normal | precision | recall | F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in DETECTORS:
        s = result["detectors"][d]; k = s["by_kind"]
        thr = "-" if d == "rules" else f"{thresholds[d]:.1f}"
        lines.append(f"| {d} | {thr} | {k['rule']}/{totals['rule']} | {k['subthreshold']}/{totals['subthreshold']} "
                     f"| {k['normal']}/{totals['normal']} | {s['precision']} | {s['recall']} | {s['f1']} |")
    lines += [
        "",
        f"Rule entry mapping on threshold faults: {result['entry_exact_rule_faults']}/{totals['rule']} exact. "
        f"Entries emitted on sub-threshold cases: {result['entries_on_subthreshold']}, on normal cases: "
        f"{result['entries_on_normal']}.",
        f"analyze() with TF-GDC on CPU: {result['analyze_with_tfgdc_ms_mean']} ms per CSV (mean).",
        "",
        "Calibration on dev fixtures: " + "; ".join(
            f"{k} normal max {v['dev_normal_max']}, abnormal min {v['dev_abnormal_min']}, threshold {v['threshold']}"
            + ("" if v["dev_separable"] else " (not separable, best accuracy)") for k, v in calib.items()),
        "",
        "## Per family (cases flagged abnormal)",
        "",
        "| family | kind | " + " | ".join(DETECTORS) + " | TF-GDC peak min / median / max |",
        "|---|---|" + "---|" * len(DETECTORS) + "---|",
    ]
    for family, kind, _, _ in FAMILIES:
        sub = [r for r in rows if r["family"] == family]
        peaks = np.array([r["scores"]["rules+tfgdc"] for r in sub])
        counts = " | ".join(f"{sum(r['flags'][d] for r in sub)}/{len(sub)}" for d in DETECTORS)
        lines.append(f"| {family} | {kind} | {counts} | {peaks.min():.1f} / {np.median(peaks):.1f} / {peaks.max():.1f} |")

    out = ROOT / "evals" / "results"
    (out / "tfgdc_ablation.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "tfgdc_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if mismatch:
        print(f"WARNING: {mismatch} cases where analyze() disagrees with rules OR score>=threshold")


if __name__ == "__main__":
    main()